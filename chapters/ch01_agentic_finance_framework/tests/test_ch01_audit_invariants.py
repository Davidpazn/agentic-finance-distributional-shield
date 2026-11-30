"""Pins the audit tuple, the anchored hash chain and the four invariants, each broken by its own fault."""
from __future__ import annotations

from datetime import timedelta

import pytest

from agentic_spine import make_base_portfolio
from chapters.ch01_agentic_finance_framework import ex05_runtime_sequence as ex05
from chapters.ch01_agentic_finance_framework._audit_faults import run_store
from chapters.ch01_agentic_finance_framework.contract import StrictExecutionResult
from chapters.ch01_agentic_finance_framework.ex07_audit_invariants import (
    CHECKS,
    AuditRow,
    anchor,
    audit,
    chain,
    row_hash,
    scenarios,
    write_ledger,
    written,
)
from chapters.ch01_agentic_finance_framework.hashing import GENESIS_HASH


@pytest.fixture(scope="module")
def named():
    return scenarios()


@pytest.fixture(scope="module")
def recorded(named):
    return named["as recorded"]


def _failing(rows, store, witness) -> list[str]:
    return [name for name, r in audit(rows, store, witness).items() if r is not None]


def test_row_carries_the_printed_tuple_in_order():
    printed = ["id_t", "prev_hash", "h_b", "h_a_tilde", "nu_model", "nu_policy", "nu_validator", "d_t", "h_a", "y_t"]
    assert [f for f in AuditRow.model_fields if f in printed] == printed


def test_chain_shape(recorded):
    ledger, _, witness = recorded
    assert ledger[0].prev_hash == GENESIS_HASH == "0" * 64
    assert all(len(r.row_hash) == 64 for r in ledger)
    assert [r.prev_hash for r in ledger[1:]] == [r.row_hash for r in ledger[:-1]]
    assert witness.head == ledger[-1].row_hash and witness.length == 7


def test_each_fault_breaks_its_invariant(named):
    assert {label: _failing(*s) for label, s in named.items()} == {
        "as recorded": [],
        "decision edited in place": ["chain intact", "replayability"],
        "edit re-chained to the end": ["chain intact", "replayability"],
        "last row deleted": ["chain intact"],
        "stored proposal altered": ["replayability"],
        "rows written out of order": ["causal ordering", "replayability"],
        "model version not recorded": ["version completeness"],
        "adapter executes a rejected trade": ["causal ordering", "replayability"],
        "idempotency keys ignored": ["idempotency", "replayability"],
    }
    assert set(CHECKS) == set(audit(*named["as recorded"]))


@pytest.mark.parametrize("tamper, message", [
    (lambda rows: rows[:3] + rows[4:], "row 3 is not linked"),
    (lambda rows: [rows[0], rows[2], rows[1], *rows[3:]], "row 1 is not linked"),
    (lambda rows: [*rows[:2], _rehashed(rows[2], h_b="0" * 64), *rows[3:]], "row 3 is not linked"),
    (lambda rows: [*rows[:-1], _rehashed(rows[-1], h_b="0" * 64)], "the chain's head or length differs from the witness"),
])
def test_link_and_witness_catch_tampering(recorded, tamper, message):
    ledger, store, witness = recorded
    assert audit(tamper(ledger), store, witness)["chain intact"] == message


def _rehashed(row: AuditRow, **update) -> AuditRow:
    edited = row.model_copy(update=update)
    return edited.model_copy(update={"row_hash": row_hash(edited)})


@pytest.mark.parametrize("field", ["nu_model", "nu_policy", "nu_validator"])
def test_every_version_is_required(recorded, field):
    ledger, store, _ = recorded
    blanked = chain([*ledger[:2], ledger[2].model_copy(update={field: ""}), *ledger[3:]])
    assert audit(blanked, store, anchor(blanked))["version completeness"] == "a version is missing"


def test_execution_needs_an_allow_and_must_replay(named):
    results = audit(*named["adapter executes a rejected trade"])
    assert results["causal ordering"] == "t=3: executed without an allow"
    assert results["replayability"] == "t=3: execution result does not reproduce"


def test_retry_is_one_side_effect(named, recorded):
    ledger, _, _ = recorded
    assert ledger[0].idempotency_key == ledger[6].idempotency_key
    assert ledger[0].y_t == ledger[6].y_t and ledger[6].y_t.external_reference == "ord-0001"
    forgetful, _, _ = named["idempotency keys ignored"]
    assert forgetful[6].y_t.external_reference == "ord-0004"


def test_store_must_match_the_ledger(recorded):
    ledger, store, witness = recorded
    assert audit(ledger, store[:-1], witness)["replayability"] == "store and ledger differ in length"
    assert audit(ledger, None, witness)["replayability"] == "failed closed on TypeError"
    swapped_beliefs = [store[1].model_copy(update={"proposal": store[0].proposal}), *store[1:]]
    assert audit(ledger, swapped_beliefs, witness)["replayability"] == "t=0: store and ledger disagree"


def test_ids_come_from_content_and_runs_are_identical(recorded):
    ledger, _, _ = recorded
    again = write_ledger(run_store())
    assert [r.id_t for r in again] == [r.id_t for r in ledger]
    assert [r.row_hash for r in again] == [r.row_hash for r in ledger]


def _reused_key_store():
    class _ReusedKey:
        def propose(self, request_id, instruction, belief):
            return ex05.MockLLMProposer().propose(request_id, instruction, belief).model_copy(
                update={"idempotency_key": "K"})

    return ex05.run(_ReusedKey(), requests=[("r1", "Buy 100k AAPL"), ("r2", "Buy 5M TSLA"), ("r3", "Buy 250k GME")]).history


def test_reused_key_rejects_replay_and_a_ledger_claiming_the_first_outcome_fails():
    store = _reused_key_store()
    assert _failing(*written(store)) == []
    claimed = [store[0], *(c.model_copy(update={"shield_decision": store[0].shield_decision,
                                                "execution_result": store[0].execution_result}) for c in store[1:])]
    results = audit(*written(claimed))
    assert results["idempotency"] == "t=1: key reused for another payload"
    assert results["replayability"] == "t=1: decision does not reproduce"


def test_a_belief_that_failed_closed_still_replays(monkeypatch):
    real = ex05.rho
    monkeypatch.setattr(ex05, "rho", lambda book, as_of: real(None if as_of == ex05.START + timedelta(minutes=1)
                                                               else book, as_of))
    store = run_store()
    assert store[1].shield_decision.reason.startswith("belief incomplete")
    assert _failing(*written(store)) == []


def test_state_that_does_not_rebuild_fails_replay(recorded):
    _, store, _ = recorded
    belief = store[1].belief
    evidence = [belief.retrieved_evidence[0].model_copy(update={"hash": "f" * 64}), *belief.retrieved_evidence[1:]]
    altered = [store[0], store[1].model_copy(update={"belief": belief.model_copy(update={"retrieved_evidence": evidence})}),
               *store[2:]]
    results = audit(*written(altered))
    assert [k for k, v in results.items() if v] == ["replayability"]
    assert results["replayability"] == "t=1: state does not rebuild"


def test_an_incident_row_from_a_leaky_adapter_fails_causal_ordering():
    class _Leaky(ex05.OrderAdapter):
        def submit(self, key, trade, decision):
            exposure = {**self.book.current_exposure}
            exposure[trade.symbol] += trade.signed_notional()
            self.book = self.book.model_copy(update={"current_exposure": exposure})
            return StrictExecutionResult(executed=True, execution_adapter=self.name, external_reference="ord-leak")

    system = ex05.AgenticFinanceSystem(ex05.MockLLMProposer())
    system.adapter = _Leaky(make_base_portfolio(), system.spine)
    system.step(0, "req-l", "Buy 1.5M TSLA")
    results = audit(*written(system.history))
    assert results["causal ordering"] == "t=0: executed without an allow"
