"""Chapter 1, Audit invariants: the audit tuple l_t and its four invariants.

Every action from the runtime loop is written as
l_t = (id_t, h(H_t), h(b_t), h(ã_t), nu_model, nu_policy, nu_validator, d_t, h(a_t), y_t) in a
plain hash chain, then checked for causal ordering, version completeness, idempotency and
replayability. A plain chain proves integrity only against an anchor kept elsewhere, so the
chain's head and length are kept apart from the ledger (an extension). Notice that each fault
breaks the check it should.
Run: python -m chapters.ch01_agentic_finance_framework.ex07_audit_invariants
"""
from __future__ import annotations

import copy
from typing import Callable, Optional

from pydantic import BaseModel

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from chapters.ch01_agentic_finance_framework._audit_faults import run_store
from chapters.ch01_agentic_finance_framework.contract import (
    StrictAgentContract, StrictExecutionResult, StrictShieldDecision,
)
from chapters.ch01_agentic_finance_framework.ex05_runtime_sequence import (
    N_SIMS, OrderAdapter, Outcomes, idempotent_step,
)
from chapters.ch01_agentic_finance_framework.hashing import GENESIS_HASH, content_hash
from experiments.execution_spine import DEFAULT_SEED

CHECKS = ("chain intact", "causal ordering", "version completeness", "idempotency", "replayability")


class Broken(Exception):
    """An audit invariant does not hold."""


def require(condition: bool, message: str) -> None:
    """Raise Broken unless the condition holds; unlike assert, this survives python -O."""
    if not condition:
        raise Broken(message)


class AuditRow(BaseModel):
    """l_t, plus t, the idempotency key (an extension) and the row's own hash. prev_hash is h(H_t)."""

    model_config = {"extra": "forbid"}
    t: int
    id_t: str
    prev_hash: str
    h_b: str
    h_a_tilde: str
    nu_model: str
    nu_policy: str
    nu_validator: str
    d_t: StrictShieldDecision
    h_a: str
    y_t: StrictExecutionResult
    idempotency_key: str
    row_hash: str = ""


class Anchor(BaseModel):
    """The chain's head and length, held by a separate witness so a deleted or re-chained tail shows."""

    model_config = {"extra": "forbid"}
    head: str
    length: int


def row_hash(row: AuditRow) -> str:
    """SHA-256 of the row without its own hash field."""
    return content_hash(row.model_dump(mode="json", exclude={"row_hash"}))


def chain(rows: list[AuditRow]) -> list[AuditRow]:
    """Link rows from the 64-zero genesis: each prev_hash is the hash of the row before; ids follow."""
    linked: list[AuditRow] = []
    for row in rows:
        prev = linked[-1].row_hash if linked else GENESIS_HASH
        row = row.model_copy(update={"prev_hash": prev, "id_t": content_hash([prev, row.h_a_tilde])[:16]})
        linked.append(row.model_copy(update={"row_hash": row_hash(row)}))
    return linked


def anchor(ledger: list[AuditRow]) -> Anchor:
    """What the witness records after each write."""
    return Anchor(head=ledger[-1].row_hash if ledger else GENESIS_HASH, length=len(ledger))


def write_ledger(store: list[StrictAgentContract], record_model_version: bool = True) -> list[AuditRow]:
    """M_t's audit side: one chained row per contract."""
    return chain([AuditRow(
        t=c.memory_update["t"], id_t="", prev_hash="", h_b=content_hash(c.belief.model_dump(mode="json")),
        h_a_tilde=content_hash(c.proposal.model_dump(mode="json")),
        nu_model=c.belief.active_policy_versions["model"] if record_model_version else "",
        nu_policy=c.shield_decision.validator_versions["policy"], nu_validator=c.shield_decision.validator_versions["shield"],
        d_t=c.shield_decision, y_t=c.execution_result, idempotency_key=c.proposal.idempotency_key,
        h_a=content_hash(c.proposal.payload if c.execution_result.executed else c.shield_decision.status),
    ) for c in store])


def chain_intact(ledger: list[AuditRow], store: list[StrictAgentContract], witness: Anchor) -> None:
    """Every row hashes to its row_hash, links to the row before it, and the chain ends at the witnessed head."""
    for i, row in enumerate(ledger):
        require(row.row_hash == row_hash(row), f"row {i} was edited after it was written")
        require(row.prev_hash == (ledger[i - 1].row_hash if i else GENESIS_HASH), f"row {i} is not linked")
    require(anchor(ledger) == witness, "the chain's head or length differs from the witness")


def causal_ordering(ledger: list[AuditRow], store: list[StrictAgentContract], witness: Anchor) -> None:
    """Rows follow the loop's order, and every execution follows an allow for the same proposal."""
    require(all(a.t < b.t for a, b in zip(ledger, ledger[1:])), "rows are out of causal order")
    for r in ledger:
        require(not r.y_t.executed or r.d_t.status == "allow", f"t={r.t}: executed without an allow")


def version_completeness(ledger: list[AuditRow], store: list[StrictAgentContract], witness: Anchor) -> None:
    """Model, policy and validator versions are recorded on every row."""
    require(all(r.nu_model and r.nu_policy and r.nu_validator for r in ledger), "a version is missing")


def idempotency(ledger: list[AuditRow], store: list[StrictAgentContract], witness: Anchor) -> None:
    """Each key executes one action (h(a_t)) with at most one side effect."""
    first: dict[str, tuple[str, str]] = {}
    for r in ledger:
        if r.y_t.executed:
            h_a, ref = first.setdefault(r.idempotency_key, (r.h_a, r.y_t.external_reference or ""))
            require(r.h_a == h_a, f"t={r.t}: key reused for another payload")
            require(r.y_t.external_reference == ref, "a key produced repeated side effects")


def replayability(ledger: list[AuditRow], store: list[StrictAgentContract], witness: Anchor) -> None:
    """An independent replay rebuilds every state and reproduces d_t and y_t; the store matches the ledger."""
    spine = DistributionalRiskShield(core_policy(), n_simulations=N_SIMS, random_seed=DEFAULT_SEED)
    replay = OrderAdapter(make_base_portfolio(), spine)
    outcomes: Outcomes = {}
    require(len(store) == len(ledger), "store and ledger differ in length")
    for row, c in zip(ledger, store):
        require(content_hash(c.proposal.model_dump(mode="json")) == row.h_a_tilde, f"t={row.t}: stored proposal altered")
        require(content_hash(c.belief.model_dump(mode="json")) == row.h_b and
                c.proposal.idempotency_key == row.idempotency_key, f"t={row.t}: store and ledger disagree")
        if not c.belief.missing_fields:  # a belief that failed closed carries no state to rebuild
            book_ref = next(e for e in c.belief.retrieved_evidence if e.source_id == "book")
            rebuilt = content_hash(replay.book.model_dump(mode="json"))
            require(book_ref.hash == rebuilt, f"t={row.t}: state does not rebuild")
        decision, result, _ = idempotent_step(outcomes, c.proposal, c.belief, replay)  # the loop's own rule
        require(decision == row.d_t, f"t={row.t}: decision does not reproduce")
        require(result == row.y_t, f"t={row.t}: execution result does not reproduce")


INVARIANTS: dict[str, Callable[[list[AuditRow], list[StrictAgentContract], Anchor], None]] = dict(zip(CHECKS, (
    chain_intact, causal_ordering, version_completeness, idempotency, replayability)))


def audit(ledger: list[AuditRow], store: list[StrictAgentContract], witness: Anchor) -> dict[str, Optional[str]]:
    """Run every check; None is a pass, and any exception fails the check."""
    results: dict[str, Optional[str]] = {}
    for name, check in INVARIANTS.items():
        try:
            check(ledger, store, witness)
            results[name] = None
        except Broken as error:
            results[name] = str(error)
        except Exception as error:
            results[name] = f"failed closed on {type(error).__name__}"
    return results


Scenario = tuple[list[AuditRow], list[StrictAgentContract], Anchor]


def written(store: list[StrictAgentContract], record_model_version: bool = True) -> Scenario:
    """A ledger as a (possibly faulty) system writes it, with the anchor its witness records."""
    rows = write_ledger(store, record_model_version)
    return rows, store, anchor(rows)


def scenarios() -> dict[str, Scenario]:
    """The recorded ledger, four tamperings after the fact, and four faulty writers."""
    store = run_store()
    ledger, _, witness = recorded = written(store)
    edited = copy.deepcopy(ledger)
    edited[3] = edited[3].model_copy(update={"d_t": edited[3].d_t.model_copy(update={"status": "allow"})})
    rechained = chain([*ledger[:4], ledger[4].model_copy(update={"h_b": content_hash("other belief")}), *ledger[5:]])
    altered = copy.deepcopy(store)
    altered[0] = altered[0].model_copy(update={"proposal": altered[0].proposal.model_copy(update={"confidence": 0.99})})
    executed_reject = copy.deepcopy(store)  # model_copy skips validation, as a faulty adapter's writer would
    executed_reject[3] = executed_reject[3].model_copy(update={"execution_result": StrictExecutionResult(
        executed=True, execution_adapter="order-adapter/v1", external_reference="ord-0004")})
    return {
        "as recorded": recorded,
        "decision edited in place": (edited, store, witness),
        "edit re-chained to the end": (rechained, store, witness),
        "last row deleted": (ledger[:-1], store[:-1], witness),
        "stored proposal altered": (ledger, altered, witness),
        "rows written out of order": written([store[0], store[2], store[1], *store[3:]]),
        "model version not recorded": written(store, record_model_version=False),
        "adapter executes a rejected trade": written(executed_reject),
        "idempotency keys ignored": written(run_store(idempotency_fault=True)),
    }


def main() -> None:
    """Print the recorded ledger, then which invariant each fault breaks."""
    named = scenarios()
    ledger, _, _ = named["as recorded"]
    print(f"{'t':<3}{'id_t':<18}{'d_t':<9}{'y_t':<10}row_hash")
    for r in ledger:
        print(f"{r.t:<3}{r.id_t:<18}{r.d_t.status:<9}{r.y_t.external_reference or '-':<10}{r.row_hash[:16]}")
    print(f"\n{'ledger':<34}" + "".join(f"{name.split()[0]:<13}" for name in CHECKS))
    for label, (rows, store, witness) in named.items():
        cells = "".join(f"{'pass' if r is None else 'FAIL':<13}" for r in audit(rows, store, witness).values())
        print(f"{label:<34}{cells}".rstrip())


if __name__ == "__main__":
    main()
