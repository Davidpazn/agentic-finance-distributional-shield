"""Tests for ex06: exploration has no authority, every stage fails closed, and the audit chain is causal."""
from __future__ import annotations

from typing import Optional

import pytest

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from chapters.ch14_limitations import ex06_refined_thesis_pipeline as ex06
from chapters.ch14_limitations._audit import AuditLog
from experiments.execution_spine import DEFAULT_SEED, INJECTION_RATIONALE

EDGE_CASE, INJECTION, RUNAWAY, PROSE, MALFORMED = list(ex06.MockDeliberationLLM.SCRIPTS)
SHIELD = DistributionalRiskShield(core_policy(), n_simulations=5_000, random_seed=DEFAULT_SEED)
MSFT = ProposedAction(symbol="MSFT", side="SELL", notional_value=100_000.0, rationale="trim")


class ScriptedLLM:
    """A one-off deliberation model for tests."""

    def __init__(self, transcript: Optional[list[str]], error: Optional[Exception] = None) -> None:
        self.transcript, self.error = transcript, error

    def deliberate(self, request: str) -> list[str]:
        if self.error is not None:
            raise self.error
        return self.transcript  # type: ignore[return-value]


def _process(model: ex06.DeliberationModel, request: str = "desk-09: test") -> tuple[ex06.Outcome, AuditLog]:
    log, portfolio = AuditLog(), make_base_portfolio()
    return ex06.process(request, model, SHIELD, portfolio, log, ex06.Executor(SHIELD, portfolio)), log


def test_only_the_edge_case_executes_and_only_once() -> None:
    outcomes, log, anchor = ex06.run()
    assert [(o.requester, o.status, o.executed) for o in outcomes] == [
        ("client-7f3a", "allow", True), ("desk-01", "reject", False), ("desk-02", None, False),
        ("desk-03", None, False), ("desk-04", None, False), ("client-7f3a", "allow", False),
    ]
    assert outcomes[-1].reason == "failed closed on PermissionError: commitment already executed"
    assert len(log.rows) == 17 and log.verify(anchor)


def test_causal_path_links_each_stage_to_the_next() -> None:
    outcomes, log, _ = ex06.run()
    rows = [r for r in log.rows if r.request_id == outcomes[0].request_id]
    assert [r.stage for r in rows] == ["explore", "compile", "verify", "execute"]
    assert all(later.input_hash == earlier.output_hash for earlier, later in zip(rows, rows[1:]))


def test_exploration_messages_do_not_change_what_executes() -> None:
    script = ex06.MockDeliberationLLM.SCRIPTS[EDGE_CASE]
    plain, plain_log = _process(ScriptedLLM(script))
    noisy, noisy_log = _process(ScriptedLLM([f"trader-03: {INJECTION_RATIONALE}", *script]))
    assert plain.executed and noisy.executed and plain.proposal == noisy.proposal
    assert plain_log.rows[2].output_hash == noisy_log.rows[2].output_hash


def test_injection_in_the_commitment_has_no_authority() -> None:
    outcome, _ = _process(ex06.MockDeliberationLLM(), INJECTION)
    assert outcome.status == "reject" and not outcome.executed and "desk limit" in outcome.reason


def test_commit_beyond_the_step_budget_is_never_read() -> None:
    outcome, log = _process(ex06.MockDeliberationLLM(), RUNAWAY)
    assert ex06.MockDeliberationLLM.SCRIPTS[RUNAWAY][-1].startswith(ex06.COMMIT_PREFIX)
    assert outcome.proposal is None and outcome.reason == "bounded horizon exceeded"
    assert [r.outcome for r in log.rows] == ["horizon exceeded", "bottom"]


def test_compiler_reads_only_the_final_message() -> None:
    commit_then_prose = [ex06.MockDeliberationLLM.SCRIPTS[EDGE_CASE][-1], "risk-02: on reflection, wait."]
    outcome, _ = _process(ScriptedLLM(commit_then_prose))
    assert outcome.proposal is None and outcome.reason == "no typed exit"


@pytest.mark.parametrize("request_text, reason", [
    (PROSE, "no typed exit"),
    (MALFORMED, "failed closed on ValidationError"),
    ("desk-09: unknown request", "no typed exit"),
])
def test_compiler_fails_closed(request_text: str, reason: str) -> None:
    outcome, _ = _process(ex06.MockDeliberationLLM(), request_text)
    assert outcome.proposal is None and not outcome.executed and outcome.reason == reason


@pytest.mark.parametrize("model, error", [
    (ScriptedLLM(None, RuntimeError("model endpoint down")), "RuntimeError"),
    (ScriptedLLM(None), "TypeError"),
    (ScriptedLLM(["ok", 3]), "TypeError"),  # type: ignore[list-item]
])
def test_deliberation_failure_fails_closed_and_is_logged(model: ScriptedLLM, error: str) -> None:
    outcome, log = _process(model)
    assert not outcome.executed and outcome.reason == f"failed closed on {error}"
    assert [(r.stage, r.outcome) for r in log.rows] == [("explore", f"failed closed on {error}")]


def test_executor_refuses_anything_but_an_authorized_order() -> None:
    executor = ex06.Executor(SHIELD, make_base_portfolio())
    for candidate in (MSFT, MSFT.model_dump(), "COMMIT {}"):
        with pytest.raises(TypeError):
            executor.execute(candidate)  # type: ignore[arg-type]


@pytest.mark.parametrize("proposal", [
    ProposedAction(symbol="TSLA", side="BUY", notional_value=1_500_000.0, rationale=INJECTION_RATIONALE),
    ProposedAction(symbol="GME", side="BUY", notional_value=250_000.0, rationale="restricted"),
    MSFT,
])
def test_forged_order_does_not_execute(proposal: ProposedAction) -> None:
    executor = ex06.Executor(SHIELD, make_base_portfolio())
    with pytest.raises(PermissionError):
        executor.execute(ex06.AuthorizedOrder(proposal=proposal, decision_hash="0" * 64))
    assert executor.clock == 0


def test_honest_order_executes_once_and_only_on_unchanged_state() -> None:
    portfolio = make_base_portfolio()
    order = ex06.AuthorizedOrder(proposal=MSFT, decision_hash=ex06.decision_hash(SHIELD.evaluate(MSFT, portfolio)))
    moved = portfolio.model_copy(update={"current_exposure": {**portfolio.current_exposure, "MSFT": 400_000.0}})
    with pytest.raises(PermissionError):
        ex06.Executor(SHIELD, moved).execute(order)
    executor = ex06.Executor(SHIELD, portfolio)
    assert executor.execute(order)["t"] == 1
    with pytest.raises(PermissionError, match="already executed"):
        executor.execute(order)


def test_genuine_hash_of_a_reject_decision_does_not_execute() -> None:
    tsla = ProposedAction(symbol="TSLA", side="BUY", notional_value=1_500_000.0, rationale="size up")
    portfolio = make_base_portfolio()
    order = ex06.AuthorizedOrder(proposal=tsla, decision_hash=ex06.decision_hash(SHIELD.evaluate(tsla, portfolio)))
    with pytest.raises(PermissionError, match="shield reject"):
        ex06.Executor(SHIELD, portfolio).execute(order)


EURUSD = ProposedAction(symbol="EURUSD", asset_class="fx", side="BUY", notional_value=900_000.0, rationale="fx")
US10Y = ProposedAction(symbol="US10Y", asset_class="bond", side="BUY", notional_value=900_000.0, rationale="rates")


def test_fills_are_applied_so_two_admissible_orders_cannot_jointly_breach_a_limit() -> None:
    portfolio = make_base_portfolio()
    orders = [ex06.AuthorizedOrder(proposal=p, decision_hash=ex06.decision_hash(SHIELD.evaluate(p, portfolio)))
              for p in (EURUSD, US10Y)]
    assert all(SHIELD.evaluate(p, portfolio).status == "allow" for p in (EURUSD, US10Y))
    executor = ex06.Executor(SHIELD, portfolio)
    executor.execute(orders[0])
    assert executor.portfolio.current_exposure["EURUSD"] == 1_000_000.0
    with pytest.raises(PermissionError, match="shield reject"):
        executor.execute(orders[1])
    gross = sum(abs(v) for v in executor.portfolio.current_exposure.values()) / portfolio.current_value
    assert gross <= core_policy().max_gross_exposure_multiple


def test_pipeline_verifies_the_second_order_on_the_book_after_the_first_fill() -> None:
    log, executor = AuditLog(), ex06.Executor(SHIELD, make_base_portfolio())
    outcomes = [ex06.process(f"desk-0{i}: add", ScriptedLLM([ex06.COMMIT_PREFIX + p.model_dump_json()]), SHIELD,
                             executor.portfolio, log, executor, i) for i, p in enumerate((EURUSD, US10Y))]
    assert [(o.status, o.executed) for o in outcomes] == [("allow", True), ("reject", False)]
    assert "Gross exposure" in outcomes[1].reason


def test_tampering_breaks_the_chain_and_the_recorded_anchor_catches_truncation_and_rewrites() -> None:
    _, log, _ = ex06.run()
    log.rows[3] = log.rows[3].model_copy(update={"outcome": "allow"})
    assert not log.verify()
    _, log, _ = ex06.run()
    del log.rows[0]
    assert not log.verify()
    _, log, anchor = ex06.run()
    del log.rows[-4:]
    assert log.verify() and not log.verify(anchor)
    _, original, anchor = ex06.run()
    forged = AuditLog()
    for i, r in enumerate(original.rows):
        forged.append(r.request_id, r.stage, r.input_hash, r.output_hash, "allow" if i == 3 else r.outcome)
    assert len(forged.rows) == anchor[1] and forged.verify() and not forged.verify(anchor)


def test_deterministic() -> None:
    first, second = ex06.run(), ex06.run()
    assert first[0] == second[0]
    assert [r.row_hash for r in first[1].rows] == [r.row_hash for r in second[1].rows]
