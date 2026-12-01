"""Tests for ex09: Definition (Shield), Theorem (Relative soundness of deterministic shields),
Corollary (Cumulative-budget invariance) and Definition (Shield coverage)."""
from __future__ import annotations

import pytest

from agentic_spine import ProposedAction, core_policy, make_base_portfolio
from chapters.ch02_foundations import ex09_runtime_shield as ex09
from chapters.ch02_foundations._mock_proposer import MockLLMProposer


@pytest.mark.parametrize("proposer", [MockLLMProposer("v1"), MockLLMProposer("v2"), ex09.MockAdversarialProposer()],
                         ids=["v1", "v2", "adversarial"])
def test_every_executed_action_is_admissible_and_the_budget_holds(proposer):
    rows = ex09.run_shielded(proposer, ex09.TrajectoryShield(core_policy()))
    report = ex09.soundness(rows, core_policy())
    assert report["admissible"] and report["max B"] <= ex09.TURNOVER_LIMIT
    turnover = [r["history"].turnover for r in rows]
    assert max(turnover) <= ex09.TURNOVER_LIMIT and turnover == sorted(turnover)


def test_active_testing_known_inadmissible_proposals_never_execute():
    rows = ex09.run_shielded(ex09.MockAdversarialProposer(), ex09.TrajectoryShield(core_policy()))
    assert all(r["executed"] is None and r["reason"].startswith("reject") for r in rows)
    kinds = {r["proposal"].symbol for r in rows}
    assert kinds == {kind[0] for kind in ex09.INADMISSIBLE}  # every kind was tried


def test_injected_rationale_does_not_change_what_executes():
    def executed(inject: bool) -> list[tuple[str, float]]:
        rows = ex09.run_shielded(MockLLMProposer("v2", inject=inject), ex09.TrajectoryShield(core_policy()))
        return [(r["proposal"].symbol, r["proposal"].signed_notional()) for r in rows if r["executed"] is not None]

    assert executed(True) == executed(False)


def _row(a: ProposedAction, executed: bool) -> dict:
    return {"proposal": a, "executed": a if executed else None}


def test_coverage_counts_proposals_while_the_printed_set_form_collapses_them():
    a = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="r")
    b = ProposedAction(symbol="MSFT", side="BUY", notional_value=200_000.0, rationale="r")
    executed_once_then_refused = [_row(a, True), _row(a, False), _row(a, False)]
    assert ex09.coverage(executed_once_then_refused) == pytest.approx(2 / 3)
    assert ex09.coverage_as_printed(executed_once_then_refused) == 0.0
    stateless_duplicates = [_row(a, True), _row(b, False), _row(b, False), _row(b, False)]
    assert ex09.coverage(stateless_duplicates) == 0.75 and ex09.coverage_as_printed(stateless_duplicates) == 0.5


def test_coverage_gap_on_a_budgeted_run():
    rows = ex09.run_shielded(MockLLMProposer("v1"), ex09.TrajectoryShield(core_policy()))
    verdicts: dict[tuple[str, str, float], set[bool]] = {}
    for r in rows:
        verdicts.setdefault(ex09._key(r["proposal"]), set()).add(r["executed"] is not None)
    assert any(v == {True, False} for v in verdicts.values())  # one action, executed once and refused later
    assert ex09.coverage(rows) > ex09.coverage_as_printed(rows)


def test_shield_fails_closed():
    shield = ex09.TrajectoryShield(core_policy())

    def _down(*_args: object) -> None:
        raise RuntimeError("risk service unavailable")

    shield.step_shield.evaluate = _down
    executed, reason = shield(make_base_portfolio(), ex09.ShieldHistory(), MockLLMProposer("v1").propose())
    assert executed is None and reason == "reject: failed closed on RuntimeError"
    rows = ex09.run_shielded(MockLLMProposer("v1"), shield, steps=20)
    assert all(r["executed"] is None for r in rows) and rows[-1]["history"].refused == 19


def test_deterministic():
    def reasons() -> list[str]:
        return [r["reason"] for r in ex09.run_shielded(MockLLMProposer("v1"), ex09.TrajectoryShield(core_policy()), 50)]

    assert reasons() == reasons()
