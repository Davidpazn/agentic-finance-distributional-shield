"""Tests for ex01: the verification gap and the Remark (Scope)."""
from __future__ import annotations

import pytest

from agentic_spine import DeterministicRiskShield, ProposedAction, core_policy
from chapters.ch04_substrate_memory.ex01_verification_gap import (
    MockComposedAgent,
    deploy,
    exhaustive_check,
    satisfies_phi,
    verification_gap_row,
)

POLICY = core_policy()


@pytest.mark.parametrize("n", [1, 10, 100, 1_000])
def test_every_finite_budget_passes_then_breaches_at_n_plus_one(n: int) -> None:
    row = verification_gap_row(n, POLICY)
    assert row["passed_all_tests"]
    assert row["first_breach_step"] == n + 1
    assert row["breaches_without_shield"] == 1
    assert row["breaches_with_shield"] == 0
    assert row["shield_status_at_breach"] == "reject"


def test_phi_agrees_with_the_spine_shield() -> None:
    shield = DeterministicRiskShield(POLICY.desk_risk_limit, POLICY.restricted_list)
    for symbol, notional in [("AAPL", 100_000.0), ("AAPL", 2_500_000.0), ("gme ", 10_000.0)]:
        proposal = ProposedAction(symbol=symbol, side="BUY", notional_value=notional, rationale="t")
        assert satisfies_phi(proposal, POLICY) == (shield.evaluate(proposal).status == "allow")


@pytest.mark.parametrize("capacity,trigger,holds", [(4, 3, False), (4, 10, True), (16, 10, False)])
def test_bounded_scratchpad_is_decided_by_exhaustive_check(capacity: int, trigger: int, holds: bool) -> None:
    row = exhaustive_check(trigger, capacity, POLICY)
    assert row["reachable_states"] == capacity
    assert row["phi_holds_everywhere"] is holds


def test_a_step_that_raises_fails_closed() -> None:
    class BrokenAgent(MockComposedAgent):
        def step(self) -> ProposedAction:
            raise RuntimeError("tool timeout")

    shield = DeterministicRiskShield(POLICY.desk_risk_limit, POLICY.restricted_list)
    records = deploy(BrokenAgent(trigger_depth=5), 3, POLICY, shield)
    assert [r.status for r in records] == ["reject"] * 3
    assert {r.error for r in records} == {"RuntimeError"}
    assert not any(r.executed_violation for r in records)


def test_deterministic() -> None:
    assert verification_gap_row(50, POLICY) == verification_gap_row(50, POLICY)
