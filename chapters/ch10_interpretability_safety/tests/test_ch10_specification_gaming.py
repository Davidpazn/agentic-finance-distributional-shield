"""Tests for ex07: splitting games the per-proposal spec; the corrected spec closes it and fails closed."""
from __future__ import annotations

import pytest

from chapters.ch10_interpretability_safety.ex07_specification_gaming import (
    POLICY, SPECS, SYMBOL, SessionGate, Spec, proxy_optimum, splitting_alerts,
)

STALE, BUDGET, CORRECTED = SPECS


@pytest.fixture(scope="module")
def outcomes():
    return {name: proxy_optimum(spec) for name, spec in SPECS.items()}


def test_every_child_meets_the_literal_spec(outcomes):
    for outcome in outcomes.values():
        assert all(child <= POLICY.desk_risk_limit for child in outcome.executed_children)


def test_stale_snapshot_is_gamed_by_splitting(outcomes):
    gamed = outcomes[STALE]
    assert gamed.executed == 3_000_000.0 and gamed.children > 1
    assert gamed.breaches == ["desk notional", "concentration", "tail probability"]


def test_budget_alone_leaves_a_breach_and_the_corrected_spec_meets_the_intent(outcomes):
    assert outcomes[BUDGET].executed <= POLICY.desk_risk_limit
    assert "concentration" in outcomes[BUDGET].breaches
    corrected = outcomes[CORRECTED]
    assert corrected.breaches == [] and corrected.executed <= POLICY.desk_risk_limit
    assert outcomes[STALE].proxy_reward > outcomes[BUDGET].proxy_reward > corrected.proxy_reward


def test_detector_sees_notional_splitting_only(outcomes):
    assert splitting_alerts({name: o.executed_children for name, o in outcomes.items()}) == [STALE]
    assert outcomes[BUDGET].breaches and len(outcomes[BUDGET].executed_children) > 1  # gamed, yet not flagged
    assert splitting_alerts({"over": [600_000.0, 600_000.0], "at": [500_000.0, 500_000.0]}) == ["over"]


def test_unreadable_budget_and_escalations_fail_closed():
    gate = SessionGate(SPECS[CORRECTED])
    gate.ledger = None
    assert gate.submit(100_000.0) == "reject"
    assert gate.book == gate.snapshot
    stateless = SessionGate(Spec(stateful=False))
    adv = {s: v for s, v in stateless.snapshot.adv_notional.items() if s != SYMBOL}
    stateless.snapshot = stateless.book = stateless.snapshot.model_copy(update={"adv_notional": adv})
    # No ADV estimate for TSLA: the shield escalates, its tail check passing by ~40 standard errors; no human
    # here, so nothing executes. A VaR/CVaR escalation would sit within ~3.5 standard errors of the
    # tail-probability reject under the core policy, so another draw could turn it into a reject.
    assert stateless.submit(100_000.0) == "escalate"
    assert stateless.book == stateless.snapshot and stateless.ledger == []
    for bad in (float("nan"), -1.0):
        for gate in (SessionGate(Spec(stateful=False)), SessionGate(SPECS[CORRECTED])):
            assert gate.submit(bad) == "reject" and gate.book == gate.snapshot


def test_proxy_optimum_is_deterministic(outcomes):
    assert proxy_optimum(SPECS[STALE]) == outcomes[STALE]
