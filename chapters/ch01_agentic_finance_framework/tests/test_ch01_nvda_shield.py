"""Pins the NVDA example: what reproduces, what does not, and why; and that the worst law decides."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from agentic_spine import DistributionalShieldDecision
from chapters.ch01_agentic_finance_framework.ex03_nvda_distributional_shield import (
    REGIMES,
    TEXT,
    AuditPacket,
    RobustGate,
    commits,
    robust_gate,
    run_example,
)
from chapters.ch01_agentic_finance_framework.scenario import (
    COUNTEROFFER_NOTIONAL,
    NAV,
    ORDER_NOTIONAL,
    nvda_buy,
    nvda_scenario,
)

MC_TOL = 3e-4  # fractions of NAV: the 50,000-draw estimates against the closed form under the normal law
Z, CVAR_FACTOR = norm.ppf(0.95), norm.pdf(norm.ppf(0.95)) / 0.05


@pytest.fixture(scope="module")
def r():
    return run_example()


def _sigma(notional: float) -> float:
    """Closed-form standard deviation of the post-action one-day loss, as a fraction of NAV."""
    book, _ = nvda_scenario()
    e = np.array([book.current_exposure[s] for s in book.symbols])
    e[book.symbols.index("NVDA")] += notional
    return float(np.sqrt(e @ np.array(book.covariance_matrix) @ e)) / NAV


def _decision(status: str) -> DistributionalShieldDecision:
    return DistributionalShieldDecision(audit_id="t", status=status, reason="r", deterministic_rules=[], proposal_payload={})


def test_order_size_and_weight_reproduce(r):
    assert ORDER_NOTIONAL == 75_000_000.0
    assert round(r["weight"], 3) == TEXT["weight"]
    assert r["verdict"].status == TEXT["verdict"]
    assert r["verdict"].deterministic_rules[-1] == "CONCENTRATION_CHECK"
    assert r["verdict"].distributional_report is None  # the shield stops before the Monte Carlo step


def test_var_cvar_and_tail_probability_match_the_closed_form(r):
    sigma, policy = _sigma(ORDER_NOTIONAL), r["policy"]
    assert r["metrics"].var_95 == pytest.approx(Z * sigma, abs=MC_TOL)
    assert r["metrics"].cvar_95 == pytest.approx(CVAR_FACTOR * sigma, abs=MC_TOL)
    assert r["metrics"].p_loss_gt_limit == pytest.approx(1 - norm.cdf(policy.loss_limit / NAV / sigma), abs=5e-4)
    assert r["metrics"].var_95 < policy.max_var_95 / NAV < TEXT["var_95"]


def test_printed_var_pair_exceeds_the_normal_law_bound(r):
    increment = r["metrics"].var_95 - r["pre"].var_95
    assert increment <= r["bound"] + MC_TOL
    assert Z * (_sigma(ORDER_NOTIONAL) - _sigma(0.0)) <= r["bound"]
    assert r["bound"] == pytest.approx(0.0034, abs=0.0001)
    assert TEXT["var_95"] - r["policy"].max_var_95 / NAV > r["bound"]


def test_cvar_to_var_ratio(r):
    assert r["metrics"].cvar_95 / r["metrics"].var_95 == pytest.approx(CVAR_FACTOR / Z, abs=0.03)
    assert TEXT["cvar_95"] / TEXT["var_95"] == pytest.approx(1.735, abs=0.001)


def test_robust_gate(r):
    order_gate, counter_gate = r["robust"]["order"], r["robust"]["counteroffer"]
    assert not order_gate.passed and counter_gate.passed
    for gate in (order_gate, counter_gate):
        assert gate.sup_cvar_95 == max(gate.by_regime.values()) >= gate.by_regime["normal"]


def test_robust_gate_fails_closed():
    book, policy = nvda_scenario()
    bad = {**REGIMES, "student_t_df2": {"distribution": "student_t", "student_t_df": 2}}
    gate = robust_gate(nvda_buy(COUNTEROFFER_NOTIONAL), book, policy, bad, n_sims=2_000)
    assert not gate.passed and gate.sup_cvar_95 is None and "ValueError" in gate.error
    empty = robust_gate(nvda_buy(COUNTEROFFER_NOTIONAL), book, policy, {}, n_sims=2_000)
    assert not empty.passed and empty.error == "empty ambiguity set"


def test_commitment_needs_an_allow_and_the_worst_law():
    passing, failing = RobustGate(passed=True), RobustGate(passed=False)
    assert commits(_decision("allow"), passing)
    assert not commits(_decision("escalate"), passing) and not commits(_decision("reject"), passing)
    assert not commits(_decision("allow"), failing)


@pytest.mark.parametrize("extra", [
    {"crisis_9x_covariance": {"distribution": "normal", "stress_multiplier": 9.0}},
    {"student_t_df2": {"distribution": "student_t", "student_t_df": 2}},
])
def test_a_breaching_or_failing_law_stops_the_counteroffer(extra):
    run = run_example(n_sims=5_000, regimes={**REGIMES, **extra})
    assert run["counter_verdict"].status == "allow" and not run["robust"]["counteroffer"].passed
    assert run["packet"].committed_action is None


def test_counteroffer_and_audit_packet(r):
    packet = r["packet"]
    assert r["counter_verdict"].status == "allow"
    assert packet.committed_action["notional_value"] == COUNTEROFFER_NOTIONAL
    assert list(AuditPacket.model_fields) == [
        "original_proposal", "portfolio_state", "covariance_snapshot", "mandate_version",
        "risk_metrics", "shield_verdict", "counteroffer", "committed_action",
    ]
    assert len(packet.original_proposal) == len(packet.covariance_snapshot) == 64


def test_rejected_counteroffer_never_commits():
    rejected = run_example(n_sims=5_000, counter_notional=60_000_000.0)
    assert rejected["counter_verdict"].status == "reject"
    assert rejected["packet"].committed_action is None


def test_deterministic(r):
    assert run_example()["packet"] == r["packet"]
