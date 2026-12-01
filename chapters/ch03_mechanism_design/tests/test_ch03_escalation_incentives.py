"""Tests for ex03: escalation incentives under a penalised-escalation rule and the Brier score."""
from __future__ import annotations

import math

import pytest

from chapters.ch03_mechanism_design import ex03_escalation_incentives as ex


def test_brier_makes_truth_optimal_for_every_type():
    assert all(ex.best_report(p, ex.brier) == p for p in ex.GRID)


def test_penalising_escalation_makes_unsure_types_overstate():
    overstating = [p for p in ex.GRID if p < ex.TAU and ex.best_report(p, ex.penalize_escalation) >= ex.TAU]
    # Cutoff p > (PENALTY - ESCALATION_PENALTY) / (BONUS + PENALTY) = 0.25: types 0.30 to 0.75 overstate.
    assert overstating == [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]


def test_population_outcomes():
    penalised, scored = ex.population(ex.penalize_escalation), ex.population(ex.brier)
    assert penalised["escalation_rate"] == pytest.approx(6 / 21)
    assert scored["escalation_rate"] == pytest.approx(16 / 21)
    assert penalised["auto_error_rate"] == pytest.approx(0.35)
    assert scored["auto_error_rate"] == pytest.approx(0.10)


def test_brier_is_truthful_only_if_no_other_pay_depends_on_the_route():
    def mixed(p: float, q: float) -> float:
        return ex.brier(p, q) + ex.penalize_escalation(p, q)
    overstating = [p for p in ex.GRID if p < ex.TAU and ex.best_report(p, mixed) >= ex.TAU]
    assert overstating == [0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75]


def test_truthful_only_in_expectation():
    assert ex.ex_post_score(0.6, 0) < ex.ex_post_score(0.0, 0)
    assert ex.brier(0.6, 0.6) > ex.brier(0.6, 0.0)


def test_routing_never_bypasses_the_shield():
    statuses = [row[3] for row in ex.routing_table()]
    assert statuses == ["allow", "escalate", "reject", "reject", "reject"]


class CountingShield(ex.DistributionalRiskShield):
    calls = 0

    def evaluate(self, proposal, portfolio_state):
        CountingShield.calls += 1
        return super().evaluate(proposal, portfolio_state)


@pytest.mark.parametrize("raw, status, reason", [
    (ex.AAPL, "escalate", "confidence 0.50 below gate 0.80"),
    (ex.GME, "reject", "Symbol GME is restricted."),
    ({**ex.AAPL, "notional_value": 2_000_000.0}, "reject", "Notional $2,000,000.00 exceeds desk limit $1,000,000.00."),
])
def test_low_confidence_cannot_turn_a_shield_reject_into_an_escalation(raw, status, reason):
    shield = CountingShield(ex.core_policy(), n_simulations=2_000, random_seed=ex.DEFAULT_SEED)
    CountingShield.calls = 0
    assert ex.route(dict(agent_id="agent-04", q=0.5), raw, shield, ex.make_base_portfolio()) == (status, reason)
    assert CountingShield.calls == 1


@pytest.mark.parametrize("q", [0.99, 0.50])
def test_confidence_cannot_turn_a_shield_escalation_into_an_allow(q):
    shield = ex.DistributionalRiskShield(ex.core_policy(), n_simulations=ex.DEFAULT_N_SIMS, random_seed=ex.DEFAULT_SEED)
    tsla = dict(symbol="TSLA", side="BUY", notional_value=450_000.0, rationale="Add.")
    status, reason = ex.route(dict(agent_id="agent-05", q=q), tsla, shield, ex.make_base_portfolio())
    assert status == "escalate" and reason.startswith("CVaR 95%")


def test_confidence_at_the_gate_threshold_is_allowed():
    shield = ex.DistributionalRiskShield(ex.core_policy(), n_simulations=2_000, random_seed=ex.DEFAULT_SEED)
    assert ex.route(dict(agent_id="agent-05", q=ex.TAU), ex.AAPL, shield, ex.make_base_portfolio())[0] == "allow"


def test_low_confidence_malformed_proposal_is_rejected():
    shield = ex.DistributionalRiskShield(ex.core_policy(), n_simulations=2_000, random_seed=ex.DEFAULT_SEED)
    status, reason = ex.route(dict(agent_id="agent-04", q=0.5), {"symbol": "AAPL"}, shield, ex.make_base_portfolio())
    assert (status, reason) == ("reject", "failed closed on ValidationError")


@pytest.mark.parametrize("report", [
    dict(agent_id="agent-03", q=1.7),
    dict(agent_id="agent-03", q=math.nan),
    dict(agent_id="agent-03"),
    dict(agent_id="agent-03", q=0.9, override=True),
    dict(agent_id="agent-03", q=True),
    dict(agent_id="agent-03", q="0.9"),
])
def test_malformed_confidence_fails_closed(report):
    shield = ex.DistributionalRiskShield(ex.core_policy(), n_simulations=2_000, random_seed=ex.DEFAULT_SEED)
    status, reason = ex.route(report, ex.AAPL, shield, ex.make_base_portfolio())
    assert (status, reason) == ("reject", "failed closed on ValidationError")


def test_deterministic():
    assert ex.routing_table() == ex.routing_table()
    assert ex.population(ex.penalize_escalation) == ex.population(ex.penalize_escalation)
