"""Tests for ex06: Proposition (Finite-horizon reflexive amplification bound) and its regime gate."""
from __future__ import annotations

import numpy as np
import pytest

from agentic_spine import ProposedAction, core_policy
from chapters.ch05_stochastic_control import ex06_reflexivity_gate as ex

N_SIMS = 5_000


@pytest.mark.parametrize("rho_amp", [0.0, 0.3, 0.9, 1.0, 1.05, 1.5])
@pytest.mark.parametrize("T", [1, 2, 7, 30])
def test_printed_forms_agree_and_the_recursion_attains_the_bound(rho_amp: float, T: int) -> None:
    target = ex.delta_weighted_sum(rho_amp, T, 0.01)
    for form in (ex.delta_double_sum, ex.delta_closed_form, ex.delta_by_recursion):
        assert form(rho_amp, T, 0.01) == pytest.approx(target, rel=1e-9)


def test_growth_regimes_linear_quadratic_exponential() -> None:
    rho, T = 0.5, 200
    assert ex.delta_weighted_sum(rho, 2 * T, 1.0) - ex.delta_weighted_sum(rho, T, 1.0) == pytest.approx(T / (1 - rho))
    assert ex.delta_weighted_sum(1.0, T, 1.0) == pytest.approx(T * (T + 1) / 2)
    ratio = ex.delta_weighted_sum(1.2, 101, 1.0) / ex.delta_weighted_sum(1.2, 100, 1.0)
    assert ratio == pytest.approx(1.2, rel=1e-3)


def test_closed_form_is_ill_conditioned_near_one() -> None:
    stable, printed = ex.delta_weighted_sum(1 + 1e-9, 20, 1.0), ex.delta_closed_form(1 + 1e-9, 20, 1.0)
    assert stable == pytest.approx(210.0, rel=1e-6)
    assert abs(printed - stable) > 1.0


def test_regime_decisions() -> None:
    d = ex.regime_decisions(n_simulations=N_SIMS)
    assert [d[k].status for k in ("calm", "crowded", "squeeze", "no data")] == ["allow", "reject", "escalate", "reject"]
    assert d["crowded"].reason.startswith("Notional $300,000.00 exceeds desk limit")
    assert d["calm"].notional_authority > d["crowded"].notional_authority > d["squeeze"].notional_authority
    assert d["calm"].horizon_for_trade > d["crowded"].horizon_for_trade > d["squeeze"].horizon_for_trade
    rho_hat, se = ex.estimate_rho(ex.simulate_flow(ex.REGIMES["calm"]))
    assert abs(rho_hat - ex.REGIMES["calm"]) < 4 * se


def test_gate_acts_on_the_upper_confidence_bound() -> None:
    proposal = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="r")
    flow = ex.simulate_flow(1.0, n=30, seed=20)  # a short window: rho_hat passes, its upper bound does not
    rho_hat, se = ex.estimate_rho(flow)
    assert rho_hat < ex.RHO_HUMAN - 0.02 and rho_hat + ex.Z_UCB * se > ex.RHO_HUMAN + 0.02
    decision = ex.autonomy_gate(flow, proposal, core_policy(), n_simulations=N_SIMS)
    assert decision.status == "escalate" and decision.rho_ucb == pytest.approx(rho_hat + ex.Z_UCB * se)
    calm = ex.regime_decisions(n_simulations=N_SIMS)["calm"]
    expected = min(core_policy().desk_risk_limit,
                   ex.BUDGET / ex.delta_weighted_sum(calm.rho_ucb, ex.T_REVIEW, ex.EPS_PER_DOLLAR))
    assert calm.notional_authority == pytest.approx(expected) and calm.rho_ucb > calm.rho_hat


def test_gate_fails_closed() -> None:
    proposal = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="r")
    flow = ex.simulate_flow(0.6)
    flow[10] = np.nan
    for bad in (flow, np.zeros(100), ex.simulate_flow(0.6, n=5)):
        decision = ex.autonomy_gate(bad, proposal, core_policy(), n_simulations=N_SIMS)
        assert decision.status == "reject" and "ValueError" in decision.reason
        assert decision.notional_authority is None


def test_deterministic() -> None:
    assert ex.regime_decisions(n_simulations=N_SIMS) == ex.regime_decisions(n_simulations=N_SIMS)
