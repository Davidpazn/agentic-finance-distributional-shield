"""Tests for ex02: the five obstruction Propositions of Chapter 5."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from chapters.ch05_stochastic_control import ex02_five_obstructions as ex

N_SIMS = 5_000


@pytest.mark.parametrize("u_bar", [0.0, 25.0])
def test_price_depends_on_action_bias_is_eta_u_dt(u_bar: float) -> None:
    n = 200_000
    tol = 4 * ex.SIGMA_PRICE * np.sqrt(2.0 / n)  # two independent samples: the fitted history and the realised moves
    for row in ex.price_depends_on_action(n_paths=n, u_bar=u_bar):
        assert row["bias_mc"] == pytest.approx(ex.ETA_IMPACT * (row["u"] - u_bar) * ex.DT, abs=tol)
        assert row["forecast"] == pytest.approx(ex.ETA_IMPACT * u_bar * ex.DT, abs=tol)  # unbiased where it was trained
        assert (abs(row["bias_mc"]) > 0.4) == (row["u"] != u_bar)


def test_point_forecast_insufficient_mean_variance_example() -> None:
    rows = ex.point_forecasts_are_generically_insufficient(mean=0.001)
    for row in rows:
        assert row["a_closed_form"] == pytest.approx(0.001 / (ex.GAMMA_MV + ex.LAMBDA_MV * row["var"]))
        assert row["a_star"] == pytest.approx(row["a_closed_form"], abs=5.0)  # grid step 5
        assert row["regret_other_action"] > 0.0
    assert rows[0]["a_star"] != pytest.approx(rows[1]["a_star"], rel=0.5)


def test_constraints_are_endogenous_concentration_headroom() -> None:
    t0, t1 = ex.constraints_are_endogenous(n_simulations=N_SIMS)
    assert (t0["status"], t1["status"]) == ("allow", "reject")
    assert t1["reason"].startswith("Single-symbol exposure 50.00%")
    cap = 0.45 * 2_500_000.0
    assert t0["headroom"] == pytest.approx(cap - 650_000.0, abs=100.0)
    assert t1["headroom"] == pytest.approx(cap - 950_000.0, abs=100.0)


def test_headroom_search_fails_closed() -> None:
    class BrokenShield(DistributionalRiskShield):
        def evaluate(self, proposal, portfolio_state):  # type: ignore[override]
            raise RuntimeError("risk engine unavailable")

    state = make_base_portfolio()
    assert ex.largest_admissible_buy(BrokenShield(core_policy()), state, "AAPL", 1e6) == 0.0
    shield = DistributionalRiskShield(core_policy(), n_simulations=N_SIMS)
    assert ex.largest_admissible_buy(shield, state, "ZZZZ", 1e6) == 0.0  # outside the risk universe


def test_bellman_beats_greedy_and_is_optimal_by_enumeration() -> None:
    m = ex.myopic_optimization_is_generically_suboptimal()
    assert m["greedy_schedule"] == [1, 1, 1, 1, 6] and m["greedy_value"] == pytest.approx(-63.0)
    assert m["bellman_value"] == pytest.approx(m["V0"]) == pytest.approx(-30.4)

    def value(schedule: tuple[int, ...]) -> float:
        q, total = ex.Q0, 0.0
        for a in schedule:
            total, q = total - (ex.ETA_TEMP * a**2 + ex.LAMBDA_HOLD * (q - a) ** 2), q - a
        return total

    best = max(value(s) for s in itertools.product(range(ex.Q0 + 1), repeat=ex.HORIZON) if sum(s) == ex.Q0)
    assert best == pytest.approx(m["bellman_value"])


def test_equilibrium_sharpe_decays_with_capital() -> None:
    rows = ex.data_generating_process_is_an_equilibrium_object()
    for r in rows:
        assert r["sharpe_theory"] == pytest.approx((ex.ALPHA_HIST - ex.PSI * r["own_capital_bn"]) / ex.SIGMA_ANNUAL)
        assert r["sharpe_predicted"] == pytest.approx(1.0)
    realised = np.array([r["sharpe_realised"] for r in rows])
    theory = np.array([r["sharpe_theory"] for r in rows])
    assert np.all(np.diff(realised) < 0)
    # common random numbers: the Monte-Carlo noise cancels in the differences
    np.testing.assert_allclose(np.diff(realised), np.diff(theory), rtol=0.02)


def test_deterministic() -> None:
    assert ex.price_depends_on_action(n_paths=1_000) == ex.price_depends_on_action(n_paths=1_000)
    assert ex.data_generating_process_is_an_equilibrium_object(years=5) == \
        ex.data_generating_process_is_an_equilibrium_object(years=5)
    assert ex.constraints_are_endogenous(n_simulations=N_SIMS) == ex.constraints_are_endogenous(n_simulations=N_SIMS)
