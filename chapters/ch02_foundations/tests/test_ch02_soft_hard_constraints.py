"""Tests for ex06: Definition (CMDP), Theorem (Lagrangian duality) and Remark (Soft vs. hard)."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from chapters.ch02_foundations import ex06_soft_hard_constraints as ex06


@pytest.fixture(scope="module")
def solution():
    return ex06.solve_cmdp()


def _deterministic():
    return [np.eye(3)[list(acts)] for acts in itertools.product(range(3), repeat=2)]


def test_occupancy_measures_satisfy_the_flow_equations():
    for policy in _deterministic():
        rho = ex06.occupancy(policy)
        assert rho.sum() == pytest.approx(1.0 / (1.0 - ex06.GAMMA))
        inflow = ex06.MU0 + ex06.GAMMA * np.einsum("sa,sat->t", rho, ex06.P)
        assert rho.sum(axis=1) == pytest.approx(inflow)


def test_lp_optimum_is_the_binding_mixture_of_the_two_policies_tied_at_lambda_star(solution):
    v_star, lam_star, rho = solution
    (r_hi, c_hi), (r_lo, c_lo) = (ex06.reward_and_cost(ex06.occupancy(np.eye(3)[acts])) for acts in ([1, 0], [0, 0]))
    assert lam_star == pytest.approx((r_hi - r_lo) / (c_hi - c_lo), rel=1e-9)  # independent arithmetic
    assert v_star == pytest.approx(r_lo + (r_hi - r_lo) * (ex06.BUDGET - c_lo) / (c_hi - c_lo), rel=1e-9)
    assert lam_star > 0 and ex06.reward_and_cost(rho)[1] == pytest.approx(ex06.BUDGET)  # complementary slackness


def test_lagrangian_duality(solution):
    v_star, lam_star, rho = solution
    r, c = ex06.reward_and_cost(rho)
    best_penalised = max(ex06.reward_and_cost(ex06.occupancy(p))[0] - lam_star * ex06.reward_and_cost(ex06.occupancy(p))[1]
                         for p in _deterministic())
    assert r - lam_star * c == pytest.approx(best_penalised, abs=1e-9)  # optimal for r - lambda* c
    dual_min = minimize_scalar(ex06.dual, bounds=(0.0, 5.0), method="bounded", options={"xatol": 1e-10})
    assert dual_min.fun == pytest.approx(v_star, abs=1e-6) and dual_min.x == pytest.approx(lam_star, abs=1e-6)
    assert min(ex06.reward_and_cost(ex06.occupancy(p))[1] for p in _deterministic()) < ex06.BUDGET  # Slater


def test_soft_penalties_give_no_feasibility_guarantee_and_no_deterministic_policy_reaches_v_star(solution):
    table = ex06.comparison().set_index("method")
    soft = table.loc["soft penalty, fixed lambda"]
    assert soft["feasible"].tolist() == [False, False, True]
    assert soft["reward"].iloc[-1] < solution[0]  # the feasible soft penalty gives up reward
    assert table.loc["best deterministic feasible", "reward"] < solution[0] - 1.0  # the optimum must randomise


def test_dual_ascent_oscillates_and_only_its_averages_approach_the_optimum(solution):
    v_star, lam_star, _ = solution
    iterates = ex06.dual_ascent()
    tail = iterates.tail(200)
    assert (tail["cost"] > ex06.BUDGET).any() and (tail["cost"] <= ex06.BUDGET).any()  # infeasible and over-cautious
    assert tail["lambda"].max() - tail["lambda"].min() > 0.05  # no snapshot converges
    assert iterates["lambda"].mean() == pytest.approx(lam_star, abs=0.1)
    assert iterates["reward"].mean() == pytest.approx(v_star, abs=0.05)
    assert iterates["cost"].mean() == pytest.approx(ex06.BUDGET, abs=0.05)


def test_the_printed_dual_ascent_row_is_the_mean_of_the_iterates():
    row, iterates = ex06.comparison().iloc[-1], ex06.dual_ascent()
    assert row["method"].startswith("hard: dual ascent, mean of")
    assert (row["lambda"], row["reward"], row["cost"]) == pytest.approx(
        (iterates["lambda"].mean(), iterates["reward"].mean(), iterates["cost"].mean()))
    assert not row["feasible"]


def test_averaged_cost_and_reward_converge_while_the_averaged_multiplier_stalls(solution):
    v_star, lam_star, _ = solution
    short, long = ex06.dual_ascent(n=3_000), ex06.dual_ascent(n=30_000)
    for column, target in (("cost", ex06.BUDGET), ("reward", v_star)):
        ratio = abs(short[column].mean() - target) / abs(long[column].mean() - target)
        assert 5.0 < ratio < 20.0  # about 1/n
    assert -ex06.STEP < long["lambda"].mean() - lam_star < -0.04  # within one step, not converging


@pytest.mark.parametrize("budget", [1.0, 0.0, -3.0])
def test_an_unattainable_budget_deploys_nothing(budget: float):
    assert ex06.solve_cmdp(budget) is None


def test_deterministic():
    assert ex06.comparison().equals(ex06.comparison())
