"""Tests for ex06: CVaR as an expectation, the dual step and its printed sign, projection, and the four runs."""
from __future__ import annotations

import math

import numpy as np
import pytest

from chapters.ch06_rl_for_llm_agents import ex06_primal_dual_cmdp as ex06

RUNS = {r.label: r for r in ex06.run()}


def test_cvar_estimator_matches_the_normal_closed_form_and_its_rockafellar_uryasev_form() -> None:
    losses = np.random.default_rng(3).standard_normal(400_000)
    closed_form = math.exp(-1.6448536269514722 ** 2 / 2) / math.sqrt(2 * math.pi) / 0.05
    assert math.isclose(ex06.cvar(losses), closed_form, rel_tol=0.01)
    assert math.isclose(float(ex06.rockafellar_uryasev_cost(losses).mean()), ex06.cvar(losses), rel_tol=0.01)


def test_dual_multiplier_diverges_under_the_printed_sign_on_a_feasible_policy() -> None:
    nu_printed, nu_corrected, c_max, g_hat, step = 0.0, 0.0, 0.05, 0.03, 0.5
    for k in range(1, 201):
        nu_printed = ex06.dual_step(nu_printed, g_hat, c_max, step, "as_printed")
        nu_corrected = ex06.dual_step(nu_corrected, g_hat, c_max, step, "corrected")
        assert math.isclose(nu_printed, k * step * (c_max - g_hat))
    assert nu_corrected == 0.0
    assert ex06.dual_step(0.0, 0.08, c_max, step, "corrected") > 0.0


def test_dual_step_fails_closed_on_a_non_finite_estimate() -> None:
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ex06.dual_step(0.3, bad, 0.05, 1.0)


def test_projection_keeps_every_step_admissible_and_fails_closed_on_non_finite_proposals() -> None:
    rng = np.random.default_rng(4)
    noise = 50.0 * rng.standard_normal((1_000, ex06.HORIZON_DAYS))
    returns = rng.standard_normal((1_000, ex06.HORIZON_DAYS))
    _, excess, days = ex06.simulate(0.0, noise, returns, ex06.TIGHT_Q_MAX, project_position=True)
    assert excess.max() == 0.0 and days.max() == 0.0
    total, excess, _ = ex06.simulate(float("nan"), noise, returns, ex06.TIGHT_Q_MAX, project_position=True)
    assert np.array_equal(total, np.zeros(1_000)) and excess.max() == 0.0


def test_iterates_oscillate_but_their_time_average_meets_the_budget_across_seeds_and_stopping_points() -> None:
    shipped = RUNS["CVaR binds, sign corrected"]
    assert shipped.c_max == 0.05
    assert shipped.cvar_high - shipped.cvar_low > 0.01  # the last iterate is not a settled value
    runs = [shipped] + [ex06.train_primal_dual("seed", 0.05, ex06.LOOSE_Q_MAX, seed=seed) for seed in (1, 2)]
    runs += [ex06.train_primal_dual("stop", 0.05, ex06.LOOSE_Q_MAX, outer_iterations=m) for m in (250, 350)]
    averages = [run.cvar for run in runs]
    assert all(0.0475 <= run.cvar <= 0.0535 for run in (runs[0], runs[3], runs[4]))  # README: 0.048 to 0.053
    assert all(abs(a - 0.05) < 0.005 for a in averages)
    assert abs(float(np.mean(averages)) - 0.05) < 0.0025
    assert all(run.nu > 0.0 and run.theta < ex06.LOOSE_Q_MAX - 0.3 for run in runs)
    assert shipped.training_breach_rate == 0.0


def test_printed_sign_ends_infeasible_with_a_zero_multiplier() -> None:
    run = RUNS["CVaR binds, sign as printed"]
    assert run.nu == 0.0 and run.theta == ex06.LOOSE_Q_MAX and run.cvar > 2 * run.c_max


def test_projection_never_breaches_but_a_multiplier_on_a_hard_limit_does() -> None:
    projected, multiplier = RUNS["position binds, projection"], RUNS["position binds, multiplier"]
    assert projected.training_breach_rate == 0.0 and projected.theta == ex06.TIGHT_Q_MAX
    assert projected.nu == 0.0 and projected.cvar < projected.c_max
    assert multiplier.training_breach_rate > 0.0 and multiplier.nu_position > 0.0
    assert multiplier.expected_return < projected.expected_return


def test_deterministic() -> None:
    first = ex06.train_primal_dual("short", ex06.CVAR_BUDGET, ex06.LOOSE_Q_MAX, outer_iterations=10)
    assert ex06.train_primal_dual("short", ex06.CVAR_BUDGET, ex06.LOOSE_Q_MAX, outer_iterations=10) == first
