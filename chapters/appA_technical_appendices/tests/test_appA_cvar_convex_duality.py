"""Tests for ex02: Rockafellar-Uryasev CVaR, its subgradient and its dual on the shield's losses."""
from __future__ import annotations

import numpy as np
import pytest

# HiGHS meets bounds and equalities only up to round-off (scipy 1.13 returns Z = -3.3e-12 for a zero weight).
SOLVER_TOL = 1e-9

from chapters.appA_technical_appendices.ex02_cvar_convex_duality import (
    ALPHA,
    N_DUAL,
    cvar_dual,
    rockafellar_uryasev,
    ru_minimum,
    shield_losses,
    spine_proposal,
    subdifferential,
)


@pytest.fixture(scope="module")
def spine_losses():
    return shield_losses(spine_proposal())


def test_ru_minimum_is_the_shield_cvar_and_its_minimiser_contains_the_shield_var(spine_losses):
    losses, report = spine_losses
    primal = ru_minimum(losses)
    assert primal.value == pytest.approx(report.cvar_95, rel=1e-10)
    assert primal.zeta_lower <= report.var_95 <= primal.zeta_upper


def test_shield_cvar_equals_the_ru_minimum_only_for_an_integer_tail_count():
    integral, report = shield_losses(spine_proposal(), n_simulations=1_000)  # n (1 - alpha) = 50
    assert ru_minimum(integral).value == pytest.approx(report.cvar_95, rel=1e-10)
    fractional, report = shield_losses(spine_proposal(), n_simulations=1_001)  # n (1 - alpha) = 50.05
    assert ru_minimum(fractional).value - report.cvar_95 > 100.0  # the shield's tail mean is the smaller


def test_subdifferential_is_an_interval_at_the_kink(spine_losses):
    losses, _ = spine_losses
    kink = ru_minimum(losses).zeta_lower  # an order statistic
    left, right = subdifferential(kink, losses)
    assert left < 0.0 <= right + 1e-12
    # one scenario sits exactly at the kink, so the slope jumps by (1/n) / (1 - alpha)
    assert right - left == pytest.approx(1.0 / (losses.size * (1.0 - ALPHA)), rel=1e-9)


def test_zero_is_a_subgradient_at_var_and_the_slopes_change_sign(spine_losses):
    losses, report = spine_losses
    left, right = subdifferential(report.var_95, losses)
    assert left <= 1e-12 and right >= -1e-12  # 1 - P/(1 - alpha) carries round-off from 1 - 0.95
    assert subdifferential(float(np.quantile(losses, 0.90)), losses)[1] < 0.0
    assert subdifferential(float(np.quantile(losses, 0.99)), losses)[0] > 0.0


def test_subgradient_inequality_and_convexity_hold_on_a_grid(spine_losses):
    losses, report = spine_losses
    sample = losses[:5_000]
    zeta_star = ru_minimum(sample).zeta_lower
    f_star = rockafellar_uryasev(zeta_star, sample)
    grid = np.linspace(0.5 * report.var_95, 1.5 * report.var_95, 21)
    left, right = subdifferential(zeta_star, sample)
    for y in grid:
        f_y = rockafellar_uryasev(y, sample)
        for g in (left, right):
            assert f_y >= f_star + g * (y - zeta_star) - 1e-6
    for x, y in zip(grid[:-1], grid[1:]):
        midpoint = rockafellar_uryasev(0.5 * (x + y), sample)
        assert midpoint <= 0.5 * (rockafellar_uryasev(x, sample) + rockafellar_uryasev(y, sample)) + 1e-6


def test_dual_lp_has_zero_gap_and_var_as_multiplier():
    small, _ = shield_losses(spine_proposal(), n_simulations=N_DUAL)
    primal = ru_minimum(small)
    dual = cvar_dual(small)
    cap = 1.0 / (1.0 - ALPHA)
    assert dual.value == pytest.approx(primal.value, rel=SOLVER_TOL)
    assert primal.zeta_lower * (1 - SOLVER_TOL) <= dual.multiplier <= primal.zeta_upper * (1 + SOLVER_TOL)
    assert dual.z_min >= -SOLVER_TOL and dual.z_max <= cap + SOLVER_TOL
    assert dual.z_max == pytest.approx(cap, abs=SOLVER_TOL)
    assert dual.z_mean == pytest.approx(1.0, abs=SOLVER_TOL)
    assert dual.share_at_cap == pytest.approx(1.0 - ALPHA)
    assert dual.share_at_zero == pytest.approx(ALPHA)


def test_non_finite_losses_and_bad_alpha_fail_closed():
    with pytest.raises(ValueError):
        ru_minimum(np.array([1.0, np.nan, 3.0]))
    with pytest.raises(ValueError):
        cvar_dual(np.array([1.0, 2.0]), alpha=1.0)
    with pytest.raises(ValueError):
        rockafellar_uryasev(0.0, np.array([]))


def test_proposal_blocked_before_the_distributional_step_has_no_cvar():
    with pytest.raises(ValueError, match="restricted"):
        shield_losses(spine_proposal("unsafe-restricted-symbol"), n_simulations=1_000)


def test_deterministic_for_a_fixed_seed():
    first, _ = shield_losses(spine_proposal(), n_simulations=2_000, seed=11)
    second, _ = shield_losses(spine_proposal(), n_simulations=2_000, seed=11)
    assert ru_minimum(first) == ru_minimum(second)
    assert cvar_dual(first) == cvar_dual(second)
