"""Tests for ex06: the hedging-cost proposition, its context-growth form, and the 50-versus-5-turn ratio."""
from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from chapters.ch03_mechanism_design import ex06_hedging_cost as ex


def test_z_is_the_gaussian_quantile():
    assert ex.z(0.01) == pytest.approx(2.326348, abs=1e-6)


def test_equation_hedging_cost():
    s, zv = 0.07, ex.z() * 0.07 * ex.V
    assert ex.hedging_cost(s) == pytest.approx(ex.C * zv)  # d = 0: c z sigma V
    assert ex.hedging_cost(s, 50_000.0) == pytest.approx(ex.C * (zv - 50_000.0))
    assert ex.hedging_cost(s, zv + 1.0) == 0.0  # the budget absorbs the whole tail


def test_doubling_sigma_doubles_the_bill_only_without_a_budget():
    assert ex.hedging_cost(0.1) == pytest.approx(2.0 * ex.hedging_cost(0.05))
    s5 = ex.sigma(ex.T_SHORT)
    a = ex.z() * s5 * ex.V
    assert ex.doubling_factor(s5, 0.0) == pytest.approx(2.0)
    assert ex.doubling_factor(s5, ex.D_BUDGET) == pytest.approx((2 * a - ex.D_BUDGET) / (a - ex.D_BUDGET))
    assert ex.doubling_factor(s5, ex.D_BUDGET) == pytest.approx(3.55, abs=0.01)
    assert ex.doubling_factor(s5, 200_000.0) == math.inf  # the budget covers z sigma V: the bill at sigma is zero
    assert ex.doubling_factor(0.0, 0.0) == math.inf


def test_context_growth_form():
    for t in (0, 5, 50):
        printed = ex.C * max(ex.z() * ex.SIGMA0 * ex.V * math.sqrt(1 + ex.LAMBDA * t) - ex.D_BUDGET, 0.0)
        assert ex.hedging_cost(ex.sigma(t), ex.D_BUDGET) == pytest.approx(printed)


def test_without_a_budget_the_ratio_stays_below_sqrt_ten():
    assert ex.cost_ratio(0.0) == pytest.approx(math.sqrt(11 / 2))  # lambda = 0.2
    for lam in np.logspace(-3, 3, 25):
        assert ex.cost_ratio(0.0, lam) < ex.ZERO_BUDGET_RATIO_BOUND < 10.0
    assert ex.cost_ratio(0.0, 1e9) == pytest.approx(math.sqrt(10.0), rel=1e-6)


def test_with_a_budget_the_ratio_reaches_ten():
    d_star = ex.order_of_magnitude_budget()
    assert ex.cost_ratio(d_star) == pytest.approx(10.0)
    assert ex.cost_ratio(d_star - 1.0) < 10.0
    assert d_star / (ex.z() * ex.sigma(ex.T_SHORT) * ex.V) == pytest.approx(0.8505, abs=1e-4)


def test_monte_carlo_gaussian_hits_alpha_and_heavy_tails_under_hedge():
    assert ex.monte_carlo_check("normal").exceedance == pytest.approx(ex.ALPHA, abs=1e-3)
    assert ex.monte_carlo_check("student_t").exceedance > ex.ALPHA + 2e-3
    assert ex.monte_carlo_check("student_t", alpha=0.05).exceedance == pytest.approx(0.0326, abs=3e-3)  # theory, t3


@pytest.mark.parametrize("kwargs", [
    dict(sig=math.nan), dict(sig=-0.1), dict(sig=0.05, d=-1.0), dict(sig=0.05, alpha=0.6),
    dict(sig=0.05, c=-0.001), dict(sig=0.05, v=math.inf),
])
def test_invalid_inputs_raise_instead_of_pricing(kwargs):
    with pytest.raises(ValidationError):
        ex.hedging_cost(**kwargs)


def test_deterministic():
    assert ex.monte_carlo_check("student_t") == ex.monte_carlo_check("student_t")
