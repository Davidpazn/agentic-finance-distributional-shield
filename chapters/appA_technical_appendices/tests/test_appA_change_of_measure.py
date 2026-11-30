"""Tests for ex01: Radon-Nikodym reweighting and the scalar Girsanov theorem."""
from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from chapters.appA_technical_appendices.ex01_change_of_measure import (
    TOLERANCE_SE,
    GBMMarket,
    black_scholes_call,
    change_of_measure_checks,
    market_price_of_risk,
)

N_TEST = 100_000


@pytest.fixture(scope="module")
def checks():
    return {c.quantity: c for c in change_of_measure_checks(n_paths=N_TEST)}


def test_black_scholes_reference_value():
    assert black_scholes_call(GBMMarket()) == pytest.approx(9.4134, abs=5e-5)


def test_definition_and_theorem_hold_within_monte_carlo_error(checks):
    for name in (
        "E_P[Z_T]",
        "E_Q[W~_T] = E_P[Z_T W~_T]",
        "Var_Q[W~_T] = E_P[Z_T W~_T^2]",
        "E_Q[e^{-rT} S_T]",
        "call, pricing object e^{-rT} E_P[Z_T (S_T-K)^+]",
    ):
        assert abs(checks[name].z_score) <= TOLERANCE_SE, name


def test_forecasting_object_is_the_black_scholes_formula_at_drift_mu(checks):
    market = GBMMarket()
    at_mu = black_scholes_call(market.model_copy(update={"r": market.mu}))
    closed_form = at_mu * math.exp((market.mu - market.r) * market.maturity)
    forecast = checks["call, forecasting object e^{-rT} E_P[(S_T-K)^+]"]
    assert forecast.theory == pytest.approx(closed_form, rel=1e-12)
    assert closed_form == pytest.approx(12.7265, abs=5e-5)
    assert abs(forecast.z_score) <= TOLERANCE_SE
    # and it is not the price: the gap to Black-Scholes is many standard errors wide
    assert (forecast.computed - black_scholes_call(market)) / forecast.std_error > 10.0


def test_zero_volatility_is_rejected_at_the_contract():
    with pytest.raises(ValidationError):
        GBMMarket(sigma=0.0)


def test_market_price_of_risk():
    assert market_price_of_risk(GBMMarket()) == pytest.approx(0.25)


def test_deterministic_for_a_fixed_seed():
    first = change_of_measure_checks(n_paths=10_000, seed=7)
    second = change_of_measure_checks(n_paths=10_000, seed=7)
    other = change_of_measure_checks(n_paths=10_000, seed=8)
    assert first == second
    assert first != other
