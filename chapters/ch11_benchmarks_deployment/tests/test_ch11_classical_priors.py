"""Tests for ex01: the four closed-form priors and the Avellaneda--Stoikov spread as printed."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from agentic_spine import build_covariance
from chapters.ch11_benchmarks_deployment import ex01_classical_priors as ex


def test_markowitz_solves_first_order_condition_and_scales_with_one_over_lambda():
    sigma = build_covariance(ex.EQUITIES)
    w = ex.markowitz_weights(ex.MU_DAILY, sigma, 5.0)
    assert np.allclose(5.0 * sigma @ w, ex.MU_DAILY)
    assert np.allclose(ex.markowitz_weights(ex.MU_DAILY, sigma, 10.0), w / 2)


def test_markowitz_fails_closed_on_indefinite_covariance():
    with pytest.raises(np.linalg.LinAlgError):
        ex.markowitz_weights(np.ones(2), np.array([[1.0, 2.0], [2.0, 1.0]]), 1.0)
    with pytest.raises(ValueError):
        ex.markowitz_weights(np.ones(2), np.eye(2), 0.0)


def test_markowitz_ranking_survives_estimation_noise_better_than_signs_and_sizes():
    noise = ex.markowitz_noise_study()
    assert noise["rank_corr"] > 0.8
    assert noise["signs_kept"] < 0.8 and noise["swing"] > 0.3


def test_merton_one_over_gamma_sigma_squared():
    assert ex.merton_fraction(0.07, 0.03, 2.0, 0.20) == pytest.approx(0.5)
    assert ex.merton_fraction(0.07, 0.03, 2.0, 0.40) == pytest.approx(0.5 / 4)
    assert ex.merton_fraction(0.07, 0.03, 4.0, 0.20) == pytest.approx(0.5 / 2)


def test_ac_schedule_endpoints_twap_limit_and_front_loading():
    t = np.linspace(0.0, 1.0, 11)
    x = ex.ac_schedule(100.0, 2.0, 1.0, t)
    assert x[0] == pytest.approx(100.0) and x[-1] == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.diff(x) < 0)
    assert np.allclose(ex.ac_schedule(100.0, 1e-8, 1.0, t), ex.ac_schedule(100.0, 0.0, 1.0, t))
    mid = [float(ex.ac_schedule(1.0, k, 1.0, 0.5)) for k in (0.0, 1.0, 2.0, 8.0)]
    assert mid == sorted(mid, reverse=True)
    assert ex.ac_kappa(lam=2.0, sigma=3.0, eta=0.5) == pytest.approx(math.sqrt(2.0 * 9.0 / 0.5))


@pytest.mark.parametrize("kappa,t", [(-1.0, 0.5), (float("nan"), 0.5), (1.0, 1.5)])
def test_ac_schedule_rejects_invalid_inputs(kappa, t):
    with pytest.raises(ValueError):
        ex.ac_schedule(100.0, kappa, 1.0, t)


def test_as_reservation_price_skews_against_inventory():
    r = [ex.as_reservation_price(100.0, q, 0.1, 2.0, 1.0, 0.0) for q in (-2.0, 0.0, 2.0)]
    assert r == pytest.approx([100.8, 100.0, 99.2])


def test_as_spread_as_printed_differs_from_avellaneda_stoikov_2008():
    g, s, k, T = ex.AS_GAMMA, ex.AS_SIGMA, ex.AS_K, ex.AS_T
    up, down = ex.as_offsets_as_printed(g, s, k, T, 0.0)
    half = ex.as_half_spread(g, s, k, T, 0.0)
    assert 2 * half == pytest.approx(g * s**2 * T + 2 / g * math.log(1 + g / k))
    assert up + down == pytest.approx(2 * g * s**2 * T)
    assert up + down != pytest.approx(2 * half)
    assert down < 0, "the printed bid offset puts the bid above the reservation price"
    up_T, down_T = ex.as_offsets_as_printed(g, s, k, T, T)
    assert up_T + down_T == pytest.approx(0.0), "the printed total spread vanishes at t = T"
    assert 2 * ex.as_half_spread(g, s, k, T, T) == pytest.approx(2 / g * math.log(1 + g / k))


def test_prior_table_is_deterministic():
    pd.testing.assert_frame_equal(ex.prior_table(), ex.prior_table())
