"""Tests for ex08: cascade liquidation and the crowding-shock stress test."""
from __future__ import annotations

import numpy as np
import pytest

from chapters.ch07_multi_agent import ex08_cascade_stress_test as ex

SEEDS = range(12)


@pytest.fixture(scope="module")
def matrix() -> dict:
    return {row["rho"]: row for row in ex.stress_matrix()}


@pytest.fixture(scope="module")
def by_seed() -> dict:
    return {(rho, seed): ex.crowding_shock(rho, seed) for rho in ex.POLICY_CORRELATION for seed in SEEDS}


def test_a_representative_sale_is_admissible_alone() -> None:
    assert ex.individual_sale_verdict(n_sims=10_000) == "allow"


def test_local_feedback_gain() -> None:
    gains = [ex.feedback_gain(rho) for rho in ex.POLICY_CORRELATION]
    assert gains == pytest.approx([0.6125, 0.8662, 1.9369, 5.0], abs=1e-4)


def test_correlated_policies_fail_the_crowding_shock_under_every_noise_seed(by_seed: dict) -> None:
    for (rho, _seed), row in by_seed.items():
        assert row["passed"] is (rho <= 0.5)


def test_stable_feedback_amplifies_by_at_most_one_over_one_minus_gain(by_seed: dict) -> None:
    for (rho, _seed), row in by_seed.items():
        if row["gain"] < 1.0:
            assert 1.0 <= row["amplification"] <= 1.0 / (1.0 - row["gain"])
        else:
            assert row["amplification"] > ex.AMPLIFICATION_LIMIT
    for rho in (0.0, 0.5):  # and without noise
        quiet = ex.crowding_shock(rho, sigma=0.0)
        assert quiet["amplification"] <= 1.0 / (1.0 - quiet["gain"])


def test_the_price_path_is_continuous_and_the_drawdown_steep_but_continuous_in_the_shock() -> None:
    # A cascading path (shock 3.5, all agents forced to sell): a jump would keep its size under refinement.
    coarse = ex.simulate(1.0, 3.5, n_steps=256, sigma=0.0)["worst_step"]
    fine = ex.simulate(1.0, 3.5, n_steps=4096, sigma=0.0)["worst_step"]
    assert abs(coarse) > 0.005 and abs(fine) < abs(coarse) / 8  # 0.72% -> 0.045%: shrinks with dt

    def largest_rise(step: float) -> float:
        grid = np.arange(2.6, 3.6 + 1e-9, step)
        return float(np.max(np.diff([ex.simulate(1.0, shock, sigma=0.0)["drawdown"] for shock in grid])))

    coarse_rise, fine_rise = largest_rise(0.2), largest_rise(0.002)
    assert coarse_rise > 0.03 and fine_rise < 0.01 and fine_rise < coarse_rise / 5  # 4.2% -> 0.39%: no jump


def test_runaway_rows_fail_on_every_seed_and_the_range_shows_what_one_seed_cannot_separate(matrix: dict) -> None:
    assert all(matrix[rho]["spread"][1] <= ex.AMPLIFICATION_LIMIT for rho in (0.0, 0.5))
    assert all(matrix[rho]["spread"][0] > ex.AMPLIFICATION_LIMIT for rho in (0.9, 1.0))
    stable, runaway = ex.stress_matrix((0.6, 0.65))
    assert stable["gain"] < 1.0 < runaway["gain"]
    assert runaway["spread"][0] < stable["spread"][1]  # one seed cannot tell these two rows apart
    assert stable["passed"] and not runaway["passed"]  # the verdict fails closed over the seeds


def test_calm_scenarios_favour_correlated_policies(matrix: dict) -> None:
    assert matrix[1.0]["drawdowns"][0] < matrix[0.0]["drawdowns"][0]  # why a single-scenario test misleads


def test_errors_and_non_finite_metrics_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    with np.errstate(invalid="ignore"):
        assert ex.stress_matrix((1.5,))[0]["passed"] is False  # sqrt(1 - rho) is not real

    def broken(rho: float, shock: float, *args: object, **kwargs: object) -> dict:
        raise FloatingPointError("overflow in the price path")

    monkeypatch.setattr(ex, "simulate", broken)
    assert ex.stress_matrix((0.0,)) == [{"rho": 0.0, "passed": False, "error": "FloatingPointError"}]


def test_stress_matrix_is_deterministic(matrix: dict) -> None:
    assert ex.stress_matrix((1.0,))[0] == matrix[1.0]
