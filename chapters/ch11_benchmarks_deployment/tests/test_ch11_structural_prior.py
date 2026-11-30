"""Tests for ex02: the structural-prior lemma's decomposition and its learning-curve consequence."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chapters.ch11_benchmarks_deployment import ex02_structural_prior as ex


@pytest.fixture(scope="module")
def curve() -> pd.DataFrame:
    return ex.learning_curve(n_grid=(1, 5, 50), reps=40, seed=1)


def test_optimum_dominates_and_misspecification_gap_is_positive():
    j_star = ex.objective(ex.optimal_schedule(ex.C_TRUE), ex.C_TRUE)
    assert j_star <= ex.objective(ex.classical_schedule(), ex.C_TRUE)
    assert j_star <= ex.objective(ex.hybrid_schedule(ex.C_TRUE), ex.C_TRUE)
    assert ex.epsilon_mis() > 0


def test_every_learner_liquidates_the_parent_order():
    c_hat = ex.estimated_cost_coefficients(3, np.random.default_rng(0))
    for v in (ex.classical_schedule(), ex.hybrid_schedule(c_hat), ex.optimal_schedule(c_hat)):
        assert v.sum() == pytest.approx(ex.X0)


def test_in_class_hybrid_gap_is_at_most_epsilon_mis_because_zero_residual_is_in_the_class():
    j_star = ex.objective(ex.optimal_schedule(ex.C_TRUE), ex.C_TRUE)
    gap = ex.to_bps(ex.objective(ex.hybrid_schedule(ex.C_TRUE), ex.C_TRUE) - j_star)
    assert 0 <= gap <= ex.epsilon_mis()
    assert gap < 0.01 * ex.epsilon_mis(), "the 4-function residual recovers most of the misspecification gap"


def test_residual_erm_is_never_worse_than_the_prior_in_sample():
    rng = np.random.default_rng(4)
    for n in (1, 2, 10):
        c_hat = ex.estimated_cost_coefficients(n, rng)
        assert ex.objective(ex.hybrid_schedule(c_hat), c_hat) <= ex.objective(ex.classical_schedule(), c_hat)


def test_hybrid_beats_from_scratch_and_from_scratch_starts_below_the_prior(curve):
    assert (curve["hybrid_gap_bps"] < curve["scratch_gap_bps"]).all()
    assert curve["hybrid_gap_bps"].is_monotonic_decreasing
    assert curve["scratch_gap_bps"].is_monotonic_decreasing
    first = curve.iloc[0]
    assert first["scratch_gap_bps"] > ex.epsilon_mis() > first["hybrid_gap_bps"]


def test_unrestricted_learner_overtakes_the_hybrid_with_enough_data():
    late = ex.learning_curve(n_grid=(1_000,), reps=40, seed=1).iloc[0]
    assert late["scratch_gap_bps"] < late["hybrid_gap_bps"] and late["hybrid_better_share"] < 0.5


def test_zero_trajectories_is_rejected():
    with pytest.raises(ValueError):
        ex.estimated_cost_coefficients(0, np.random.default_rng(0))


def test_learning_curve_is_deterministic(curve):
    pd.testing.assert_frame_equal(curve, ex.learning_curve(n_grid=(1, 5, 50), reps=40, seed=1))
