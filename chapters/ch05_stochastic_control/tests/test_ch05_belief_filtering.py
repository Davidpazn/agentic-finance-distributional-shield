"""Tests for ex04: Belief State and Filtering in Chapter 5."""
from __future__ import annotations

import numpy as np
import pytest

from chapters.ch05_stochastic_control import ex04_belief_filtering as ex


@pytest.mark.parametrize("t", [1, 7, 30])
def test_recursive_kalman_belief_equals_batch_posterior(t: int) -> None:
    o = ex.simulate()[1]
    means, covs, _ = ex.kalman_filter(o)
    mean, cov = ex.batch_posterior(o, t)
    np.testing.assert_allclose(means[t], mean, atol=1e-10)
    np.testing.assert_allclose(covs[t], cov, atol=1e-10)


def test_particle_filter_matches_kalman_on_gaussian_and_wins_on_heavy_tails() -> None:
    gaussian, heavy = ex.filter_accuracy()
    assert gaussian["pf_vs_kf"] < 0.02  # Monte-Carlo error of 2,000 particles
    assert gaussian["pf_rmse"] == pytest.approx(gaussian["kf_rmse"], rel=0.05)
    assert heavy["pf_rmse"] < 0.7 * heavy["kf_rmse"]


def test_gate_detects_the_unannounced_break() -> None:
    status = ex.gate_timeline()
    before, after = status[ex.NIS_WINDOW - 1:ex.BREAK_AT - 1], status[ex.BREAK_AT - 1:]
    assert before.count("escalate") <= 0.02 * len(before)
    assert after.count("escalate") >= 0.8 * len(after)
    assert set(status[:ex.NIS_WINDOW - 1]) == {"reject"}


def test_belief_health_fails_closed() -> None:
    window = np.ones(ex.NIS_WINDOW)
    assert ex.belief_health(window).status == "allow"
    assert ex.belief_health(10 * window).status == "escalate"
    assert ex.belief_health(0.1 * window).status == "escalate"  # two-sided: an over-cautious model is also flagged
    with_nan = window.copy()
    with_nan[3] = np.nan
    nan_verdict = ex.belief_health(with_nan)
    assert nan_verdict.status == "reject" and "ValueError" in nan_verdict.reason
    assert ex.belief_health(window[:5]).status == "reject"
    assert ex.belief_health("not innovations").status == "reject"  # type: ignore[arg-type]


def test_deterministic() -> None:
    assert ex.filter_accuracy() == ex.filter_accuracy()
    assert ex.gate_timeline() == ex.gate_timeline()
