"""Tests for ex10: Proposition (Adaptive conformal calibration is statistical, not juridical), the
commitment rule over A(H_t) and the conformal set, and the Final note (Deployment rule)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from chapters.ch02_foundations import ex10_adaptive_conformal as ex10


@pytest.fixture(scope="module")
def runs():
    return ex10.run(adaptive=False), ex10.run(adaptive=True)


def test_adaptive_update_as_printed():
    assert ex10.next_alpha(0.10, missed=True) == pytest.approx(0.10 + ex10.ETA_STEP * (ex10.ALPHA - 1.0))
    assert ex10.next_alpha(0.10, missed=False) == pytest.approx(0.10 + ex10.ETA_STEP * ex10.ALPHA)
    assert ex10.next_alpha(0.0, missed=True) == 0.0 and ex10.next_alpha(1.0, missed=False) == 1.0  # Pi_[0,1]


def test_conformal_set_uses_the_finite_sample_quantile():
    rng = np.random.default_rng(3)
    for _ in range(200):
        scores, probs, alpha = rng.random(int(rng.integers(5, 60))), rng.dirichlet(np.ones(3)), rng.uniform(0.01, 0.5)
        k = math.ceil((len(scores) + 1) * (1 - alpha))
        q = math.inf if k > len(scores) else sorted(scores)[k - 1]  # the k-th smallest score
        assert (ex10.conformal_set(probs, scores, alpha) == ((1 - probs) <= q)).all()


@pytest.mark.parametrize("rolling", [False, True])
def test_long_run_coverage_meets_the_online_bound(rolling: bool):
    adaptive = ex10.run(adaptive=True, rolling=rolling)
    assert ((adaptive.alpha_t > 0) & (adaptive.alpha_t < 1)).all()  # the projection never acts here
    bound = (max(ex10.ALPHA, 1 - ex10.ALPHA) + ex10.ETA_STEP) / (ex10.ETA_STEP * len(adaptive))
    assert abs((1 - adaptive.covered.mean()) - ex10.ALPHA) <= bound


def test_the_update_and_the_window_act_separately_and_coverage_is_not_conditional():
    table = ex10.coverage_table({label: ex10.run(*flags) for label, flags in ex10.LAYERS.items()}).set_index("layer")
    assert table.loc["static split conformal", "stressed"] < 0.75  # a calm-only calibration breaks under shift
    assert abs(table.loc["printed update, calm window", "marginal"] - (1 - ex10.ALPHA)) < 0.01  # the update alone
    assert table.loc["rolling window, fixed alpha", "marginal"] > 0.95  # the window alone over-covers
    full = table.loc["printed update, rolling window"]
    assert full["stress onset"] < 1 - ex10.ALPHA - 0.03  # a market-state dip after each switch into stress
    assert full["large, new"] < 1 - ex10.ALPHA - 0.1  # conditioning on client type and size


def test_the_conformal_layer_only_tightens_the_shield(runs):
    _, adaptive = runs
    assert not (adaptive.executed & ~adaptive.shield_allows).any()
    assert not (adaptive.executed & ~adaptive.reading_in_set).any()
    counts = ex10.commitment_counts(adaptive)
    assert counts["in set, refused by the shield"] > 0  # the set never makes an action admissible
    assert counts["wrong size, shield and set"] < counts["wrong size, shield alone"]
    assert counts["right size, held back by the set"] > 0  # tightening has a cost


def test_a_missing_or_broken_calibration_layer_fails_closed(monkeypatch):
    assert not ex10.conformal_set(np.array([0.5, 0.3, 0.2]), np.array([]), 0.1).any()

    def _broken(*_args: object) -> None:
        raise ValueError("calibration store unavailable")

    monkeypatch.setattr(ex10, "conformal_set", _broken)
    frame = ex10.run(adaptive=True)
    assert not frame.executed.any() and frame.set_size.eq(0).all()
    assert frame.error.eq("calibration: ValueError").all()


def test_a_shield_check_that_raises_denies(monkeypatch):
    def _down(*_args: object) -> None:
        raise RuntimeError("risk service unavailable")

    monkeypatch.setattr(ex10, "shield_allows", _down)
    frame = ex10.run(adaptive=True)
    assert not frame.shield_allows.any() and not frame.executed.any()
    assert frame.error.eq("shield: RuntimeError").all()


def test_deterministic(runs):
    assert ex10.run(adaptive=True).equals(runs[1])


def test_the_printed_projection_breaks_the_long_run_bound_at_a_large_step(monkeypatch):
    # Erratum evidence: the cited long-run bound is for the unprojected recursion.
    printed, step = ex10.next_alpha, 0.5
    bound = (max(ex10.ALPHA, 1 - ex10.ALPHA) + step) / (step * (ex10.N_TICKETS - ex10.WINDOW))
    monkeypatch.setattr(ex10, "next_alpha", lambda a, missed: printed(a, missed, step=step))
    projected = 1 - ex10.run(adaptive=True).covered.mean()
    monkeypatch.setattr(ex10, "next_alpha", lambda a, missed: a + step * (ex10.ALPHA - float(missed)))
    unprojected = 1 - ex10.run(adaptive=True).covered.mean()
    assert projected - ex10.ALPHA > 0.02 and abs(unprojected - ex10.ALPHA) <= bound
