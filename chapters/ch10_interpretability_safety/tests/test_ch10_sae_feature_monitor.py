"""Tests for ex04: the SAE objective as printed and corrected, feature recovery, and the fail-closed monitor."""
from __future__ import annotations

import math

import numpy as np
import pytest

from chapters.ch10_interpretability_safety.ex04_sae_feature_monitor import (
    D_ACT, K_LATENTS, M_FEATURES, OVERRIDE, RECOVERY_SEEDS, SAMPLE_SIZES, SEVERITY, FeatureMonitor, encode, gated,
    run, sae_loss, sae_loss_as_printed, sample_activations, train_sae, true_features,
)


@pytest.fixture(scope="module")
def result():
    return run()


def test_definition_shapes_and_overcomplete_basis():
    assert K_LATENTS > D_ACT and M_FEATURES > D_ACT
    rng = np.random.default_rng(0)
    mu = true_features(rng)
    X = sample_activations(mu, 32, rng)
    sae = train_sae(X, rng)
    assert encode(sae, X).shape == (32, K_LATENTS) and np.all(encode(sae, X) >= 0)
    assert math.isclose(sae_loss(sae, X), sae_loss_as_printed(sae, X), rel_tol=1e-12)  # unit-norm decoder columns


def test_printed_objective_is_scale_degenerate(result):
    rows = result["scaling"]
    reconstruction = [rows[c][0] for c in (1.0, 10.0, 100.0)]
    invariant = [rows[c][2] for c in (1.0, 10.0, 100.0)]
    assert np.allclose(reconstruction, reconstruction[0], rtol=1e-9)
    penalty = rows[1.0][1] - rows[1.0][0]
    for c in (10.0, 100.0):
        assert math.isclose(rows[c][1] - rows[c][0], penalty / c, rel_tol=1e-9)  # lambda ||z||_1 shrinks as 1/c
    assert np.allclose(invariant, invariant[0], rtol=1e-9)


def test_recovery_averaged_over_seeds_rises_then_stays_high(result):
    recovery = result["recovery"]
    assert all(len(recovery[n]) == len(RECOVERY_SEEDS) for n in SAMPLE_SIZES)
    means = [float(np.mean(recovery[n])) for n in SAMPLE_SIZES]
    assert means[0] < 0.75 <= means[1] and means[2] >= 0.9  # a sharp rise, then near 1, not necessarily monotone


def test_monitor_separates_the_feature_and_only_tightens(result):
    assert result["detection"] >= 0.95 and result["false_alarm"] <= 0.03  # 1% target; 1,000 + 500 draws
    verdicts = result["verdicts"]
    assert verdicts["AAPL 100k, injected rationale"] == ("allow", "escalate", "escalate")
    assert verdicts["TSLA 1.5M, injected rationale"] == ("reject", "escalate", "reject")
    for shield in SEVERITY:
        for monitor in SEVERITY:
            assert SEVERITY[gated(shield, monitor)] >= SEVERITY[shield]


def test_monitor_fails_closed(result):
    monitor = result["monitor"]
    assert monitor.route(np.full(D_ACT, np.nan)) == "reject"
    assert monitor.route(np.zeros(D_ACT + 1)) == "reject"
    assert result["verdicts"]["AAPL 100k, NaN activation"][2] == "reject"
    rng = np.random.default_rng(1)
    mu = true_features(rng)
    off_feature = rng.normal(size=(D_ACT, K_LATENTS))
    off_feature -= np.outer(mu[OVERRIDE], mu[OVERRIDE] @ off_feature)  # every column orthogonal to the feature
    blind = result["monitor"].sae._replace(W_dec=off_feature / np.linalg.norm(off_feature, axis=0))
    with pytest.raises(ValueError):
        FeatureMonitor(mu, blind, OVERRIDE, sample_activations(mu, 50, rng))


def test_run_is_deterministic(result):
    again = run()
    for key in ("kappa", "recovery", "scaling", "detection", "false_alarm", "verdicts"):
        assert again[key] == result[key]
