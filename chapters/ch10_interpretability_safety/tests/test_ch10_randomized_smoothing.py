"""Tests for ex05: the Corollary's worked radii, the certificate's guarantee, and the fail-closed gate."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from chapters.ch10_interpretability_safety.ex05_randomized_smoothing import (
    ACTIONS, ALPHA, CUTS, N_ESTIMATE, SIGMA, SIGNAL_WEIGHTS, STATES, TEXT_EXAMPLES, certified_radius, decide,
    radius_uniform_remainder, run,
)


@pytest.fixture(scope="module")
def results():
    return run()


def test_corollary_worked_radii_match_the_text():
    for sigma, p_a, p_b, text in TEXT_EXAMPLES:
        assert round(certified_radius(sigma, p_a, p_b), 3) == text
    assert math.isclose(certified_radius(0.1, 0.9, 0.1), 0.1 * norm.ppf(0.9))  # p_B = 1 - p_A: Cohen et al.'s form


def test_uniform_remainder_overclaims_when_one_runner_up_holds_the_mass():
    valid = certified_radius(0.1, 0.90, 0.10)  # all of the remaining 0.10 on one runner-up
    assert round(valid, 4) == 0.1282 and radius_uniform_remainder(0.1, 0.90, 10) > valid


def test_bounds_use_the_bonferroni_corrected_level(results):
    cert, _ = results["strong momentum"]  # k = n for c_A and k = 0 for every competitor
    one_sided = ALPHA / len(ACTIONS)
    assert math.isclose(cert.p_a_lower, one_sided ** (1 / N_ESTIMATE), rel_tol=1e-9)
    assert math.isclose(cert.p_b_upper, 1 - one_sided ** (1 / N_ESTIMATE), rel_tol=1e-6)
    assert round(cert.p_a_lower, 6) == 0.999149 and round(cert.radius, 4) == 0.3138


def smoothed_action(x: np.ndarray) -> int:
    """Exact g(x) for the threshold policy: the signal under noise is N(w.x, sigma^2 ||w||^2)."""
    edges = np.concatenate([[-np.inf], CUTS, [np.inf]])
    scale = SIGMA * np.linalg.norm(SIGNAL_WEIGHTS)
    return int(np.argmax(np.diff(norm.cdf((edges - x @ SIGNAL_WEIGHTS) / scale))))


def test_certified_action_is_constant_inside_the_radius(results):
    cert, _ = results["mild momentum"]
    x = STATES["mild momentum"]
    assert ACTIONS[smoothed_action(x)] == cert.action
    direction = SIGNAL_WEIGHTS / np.linalg.norm(SIGNAL_WEIGHTS)  # the worst-case L2 direction for this policy
    for sign in (1.0, -1.0):
        assert ACTIONS[smoothed_action(x + sign * 0.99 * cert.radius * direction)] == cert.action


def test_gate_routes(results):
    assert results["strong momentum"][0].action == "BUY 1.2M" and results["strong momentum"][1] == "reject"
    assert results["mild momentum"][1] == "allow"
    boundary, status = results["on a decision boundary"]
    assert boundary.abstain and boundary.radius == 0.0 and status == "escalate"
    assert results["mild, spoofed inventory"][1] == "reject"


def test_malformed_states_fail_closed(results):
    assert results["missing volatility (NaN)"] == (None, "reject")
    rng = np.random.default_rng(0)
    assert decide(np.zeros(3), rng) == (None, "reject")
    assert decide(np.array([1.0, np.inf, 0.0, 0.0]), rng) == (None, "reject")


def test_run_is_deterministic(results):
    assert run() == results
