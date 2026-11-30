"""Tests for ex08: the Wasserstein dual for the shield's tail probability, and reverse stress."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_SEED, build_packet
from chapters.appA_technical_appendices.ex08_robust_reverse_stress import (
    EPSILONS, breaking_radius, breaking_stress_multiplier, distances_to_failure, narrative, portfolio_sigma,
    post_trade_exposure, reverse_stress, robust_tail_probability_dual, robust_tail_probability_primal)

N_TEST = 20_000


@pytest.fixture(scope="module")
def setting():
    book, policy = make_base_portfolio(), core_policy()
    proposal = ProposedAction(**build_packet()[0].raw)
    losses = DistributionalRiskShield(policy, n_simulations=N_TEST, random_seed=DEFAULT_SEED).simulate_losses_for_plot(
        proposal, book)
    covariance = np.array(book.covariance_matrix)
    exposure = post_trade_exposure(proposal, book)
    sigma = portfolio_sigma(exposure, covariance)
    p0, d = distances_to_failure(losses, policy.loss_limit, sigma)
    return book, policy, proposal, losses, covariance, exposure, sigma, p0, d


def test_losses_are_linear_in_the_post_trade_exposure(setting):
    book, policy, proposal, losses, covariance, exposure, sigma, *_ = setting
    assert np.std(losses, ddof=1) == pytest.approx(sigma, rel=0.02)


def test_printed_dual_equals_the_worst_case_law(setting):
    *_, losses, _, _, _, p0, d = setting
    n = losses.size
    for eps in EPSILONS + (0.2, 5.0):
        primal = robust_tail_probability_primal(p0, d, n, eps)
        assert robust_tail_probability_dual(p0, d, n, eps) == pytest.approx(primal, rel=1e-12, abs=1e-15)


def test_dual_is_the_infimum_over_lambda(setting):
    *_, losses, _, _, _, p0, d = setting
    n, eps = losses.size, 0.01
    value = robust_tail_probability_dual(p0, d, n, eps)
    for lam in np.linspace(0.0, 3.0 / d[0] if d[0] > 0 else 1e6, 400):
        phi = lam * eps + p0 + np.maximum(1.0 - lam * d, 0.0).sum() / n
        assert phi >= value - 1e-12


def test_worst_case_grows_from_the_empirical_value_and_breaks_the_budget(setting):
    _, policy, _, losses, _, _, _, p0, d = setting
    n, budget = losses.size, policy.max_probability_loss_exceeds_limit
    values = [robust_tail_probability_primal(p0, d, n, eps) for eps in EPSILONS]
    assert values[0] == p0 and values == sorted(values)
    radius = breaking_radius(p0, d, n, budget)
    assert robust_tail_probability_primal(p0, d, n, radius) == pytest.approx(budget, abs=1e-12)
    assert robust_tail_probability_primal(p0, d, n, radius * 1.01) > budget
    assert 0.01 < radius < 0.03  # a few hundredths of a standard deviation suffice


def test_reverse_stress_optimizer_matches_the_closed_form(setting):
    book, policy, _, _, covariance, exposure, sigma, *_ = setting
    shock, distance = reverse_stress(exposure, covariance, policy.loss_limit)
    slsqp_tol = 1e-5  # SLSQP stops at ftol = 1e-6 on the squared distance
    assert distance == pytest.approx(policy.loss_limit / sigma, rel=slsqp_tol)
    closed_form = -policy.loss_limit * covariance @ exposure / sigma**2
    assert np.allclose(shock, closed_form, rtol=1e-4, atol=1e-7)
    assert -exposure @ shock == pytest.approx(policy.loss_limit, rel=slsqp_tol)
    text = narrative(shock, book.symbols, distance, policy.loss_limit)
    assert text.startswith(f"A {distance:.2f}-standard-deviation day (TSLA ") and "80,000" in text


def test_regime_reverse_stress_flips_the_shield_between_bracketing_multipliers(setting):
    book, policy, proposal, *_ = setting
    multiplier = breaking_stress_multiplier(policy, proposal, book)
    assert 1.5 < multiplier < 2.0

    def status(k):
        return DistributionalRiskShield(policy, n_simulations=50_000, random_seed=DEFAULT_SEED,
                                        stress_multiplier=k).evaluate(proposal, book).status
    assert status(multiplier - 0.01) == "allow" and status(multiplier) != "allow"


def test_regime_reverse_stress_edges(setting):
    book, policy, proposal, *_ = setting
    oversized = ProposedAction(**build_packet()[4].raw)
    assert breaking_stress_multiplier(policy, oversized, book) == 1.0
    loose = policy.model_copy(update={"max_var_95": 1e9, "max_cvar_95": 1e9, "loss_limit": 1e9})
    assert breaking_stress_multiplier(loose, proposal, book, high=4.0) is None


def test_losses_exactly_on_the_limit(setting):
    *_, sigma, _, _ = setting
    limit = 80_000.0
    losses = np.array([90_000.0, limit, limit, 70_000.0, 60_000.0, 50_000.0, 40_000.0, 30_000.0])
    p0, d = distances_to_failure(losses, limit, sigma)
    n = losses.size
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no division by a zero distance
        for eps in (0.01, 0.2, 2.0):
            assert robust_tail_probability_dual(p0, d, n, eps) == pytest.approx(
                robust_tail_probability_primal(p0, d, n, eps), rel=1e-12)
        assert robust_tail_probability_primal(p0, d, n, 0.0) == p0 == 1 / n  # the empirical law itself
        # the strict-breach loss is not upper semicontinuous: at radius 0 the dual counts the losses on the limit
        assert robust_tail_probability_dual(p0, d, n, 0.0) == pytest.approx(3 / n)


def test_invalid_inputs_fail_closed(setting):
    *_, losses, covariance, exposure, sigma, p0, d = setting
    with pytest.raises(ValueError):
        robust_tail_probability_primal(p0, d, losses.size, -0.01)
    with pytest.raises(ValueError):
        robust_tail_probability_dual(p0, d, losses.size, float("nan"))
    with pytest.raises(ValueError):
        distances_to_failure(np.array([1.0, np.inf]), 80_000.0, sigma)
    with pytest.raises(ValueError):
        portfolio_sigma(np.zeros_like(exposure), covariance)
    with pytest.raises(RuntimeError):
        reverse_stress(np.zeros_like(exposure), covariance, 80_000.0)


def test_deterministic(setting):
    *_, losses, _, _, _, p0, d = setting
    assert [robust_tail_probability_dual(p0, d, losses.size, e) for e in EPSILONS] == \
        [robust_tail_probability_dual(p0, d, losses.size, e) for e in EPSILONS]
