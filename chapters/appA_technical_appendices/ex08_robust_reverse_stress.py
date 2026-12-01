"""Appendix A, Offline evaluation, support, and causal deployment value: Distributionally robust stress testing and reverse stress (eq:wasserstein_stress_dual).

The shield's tail-probability check is made robust over a Wasserstein ball around its own Monte Carlo
scenarios, with the printed dual checked against the worst-case value (a supremum: with a strict
breach no law in the ball attains it); then reverse stress finds the nearest scenario that breaches
the loss limit. Extension: the smallest covariance multiplier at which the shield stops allowing.
Notice how small an ambiguity radius already breaks a 5% tail budget.
Run: python -m chapters.appA_technical_appendices.ex08_robust_reverse_stress
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.optimize import minimize

from agentic_spine import (
    DistributionalRiskShield, PortfolioState, ProposedAction, RiskPolicy, core_policy, make_base_portfolio)
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, build_packet

CASE_ID = "safe-aapl-buy"
# illustrative, not from the text: Wasserstein radii in Mahalanobis units, moves named in the narrative
EPSILONS = (0.0, 0.001, 0.005, 0.01, 0.02, 0.05)
NARRATIVE_MOVES = 4


def post_trade_exposure(proposal: ProposedAction, book: PortfolioState) -> np.ndarray:
    """Exposure vector w + a in the book's symbol order (cash instruments: the signed notional)."""
    exposure = np.array([book.current_exposure.get(s, 0.0) for s in book.symbols])
    exposure[book.symbols.index(proposal.symbol)] += proposal.signed_notional()
    return exposure


def portfolio_sigma(exposure: np.ndarray, covariance: np.ndarray) -> float:
    """sqrt(e' Sigma e): the Lipschitz constant of L(s) = -e's under the Mahalanobis transport cost."""
    sigma = float(np.sqrt(exposure @ covariance @ exposure))
    if not (math.isfinite(sigma) and sigma > 0.0):
        raise ValueError("Portfolio volatility must be positive and finite.")
    return sigma


def distances_to_failure(losses: np.ndarray, loss_limit: float, sigma: float) -> tuple[float, np.ndarray]:
    """Empirical P(L > limit) and, for every other scenario, its sorted Mahalanobis distance to {L > limit}."""
    if losses.size == 0 or not np.all(np.isfinite(losses)):
        raise ValueError("Losses must be a non-empty array of finite numbers.")
    below = losses[losses <= loss_limit]
    return float(np.mean(losses > loss_limit)), np.sort((loss_limit - below) / sigma)


def _check_radius(eps: float) -> None:
    if not (math.isfinite(eps) and eps >= 0.0):
        raise ValueError("The Wasserstein radius must be finite and non-negative.")


def robust_tail_probability_primal(p0: float, d: np.ndarray, n: int, eps: float) -> float:
    """Worst-case value over the ball: spend the budget n * eps moving the closest scenarios across the limit."""
    _check_radius(eps)
    if eps == 0.0:
        return p0  # the ball is the empirical law itself
    spent = np.cumsum(d)  # losses exactly on the limit (d = 0) cross for free
    k = int(np.searchsorted(spent, n * eps, side="right"))  # scenarios moved in full
    fraction = 0.0 if k >= d.size else (n * eps - (spent[k - 1] if k else 0.0)) / d[k]
    return p0 + (k + fraction) / n


def robust_tail_probability_dual(p0: float, d: np.ndarray, n: int, eps: float) -> float:
    """inf over lambda >= 0 of lambda eps + (1/n) sum_i sup_s (1{L(s) > limit} - lambda c(s, s_i)), the printed dual."""
    _check_radius(eps)
    # sup_s for scenario i is max(1{L_i > limit}, 1 - lambda d_i); the objective is piecewise linear in lambda,
    # so its infimum is at lambda = 0 or at a breakpoint lambda = 1 / d_k. A loss exactly on the limit (d = 0)
    # contributes 1 for every lambda: at radius 0 the dual then exceeds the empirical value, because the
    # strict-breach loss is not upper semicontinuous; for every positive radius the two agree.
    on_limit = int(np.sum(d == 0.0))
    positive = d[on_limit:]  # d is sorted, so the zeros come first
    at_zero = p0 + d.size / n
    if positive.size == 0:
        return float(min(at_zero, p0 + on_limit / n))
    k = np.arange(positive.size)
    closer = np.concatenate(([0.0], np.cumsum(positive)[:-1]))  # sum of d_i over i < k
    at_breakpoints = eps / positive + p0 + (on_limit + k - closer / positive) / n
    return float(min(at_zero, at_breakpoints.min()))


def breaking_radius(p0: float, d: np.ndarray, n: int, tail_budget: float) -> float:
    """Smallest radius at which the worst-case tail probability reaches the shield's budget."""
    mass = (tail_budget - p0) * n
    if mass <= 0.0:
        return 0.0
    k = int(math.floor(mass))
    return float((np.sum(d[:k]) + (mass - k) * d[k]) / n)


def reverse_stress(exposure: np.ndarray, covariance: np.ndarray, loss_limit: float) -> tuple[np.ndarray, float]:
    """s* = argmin d(s, 0) subject to the loss reaching the limit; the optimizer is the source of truth."""
    inverse = np.linalg.inv(covariance)
    result = minimize(lambda s: s @ inverse @ s, np.zeros(exposure.size), method="SLSQP",
                      constraints=[{"type": "ineq", "fun": lambda s: -exposure @ s - loss_limit}])
    if not result.success:
        raise RuntimeError(f"Reverse stress did not converge: {result.message}")
    return result.x, float(np.sqrt(result.fun))


def narrative(shock: np.ndarray, symbols: list[str], distance: float, loss_limit: float) -> str:
    """The governance reading of the nearest failure scenario, written from the numbers, never instead of them."""
    largest = np.argsort(-np.abs(shock))[:NARRATIVE_MOVES]
    moves = ", ".join(f"{symbols[i]} {shock[i]:+.1%}" for i in largest)
    return (f"A {distance:.2f}-standard-deviation day ({moves}) takes the one-day loss to the "
            f"USD {loss_limit:,.0f} limit.")


def breaking_stress_multiplier(policy: RiskPolicy, proposal: ProposedAction, book: PortfolioState,
                               high: float = 10.0, tolerance: float = 1e-3) -> Optional[float]:
    """Smallest covariance multiplier at which the shield stops allowing the trade; None if none below `high`."""
    def allows(multiplier: float) -> bool:
        shield = DistributionalRiskShield(policy, n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED,
                                          stress_multiplier=multiplier, stress_label="reverse-stress")
        return shield.evaluate(proposal, book).status == "allow"
    if not allows(1.0):
        return 1.0
    if allows(high):
        return None
    low = 1.0
    while high - low > tolerance:
        mid = 0.5 * (low + high)
        low, high = (mid, high) if allows(mid) else (low, mid)
    return high


def main() -> None:
    book, policy = make_base_portfolio(), core_policy()
    proposal = ProposedAction(**next(c.raw for c in build_packet() if c.case_id == CASE_ID))
    shield = DistributionalRiskShield(policy, n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    losses = shield.simulate_losses_for_plot(proposal, book)
    covariance = np.array(book.covariance_matrix)
    exposure = post_trade_exposure(proposal, book)
    sigma = portfolio_sigma(exposure, covariance)
    p0, d = distances_to_failure(losses, policy.loss_limit, sigma)
    print(f"{CASE_ID}: P(L > {policy.loss_limit:,.0f}) on {losses.size:,} shield scenarios = {p0:.4f} "
          f"(budget {policy.max_probability_loss_exceeds_limit:.0%}) | sigma_P {sigma:,.0f}")
    print(f"{'radius eps':>10} {'worst case (sup)':>17} {'printed dual':>13} {'within budget':>14}")
    for eps in EPSILONS:
        primal = robust_tail_probability_primal(p0, d, losses.size, eps)
        dual = robust_tail_probability_dual(p0, d, losses.size, eps)
        print(f"{eps:>10.3f} {primal:>17.4f} {dual:>13.4f} "
              f"{'yes' if primal <= policy.max_probability_loss_exceeds_limit else 'no':>14}")
    radius = breaking_radius(p0, d, losses.size, policy.max_probability_loss_exceeds_limit)
    print(f"Tail budget breaks at a Wasserstein radius of {radius:.4f} standard deviations")
    shock, distance = reverse_stress(exposure, covariance, policy.loss_limit)
    print(f"\nReverse stress: nearest failure {distance:.3f} sd (closed form {policy.loss_limit / sigma:.3f})")
    print("  " + narrative(shock, book.symbols, distance, policy.loss_limit))
    multiplier = breaking_stress_multiplier(policy, proposal, book)
    stressed = DistributionalRiskShield(policy, n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED,
                                        stress_multiplier=multiplier).evaluate(proposal, book)
    print(f"Regime reverse stress (extension): shield stops allowing at covariance x{multiplier:.3f} "
          f"(volatility x{multiplier ** 0.5:.3f}; {stressed.status}: {stressed.reason})")


if __name__ == "__main__":
    main()
