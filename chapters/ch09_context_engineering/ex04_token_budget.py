"""Chapter 9, Token Allocation as Convex Optimization: Proposition (Water-Filling Solution for Log-Utility Budgets) and Proposition (Dynamic allocation regret bound).

Solves the water-filling allocation b_i* = max(b_i^min, alpha_i/lambda - beta_i) by bisection on
lambda, checks it against scipy, and refuses floors that do not fit. As the Remark says, the
closed form holds only for the log-utility family and is a calibration template, not a law:
here alpha is set from the text's dynamic shares. Projected online gradient ascent then stays
under the D*G/sqrt(T) bound, and the section's budget arithmetic is printed next to the text.
Run: python -m chapters.ch09_context_engineering.ex04_token_budget
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from experiments.execution_spine import DEFAULT_SEED

CATEGORIES = ("system", "task", "tools", "memory", "knowledge")  # as in Definition (Token Allocation Problem)
PRICE_PER_TOKEN = 20.0 / 1e6  # as printed: illustrative $20 per million tokens
TRADING_TABLE = {"system prompt": 4_000, "portfolio state": 1_500, "market features": 6_000, "tool definitions": 5_000,
                 "retrieved intelligence": 8_000, "history": 12_000, "memory": 3_000, "generation reserve": 88_500}
TRADING_SHARES = (3, 1, 5, 4, 6, 9, 2, 69)  # as printed, percent of the 128K window
B_TOTAL = sum(TRADING_TABLE.values()) - TRADING_TABLE["generation reserve"]  # input tokens of the 128K window

# Illustrative, not from the text: alpha is the text's dynamic share for the dominant category
# (knowledge 60%, history 55% as memory, tools 50%) with the rest split evenly; beta_i = 0 so
# shares equal alpha when no floor binds; floors keep the policy prompt whole; a tight window.
ALPHA = {"factual": np.array([0.1, 0.1, 0.1, 0.1, 0.6]),
         "conversational": np.array([0.1125, 0.1125, 0.1125, 0.55, 0.1125]),
         "tool": np.array([0.125, 0.125, 0.5, 0.125, 0.125])}
BETA = np.zeros(5)
FLOORS = np.array([2_000.0, 300.0, 300.0, 300.0, 300.0])
TIGHT_B_TOTAL = 6_000.0


def water_fill(alpha: np.ndarray, beta: np.ndarray, floors: np.ndarray, total: float) -> np.ndarray:
    """b_i* = max(b_i^min, alpha_i/lambda - beta_i) with lambda set so the budget binds; raises if infeasible.

    Needs finite inputs, alpha > 0, beta >= 0, floors >= 0 and sum(floors) <= B_total."""
    finite = np.all(np.isfinite(np.concatenate([alpha, beta, floors, [total]])))
    if not (finite and np.all(alpha > 0) and np.all(beta >= 0) and np.all(floors >= 0) and floors.sum() <= total):
        raise ValueError("invalid or infeasible budget")
    slack = total - floors.sum()
    if slack == 0:
        return floors.astype(float)

    def spent(lam: float) -> float:  # decreasing in lambda
        return float(np.maximum(floors, alpha / lam - beta).sum())

    # At hi every category gets at most its floor plus alpha_i/hi, so at most B_total in all.
    lo, hi = alpha.min() / (total + beta.max()), alpha.sum() / slack
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if spent(mid) > total else (lo, mid)
    return np.maximum(floors, alpha / hi - beta)


def numerical_optimum(alpha: np.ndarray, beta: np.ndarray, floors: np.ndarray, total: float) -> np.ndarray:
    """The same problem solved by scipy SLSQP, as an independent check of the closed form."""
    result = minimize(lambda b: -alpha @ np.log(b + beta), x0=floors + (total - floors.sum()) / len(floors),
                      jac=lambda b: -alpha / (b + beta), method="SLSQP", bounds=[(f, total) for f in floors],
                      constraints=[{"type": "ineq", "fun": lambda b: total - b.sum(), "jac": lambda b: -np.ones_like(b)}],
                      options={"ftol": 1e-14, "maxiter": 500})
    return result.x


def project(y: np.ndarray, floors: np.ndarray, total: float) -> np.ndarray:
    """Euclidean projection onto the feasible set {b >= b_min, sum(b) <= B_total}."""
    clipped = np.maximum(y, floors)
    if clipped.sum() <= total:
        return clipped
    lo, hi = 0.0, float(np.max(y - floors))
    for _ in range(100):
        tau = (lo + hi) / 2.0
        lo, hi = (tau, hi) if np.maximum(y - tau, floors).sum() > total else (lo, tau)
    return np.maximum(y - hi, floors)


def online_regret(horizon: int, seed: int = DEFAULT_SEED, learner: str = "ascent") -> tuple[float, float]:
    """Average regret over a drifting query mix, and D*G/sqrt(T).

    learner is "ascent" (projected online gradient ascent), or, as controls, "frozen" (never
    updates) and "descent" (wrong-sign steps)."""
    rng = np.random.default_rng(seed)
    kinds = list(ALPHA)
    drift = np.linspace(0.0, 1.0, horizon)
    mix = np.stack([0.6 - 0.4 * drift, 0.2 + 0.4 * drift, np.full(horizon, 0.2)], axis=1)
    alphas = np.array([ALPHA[kinds[rng.choice(3, p=p)]] for p in mix])
    diameter = np.sqrt(2.0) * (B_TOTAL - FLOORS.sum())  # two vertices of the shifted simplex
    gradient_bound = float(np.linalg.norm(np.max(list(ALPHA.values()), axis=0) / (FLOORS + BETA)))
    eta = {"ascent": 1.0, "frozen": 0.0, "descent": -1.0}[learner] * diameter / (gradient_bound * np.sqrt(horizon))
    b = project(np.full(5, B_TOTAL / 5), FLOORS, B_TOTAL)
    earned = 0.0
    for alpha in alphas:
        earned += alpha @ np.log(b + BETA)
        b = project(b + eta * alpha / (b + BETA), FLOORS, B_TOTAL)
    best = water_fill(alphas.sum(axis=0), BETA, FLOORS, B_TOTAL)  # best fixed b in hindsight
    regret = float(alphas.sum(axis=0) @ np.log(best + BETA) - earned)
    return regret / horizon, diameter * gradient_bound / np.sqrt(horizon)


def value_of_first_fifth(alpha: np.ndarray) -> float:
    """Design Principle (80/20 rule): utility gain from the first 20% of discretionary tokens."""

    def utility(total: float) -> float:
        return float(alpha @ np.log(water_fill(alpha, BETA, FLOORS, total) + BETA))

    floor_total = FLOORS.sum()
    fifth = floor_total + 0.2 * (B_TOTAL - floor_total)
    return float((utility(fifth) - utility(floor_total)) / (utility(B_TOTAL) - utility(floor_total)))


def worked_numbers() -> list[tuple[str, str, str, bool]]:
    """The section's budget arithmetic: (item, as printed, computed, agrees)."""
    shares = [round(100 * v / sum(TRADING_TABLE.values())) for v in TRADING_TABLE.values()]
    static_used, dynamic_used = 0.58 * 100_000, 0.82 * 52_000
    return [
        ("trading table: total and shares", "128,000; 3/1/5/4/6/9/2/69%",
         f"{sum(TRADING_TABLE.values()):,}; {'/'.join(map(str, shares))}%", tuple(shares) == TRADING_SHARES),
        ("fixed vs dynamic, 1M req/month", "$1.0M / $0.88M (-12%)", f"${50e9 * PRICE_PER_TOKEN / 1e6:.1f}M / "
         f"${44e9 * PRICE_PER_TOKEN / 1e6:.2f}M (-{1 - 44 / 50:.0%})",
         (round(50e9 * PRICE_PER_TOKEN), round(44e9 * PRICE_PER_TOKEN)) == (1_000_000, 880_000)),
        ("static window: per query / 10,000", "$2.00 / $20,000", f"${100_000 * PRICE_PER_TOKEN:.2f} / "
         f"${10_000 * 100_000 * PRICE_PER_TOKEN:,.0f}", round(100_000 * PRICE_PER_TOKEN, 2) == 2.00),
        ("dynamic window: 52K average", "$10,400", f"${10_000 * 52_000 * PRICE_PER_TOKEN:,.0f}",
         round(10_000 * 52_000 * PRICE_PER_TOKEN) == 10_400),
        ("tokens used, static vs dynamic", "same workload", f"{static_used / 1e3:.1f}K vs {dynamic_used / 1e3:.1f}K",
         abs(static_used - dynamic_used) < 1.0),
    ]


def main() -> None:
    """Print allocations, the solver check, regret against the bound, the 80/20 value and the arithmetic."""
    print(f"Water-filling over {', '.join(CATEGORIES)} (log utility, beta = 0)")
    for total in (B_TOTAL, TIGHT_B_TOTAL):
        for kind, alpha in ALPHA.items():
            b = water_fill(alpha, BETA, FLOORS, total)
            gap = np.abs(b - numerical_optimum(alpha, BETA, FLOORS, total)).max()
            print(f"B_total {total:>7,.0f} {kind:<15} " + " ".join(f"{x:>7,.0f}" for x in b)
                  + f"   top share {b.max() / total:.1%}   |b* - scipy| {gap:.2f}")
    print(f"\n{'T':>6} {'avg regret':>11} {'no update':>10} {'wrong sign':>11} {'D*G/sqrt(T)':>12}")
    for horizon in (100, 1_000, 10_000):
        (average, bound), frozen, descent = (online_regret(horizon, learner=k) for k in ("ascent", "frozen", "descent"))
        print(f"{horizon:>6} {average:>11.5f} {frozen[0]:>10.4f} {descent[0]:>11.4f} {bound:>12.3f}")
    print(f"\n80/20 rule under this calibration: the first 20% of discretionary tokens buy "
          f"{value_of_first_fifth(ALPHA['factual']):.0%} of the utility gain (factual query)")
    print(f"\n{'worked arithmetic':<36} {'text':>28} {'computed':>28}  agrees")
    for item, text, computed, agrees in worked_numbers():
        print(f"{item:<36} {text:>28} {computed:>28}  {'yes' if agrees else 'no'}")


if __name__ == "__main__":
    main()
