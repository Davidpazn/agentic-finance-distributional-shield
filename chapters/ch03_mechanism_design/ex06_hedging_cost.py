"""Chapter 3, Hedging Cost: Proposition (Marginal hedging cost of an output-variance unit) (prop:hedging_cost).

C_hedge(d) = c (z_{1-alpha} sigma V - d)_+, with sigma^2 = sigma0^2 (1 + lambda T_ctx) as the context
grows. A Monte Carlo check shows the hedge caps the drawdown at d with probability 1 - alpha when
the sizing mock LLM's output is Gaussian; a heavy-tailed output (extension) under-hedges at
alpha = 0.01, not at 0.05, and its sample standard deviation is unstable from seed to seed.
Doubling sigma doubles the bill when d = 0 and more than doubles it when d > 0. The text's
order-of-magnitude case for 50 versus 5 turns comes with the budget d: the ratio reaches 10 once d
covers 85% of the 5-turn exposure; with d = 0 it stays below sqrt(10).
Run: python -m chapters.ch03_mechanism_design.ex06_hedging_cost
"""
from __future__ import annotations

import math
from typing import Literal, NamedTuple

import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import norm

# Illustrative, not from the text: notional, output std, prompt sensitivity, tail level, hedge price,
# drawdown budget, mean signal, Monte Carlo size and seed.
V = 1_000_000.0
SIGMA0 = 0.05
LAMBDA = 0.2
ALPHA = 0.01
C = 0.002
D_BUDGET = 100_000.0
MU = 0.5
N_DRAWS = 200_000
SEED = 3

T_SHORT, T_LONG = 5, 50  # the text's five-turn and fifty-turn prompts
ZERO_BUDGET_RATIO_BOUND = math.sqrt(T_LONG / T_SHORT)  # sup over lambda of sqrt((1 + 50 lam) / (1 + 5 lam))


class HedgeInputs(BaseModel):
    """The proposition's inputs; d is in the units of V * Y_hat, as the proof compares it with z sigma V."""

    model_config = {"extra": "forbid"}

    sigma: float = Field(ge=0.0, allow_inf_nan=False)
    v: float = Field(gt=0.0, allow_inf_nan=False)
    d: float = Field(ge=0.0, allow_inf_nan=False)
    alpha: float = Field(gt=0.0, lt=0.5)
    c: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)


def z(alpha: float = ALPHA) -> float:
    """z_{1-alpha} = Phi^{-1}(1 - alpha)."""
    return float(norm.ppf(1.0 - alpha))


def sigma(t_ctx: float, sigma0: float = SIGMA0, lam: float = LAMBDA) -> float:
    """sigma^2 = sigma0^2 (1 + lambda T_ctx): output variance grows with context length."""
    return sigma0 * math.sqrt(1.0 + lam * t_ctx)


def hedge_notional(sig: float, d: float = 0.0, v: float = V, alpha: float = ALPHA) -> float:
    """H(d) = (z_{1-alpha} sigma V - d)_+; invalid inputs raise rather than price a hedge."""
    p = HedgeInputs(sigma=sig, v=v, d=d, alpha=alpha)
    return max(z(p.alpha) * p.sigma * p.v - p.d, 0.0)


def hedging_cost(sig: float, d: float = 0.0, c: float = C, v: float = V, alpha: float = ALPHA) -> float:
    """Equation (hedging_cost): C_hedge(d) = c (z_{1-alpha} sigma V - d)_+ per period."""
    return HedgeInputs(sigma=sig, v=v, d=d, alpha=alpha, c=c).c * hedge_notional(sig, d, v, alpha)


def cost_ratio(d: float, lam: float = LAMBDA) -> float:
    """C_hedge(d, 50 turns) / C_hedge(d, 5 turns); infinite once the budget covers the 5-turn tail."""
    short = hedging_cost(sigma(T_SHORT, lam=lam), d)
    return hedging_cost(sigma(T_LONG, lam=lam), d) / short if short > 0 else math.inf


def doubling_factor(sig: float, d: float) -> float:
    """C_hedge(2 sigma, d) / C_hedge(sigma, d): exactly 2 when d = 0, larger while z sigma V > d > 0;
    infinite once the budget covers z sigma V, where the bill at sigma is zero."""
    base = hedging_cost(sig, d)
    return hedging_cost(2.0 * sig, d) / base if base > 0 else math.inf


def order_of_magnitude_budget(lam: float = LAMBDA, factor: float = 10.0) -> float:
    """Smallest d with cost_ratio(d) >= factor: (factor * a_5 - a_50) / (factor - 1), a_T = z sigma(T) V."""
    a_short, a_long = (z() * sigma(t, lam=lam) * V for t in (T_SHORT, T_LONG))
    return (factor * a_short - a_long) / (factor - 1.0)


class MockSizingLLM:
    """Mock LLM sizing signal: Y_hat = MU + sigma(T_ctx) * noise, noise normal or unit-variance Student t."""

    def __init__(self, tail: Literal["normal", "student_t"] = "normal", df: int = 3):
        self.tail, self.df = tail, df

    def sample(self, t_ctx: float, n: int, rng: np.random.Generator) -> np.ndarray:
        """n repeated draws of Y_hat at a fixed state and context length."""
        if self.tail == "normal":
            noise = rng.standard_normal(n)
        else:
            noise = rng.standard_t(self.df, n) * math.sqrt((self.df - 2) / self.df)
        return MU + sigma(t_ctx) * noise


class HedgeCheck(NamedTuple):
    """Monte Carlo check of the hedge sized from an estimated sigma."""

    tail: str
    sigma_hat: float
    cost: float
    exceedance: float  # P[V (Y_hat - mean) - H(d) > d], to compare with alpha


def monte_carlo_check(tail: Literal["normal", "student_t"], t_ctx: float = T_SHORT, d: float = D_BUDGET,
                      n: int = N_DRAWS, seed: int = SEED, alpha: float = ALPHA) -> HedgeCheck:
    """Estimate sigma from repeated draws at a fixed state, hedge, and count drawdowns beyond d."""
    y = MockSizingLLM(tail).sample(t_ctx, n, np.random.default_rng(seed))
    sig_hat = float(y.std(ddof=1))
    drawdown = V * (y - y.mean())
    exceed = float(np.mean(drawdown - hedge_notional(sig_hat, d, alpha=alpha) > d))
    return HedgeCheck(tail, sig_hat, hedging_cost(sig_hat, d, alpha=alpha), exceed)


def main() -> None:
    """Print the cost by context length, the Monte Carlo check and the 50-versus-5-turn ratio."""
    print(f"V={V:,.0f}  sigma0={SIGMA0}  lambda={LAMBDA}  alpha={ALPHA}  c={C}  d={D_BUDGET:,.0f}\n")
    print(f"{'T_ctx':>5} {'sigma':>7} {'z sigma V':>10} {'C_hedge(0)':>10} {'C_hedge(d)':>10}")
    for t in (0, T_SHORT, T_LONG):
        s = sigma(t)
        print(f"{t:>5} {s:>7.4f} {z() * s * V:>10,.0f} {hedging_cost(s):>10,.1f} {hedging_cost(s, D_BUDGET):>10,.1f}")
    print(f"\nMonte Carlo, T_ctx={T_SHORT}, {N_DRAWS:,} draws: P[drawdown after hedge > d], target {ALPHA}")
    for tail in ("normal", "student_t"):
        r = monte_carlo_check(tail)
        print(f"  mock LLM, {r.tail:9}  sigma_hat {r.sigma_hat:.4f}  C_hedge {r.cost:,.1f}  exceedance {r.exceedance:.4f}")
    d_star = order_of_magnitude_budget()
    s5 = sigma(T_SHORT)
    print(f"doubling sigma at T_ctx={T_SHORT}: cost x{doubling_factor(s5, 0.0):.2f} with d=0, "
          f"x{doubling_factor(s5, D_BUDGET):.2f} with d={D_BUDGET:,.0f}, x{doubling_factor(s5, 200_000.0):.2f} "
          f"with d=200,000 (the budget covers z sigma V = {z() * s5 * V:,.0f}, so the bill at sigma is zero)")
    print(f"\n{'d':>10} {'d / z sigma(5) V':>16} {'C(50) / C(5)':>12}")
    for d in (0.0, D_BUDGET, d_star, 150_000.0):
        print(f"{d:>10,.0f} {d / (z() * sigma(T_SHORT) * V):>16.3f} {cost_ratio(d):>12.2f}")
    print(f"text: with the budget d, a 50-turn prompt 'can be an order of magnitude more expensive to hedge'; "
          f"computed: the ratio reaches 10 once d >= {d_star:,.0f}; with d=0 it is {cost_ratio(0.0):.2f} "
          f"at lambda={LAMBDA} and below sqrt(10)={ZERO_BUDGET_RATIO_BOUND:.2f} for every lambda")


if __name__ == "__main__":
    main()
