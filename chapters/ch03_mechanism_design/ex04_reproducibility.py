"""Chapter 3, Reproducibility Cost: Definition ((epsilon, delta)-reproducibility) (def:reproducibility).

Estimates delta at a given epsilon from independent pairs (omega, omega') with an exact
Clopper-Pearson bound. The shield with a pinned seed is (0,0)-reproducible across fresh runs;
with a fresh seed per call its VaR is only (epsilon, delta)-reproducible and its verdict flips
at a limit. A temperature-0 mock LLM diverges when its kernel's reduction order changes, on an
exact logit tie built for the purpose: it shows the guarantee is absent, not that flips are common.
Run: python -m chapters.ch03_mechanism_design.ex04_reproducibility
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Callable, NamedTuple, Optional

import numpy as np
from scipy.stats import norm

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, clopper_pearson

# Illustrative, not from the text: target delta, pairs, omega seed, VaR epsilon, the two orders, margins.
DELTA = 0.05
PAIRS = 200
OMEGA_SEED = 7
VAR_EPSILON = 2_500.0
FAR_FROM_LIMIT = ("AAPL", 100_000.0)
NEAR_LIMIT_SYMBOL = "TSLA"
MARGIN_GRID = (1e-17, 2e-17, 5e-17, 1e-16, 2e-16, 5e-16, 1e-15)

PORTFOLIO = make_base_portfolio()

# Toy decoder: first-step logit = sum_i h_i * W[i, token], an exact tie at 0.6 by construction.
H_CONTEXT = (1.0, 1.0, 1.0)
W_FIRST = {"BUY": (0.1, 0.2, 0.3), "SELL": (0.3, 0.2, 0.1)}
NEXT = {"BUY": "250k", "250k": "AAPL", "SELL": "100k", "100k": "TSLA"}


def left_to_right(terms: list[float]) -> float:
    """Sequential reduction; an explicit loop because Python 3.12's sum() compensates rounding."""
    total = 0.0
    for term in terms:
        total += term
    return total


def right_to_left(terms: list[float]) -> float:
    """The same reduction in the other order, as a different kernel or batch size would run it."""
    return left_to_right(terms[::-1])


KERNELS: dict[str, Callable[[list[float]], float]] = {"left-to-right": left_to_right, "right-to-left": right_to_left}


class MockGreedyLLM:
    """Mock LLM: first-token logits need a reduction, then a fixed bigram continuation."""

    def __init__(self, margin: float = 0.0):
        self.extra = {"BUY": margin, "SELL": 0.0}  # a true BUY-minus-SELL gap, added inside the reduction

    def first_logits(self, kernel: str) -> dict[str, float]:
        """First-step logits for BUY and SELL, reduced by the given kernel."""
        return {tok: KERNELS[kernel]([h * w for h, w in zip(H_CONTEXT, col)] + [self.extra[tok]])
                for tok, col in W_FIRST.items()}

    def decode(self, kernel: str, temperature: float = 0.0, rng: Optional[np.random.Generator] = None) -> str:
        """Greedy at temperature 0, else one softmax draw; the bigram table finishes the order."""
        logits = self.first_logits(kernel)
        if temperature == 0:
            token = max(logits, key=lambda t: logits[t])
        else:
            weights = np.exp(np.array(list(logits.values())) / temperature)
            token = list(logits)[int(rng.choice(len(logits), p=weights / weights.sum()))]
        out = [token]
        while out[-1] in NEXT:
            out.append(NEXT[out[-1]])
        return " ".join(out)


def decide(text: str) -> str:
    """Parse 'SIDE AMOUNTk SYMBOL' and let the shield decide; anything unparseable rejects."""
    try:
        side, amount, symbol = text.split()
        proposal = ProposedAction(symbol=symbol, side=side, notional_value=float(amount.rstrip("k")) * 1e3,
                                  rationale="mock LLM proposal")
        shield = DistributionalRiskShield(core_policy(), n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
        return shield.evaluate(proposal, PORTFOLIO).status
    except Exception as error:
        return f"reject (failed closed on {type(error).__name__})"


def flip_free_margin() -> float:
    """Smallest true logit margin, in either direction, at which both kernels decode the same order."""
    for m in MARGIN_GRID:
        if all(len({MockGreedyLLM(sign * m).decode(k) for k in KERNELS}) == 1 for sign in (1.0, -1.0)):
            return m
    return math.inf


def shield_run(symbol: str, notional: float, seed: int) -> tuple[str, float]:
    """f(x, omega) for the shield, omega being the Monte Carlo seed: a fresh (status, VaR95)."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=DEFAULT_N_SIMS, random_seed=seed)
    d = shield.evaluate(ProposedAction(symbol=symbol, side="BUY", notional_value=notional, rationale="add"), PORTFOLIO)
    return d.status, d.distributional_report.var_95 if d.distributional_report else math.nan


shield_run_cached = lru_cache(maxsize=None)(shield_run)  # only where every omega differs, so nothing is hidden


def exact_limit_notional(symbol: str = NEAR_LIMIT_SYMBOL) -> float:
    """BUY notional x where the exact VaR95 = z * sqrt(w' Sigma w) reaches the limit: a quadratic in x."""
    cov = np.array(PORTFOLIO.covariance_matrix)
    w0 = np.array([PORTFOLIO.current_exposure.get(s, 0.0) for s in PORTFOLIO.symbols])
    t = PORTFOLIO.symbols.index(symbol)
    a, b = cov[t, t], 2.0 * (cov @ w0)[t]
    c = w0 @ cov @ w0 - (core_policy().max_var_95 / norm.ppf(0.95)) ** 2
    return float((-b + math.sqrt(b * b - 4.0 * a * c)) / (2.0 * a))


@lru_cache(maxsize=None)
def pinned_limit_notional(symbol: str = NEAR_LIMIT_SYMBOL, lo: float = 250_000.0, hi: float = 600_000.0) -> float:
    """Bisect the BUY notional where the pinned-seed verdict leaves allow: that seed's own boundary."""
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if shield_run_cached(symbol, mid, DEFAULT_SEED)[0] == "allow" else (lo, mid)
    return hi


class Repro(NamedTuple):
    """One (epsilon, delta) check: k of n pairs farther apart than epsilon."""

    system: str
    epsilon: float
    k: int
    n: int
    upper: float
    certified: bool


def estimate(system: str, f: Callable[[int], Any], distance: Callable[[Any, Any], float],
             epsilon: float, omegas: list[int]) -> Repro:
    """P[||f(x, omega) - f(x, omega')|| > epsilon] <= DELTA, certified when the upper end of the
    exact two-sided 95% Clopper-Pearson interval (a one-sided 97.5% bound) is at most DELTA."""
    k = sum(distance(f(a), f(b)) > epsilon for a, b in zip(omegas[::2], omegas[1::2]))
    upper = clopper_pearson(k, len(omegas) // 2)[1]
    return Repro(system, epsilon, k, len(omegas) // 2, upper, upper <= DELTA)


def numeric(a: float, b: float) -> float:
    """Distance between two numeric outputs."""
    return abs(a - b)


def categorical(a: Any, b: Any) -> float:
    """Zero if two outputs are equal, infinite otherwise, so any epsilon counts a difference."""
    return 0.0 if a == b else math.inf


def reproducibility_table() -> list[Repro]:
    """Each system on its input x, over the same PAIRS independent pairs of omega."""
    omegas = [int(w) for w in np.random.default_rng(OMEGA_SEED).integers(0, 2**31, size=2 * PAIRS)]
    edge, mock = (NEAR_LIMIT_SYMBOL, exact_limit_notional()), MockGreedyLLM()
    return [
        estimate("shield (verdict, VaR95), pinned seed, at limit", lambda w: shield_run(*edge, DEFAULT_SEED),
                 categorical, 0.0, omegas),
        estimate("shield verdict, fresh seed, far", lambda w: shield_run_cached(*FAR_FROM_LIMIT, w)[0],
                 categorical, 0.0, omegas),
        estimate("shield verdict, fresh seed, at limit", lambda w: shield_run_cached(*edge, w)[0],
                 categorical, 0.0, omegas),
        estimate("shield VaR95, fresh seed, far", lambda w: shield_run_cached(*FAR_FROM_LIMIT, w)[1],
                 numeric, 0.0, omegas),
        estimate("shield VaR95, fresh seed, far", lambda w: shield_run_cached(*FAR_FROM_LIMIT, w)[1],
                 numeric, VAR_EPSILON, omegas),
        estimate("mock LLM, T=0, kernel varies, exact tie", lambda w: mock.decode(list(KERNELS)[w % 2]),
                 categorical, 0.0, omegas),
        estimate("mock LLM, T=1, kernel fixed", lambda w: mock.decode("left-to-right", 1.0, np.random.default_rng(w)),
                 categorical, 0.0, omegas),
    ]


def main() -> None:
    """Print the greedy decoder under both kernels, then the (epsilon, delta) table."""
    mock = MockGreedyLLM()
    for kernel in KERNELS:
        logits, text = mock.first_logits(kernel), mock.decode(kernel)
        print(f"mock LLM, T=0, {kernel:13}: BUY {logits['BUY']!r:18} SELL {logits['SELL']!r:18} "
              f"-> {text:15} {decide(text)}")
    print(f"the logits tie exactly by construction; a true margin of {flip_free_margin():.0e} either way "
          "removes the flip")
    print(f"VaR limit binds at BUY {NEAR_LIMIT_SYMBOL} {exact_limit_notional():,.0f} (exact Gaussian quantile); "
          f"the pinned seed's verdict flips at {pinned_limit_notional():,.0f}\n")
    print(f"{'system':47} {'epsilon':>7} {'k/n':>7} {'upper':>6}  (eps, {DELTA})-reproducible")
    for r in reproducibility_table():
        print(f"{r.system:47} {r.epsilon:>7,.0f} {f'{r.k}/{r.n}':>7} {r.upper:>6.3f}  {r.certified}")


if __name__ == "__main__":
    main()
