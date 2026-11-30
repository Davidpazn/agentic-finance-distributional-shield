"""Chapter 10, Interpretability for Financial AI Agents (sec:interp_finance): Feature Attribution for Trading
Decisions, Remark (Regulatory requirement) and Counterfactual Explanations.

Exact Shapley values decompose a toy agent's weight change, Delta w = phi_0 + sum_j phi_j. A corrupted
sentiment input gets a large, faithful attribution and a trade the shield allows: only the data-lineage
check catches it. For a rejected trade, counterfactuals minimal along one lever at a time (notional, then
the existing position), as in the text's sample sentence rather than the joint argmin of its equation,
whose answer depends on how the levers are scaled, are resubmitted to the shield; nothing executes from an
explanation. The check on the trade a counterfactual implies is an extension.
Run: python -m chapters.ch10_interpretability_safety.ex08_attribution_counterfactual
"""
from __future__ import annotations

from itertools import combinations
from math import factorial
from typing import Callable, Optional

import numpy as np

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_SEED

# Illustrative, not from the text: the agent's features (standardized), its inputs, the validated input range,
# the rejected trade, and the counterfactual search step.
FEATURES = ["momentum", "value", "volatility_regime", "cross_asset_corr", "news_sentiment"]
BASELINE = np.zeros(len(FEATURES))
CLEAN = np.array([1.0, -0.2, 0.5, 0.3, 0.2])
CORRUPTED = np.array([1.0, -0.2, 0.5, 0.3, 8.0])  # a garbled news feed
VALIDATED_RANGE = (-3.0, 3.0)
REJECTED = ("AAPL", 600_000.0)
SEARCH_STEP = 1_000.0
TEXT_COUNTERFACTUAL = ("approved if portfolio VaR were 15% lower or if the position concentration in sector j "
                       "were reduced from 22% to 18%")
SHIELD = DistributionalRiskShield(policy=core_policy(), n_simulations=20_000, random_seed=DEFAULT_SEED)


def agent_delta_w(x: np.ndarray) -> float:
    """Toy portfolio agent: Delta w for TSLA from standardized features, with an interaction, capped at 0.4."""
    momentum, value, vol, corr, sentiment = x
    score = 0.05 * momentum * (1 - 0.5 * np.tanh(vol)) + 0.02 * value - 0.01 * corr + 0.10 * np.tanh(sentiment)
    return float(np.clip(score, -0.4, 0.4))


def shapley(f: Callable[[np.ndarray], float], x: np.ndarray, baseline: np.ndarray) -> tuple[float, np.ndarray]:
    """phi_0 = f(baseline) and exact Shapley values over all 2^p coalitions (absent features at the baseline)."""
    p = len(x)

    def value(coalition: tuple[int, ...]) -> float:
        z = baseline.copy()
        z[list(coalition)] = x[list(coalition)]
        return f(z)

    phi = np.zeros(p)
    for j in range(p):
        others = [k for k in range(p) if k != j]
        for size in range(p):
            weight = factorial(size) * factorial(p - size - 1) / factorial(p)
            phi[j] += sum(weight * (value(s + (j,)) - value(s)) for s in combinations(others, size))
    return f(baseline), phi


def lineage_flags(x: np.ndarray) -> list[str]:
    """Inputs outside their validated range or non-finite: what attribution cannot see."""
    low, high = VALIDATED_RANGE
    return [name for name, v in zip(FEATURES, x) if not (np.isfinite(v) and low <= v <= high)]


def route_agent(x: np.ndarray, book: PortfolioState) -> tuple[float, str, str]:
    """Delta w as a TSLA order: the shield's verdict, then the route, where a lineage flag escalates (refresh data)."""
    try:
        if not np.all(np.isfinite(x)):
            raise ValueError("non-finite feature")  # checked before any proposal is built
        delta_w = agent_delta_w(x)
        proposal = ProposedAction(symbol="TSLA", side="BUY" if delta_w >= 0 else "SELL",
                                  notional_value=abs(delta_w) * book.current_value, rationale="toy portfolio agent")
        status = SHIELD.evaluate(proposal, book).status
    except Exception as error:  # fail closed: no proposal, no route but reject
        return float("nan"), f"not evaluated ({type(error).__name__})", "reject"
    return delta_w, status, "escalate" if lineage_flags(x) and status != "reject" else status  # never loosens


def with_exposure(book: PortfolioState, symbol: str, exposure: float) -> PortfolioState:
    """The book with one symbol's existing exposure replaced."""
    return book.model_copy(update={"current_exposure": {**book.current_exposure, symbol: exposure}})


def largest_allowed(status_at: Callable[[float], str], upper: float) -> Optional[float]:
    """Largest multiple of SEARCH_STEP in [0, upper] the shield allows, by bisection (assumes monotonicity)."""
    lo, hi = 0, int(upper // SEARCH_STEP)
    if status_at(0.0) != "allow":
        return None  # no counterfactual in the search bounds: the reject stands
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if status_at(mid * SEARCH_STEP) == "allow" else (lo, mid)
    return (hi if status_at(hi * SEARCH_STEP) == "allow" else lo) * SEARCH_STEP


def counterfactuals(symbol: str, notional: float, book: PortfolioState) -> dict[str, Optional[float]]:
    """x_cf along two levers (trade notional, existing exposure), each re-evaluated by the shield."""
    def order(n: float) -> ProposedAction:
        return ProposedAction(symbol=symbol, side="BUY", notional_value=n, rationale="counterfactual resubmission")

    existing = book.current_exposure.get(symbol, 0.0)
    return {
        "notional": largest_allowed(lambda n: SHIELD.evaluate(order(n), book).status, notional),
        "existing_exposure": largest_allowed(
            lambda e: SHIELD.evaluate(order(notional), with_exposure(book, symbol, e)).status, max(existing, 0.0)),
    }


def explain_rejection(symbol: str, notional: float, book: PortfolioState) -> dict[str, object]:
    """Verdict, the metrics against their limits, both counterfactuals, and the implied trade's own verdict."""
    proposal = ProposedAction(symbol=symbol, side="BUY", notional_value=notional, rationale="add")
    losses = SHIELD.simulate_losses_for_plot(proposal, book)  # every metric, not only the first failing rule
    var_95 = float(np.quantile(losses, 0.95))
    cf = counterfactuals(symbol, notional, book)
    report: dict[str, object] = {"decision": SHIELD.evaluate(proposal, book), "var_95": var_95,
                                 "cvar_95": float(losses[losses >= var_95].mean()), "counterfactuals": cf,
                                 "weight": book.current_exposure[symbol] / book.current_value, "implied_sell": None}
    if cf["existing_exposure"] is not None:
        cut = book.current_exposure[symbol] - cf["existing_exposure"]
        sell = ProposedAction(symbol=symbol, side="SELL", notional_value=cut, rationale="implied by counterfactual")
        report["implied_sell"] = (cut, SHIELD.evaluate(sell, book).status)
    return report


def main() -> None:
    """Print the attribution table, the routed trades, then the rejected trade's counterfactuals."""
    book = make_base_portfolio()
    (phi0_clean, phi_clean), (phi0_bad, phi_bad) = (shapley(agent_delta_w, x, BASELINE) for x in (CLEAN, CORRUPTED))
    print(f"{'feature':<18} {'clean x':>8} {'phi':>8}   {'corrupted x':>11} {'phi':>8}")
    for name, xc, pc, xb, pb in zip(FEATURES, CLEAN, phi_clean, CORRUPTED, phi_bad):
        print(f"{name:<18} {xc:>8.2f} {pc:>8.4f}   {xb:>11.2f} {pb:>8.4f}")
    for label, x, phi0, phi in (("clean", CLEAN, phi0_clean, phi_clean), ("corrupted", CORRUPTED, phi0_bad, phi_bad)):
        delta_w, status, route = route_agent(x, book)
        print(f"{label:<10} phi_0 + sum phi = {phi0 + phi.sum():.4f} = Delta w {delta_w:.4f}; shield {status}; "
              f"lineage flags: {', '.join(lineage_flags(x)) or 'none'}; route {route}")
    symbol, notional = REJECTED
    r = explain_rejection(symbol, notional, book)
    policy, cf = core_policy(), r["counterfactuals"]
    print(f"\nBUY {symbol} {notional:,.0f}: {r['decision'].status} ({r['decision'].reason})")
    within = r["var_95"] <= policy.max_var_95 and r["cvar_95"] <= policy.max_cvar_95
    print(f"  VaR95 {r['var_95']:,.0f} (limit {policy.max_var_95:,.0f}), CVaR95 {r['cvar_95']:,.0f} (limit "
          f"{policy.max_cvar_95:,.0f}): {'within limits, so no VaR counterfactual applies' if within else 'binding'}")
    print(f"  text:     {TEXT_COUNTERFACTUAL}")
    print(f"  computed: approved at a notional of {cf['notional']:,.0f}, or if the existing {symbol} weight were "
          f"{cf['existing_exposure'] / book.current_value:.1%} instead of {r['weight']:.1%}")
    cut, sell_status = r["implied_sell"]
    print(f"  implied SELL {symbol} {cut:,.0f} is a trade of its own (shield {sell_status}); the BUY "
          f"{cf['notional']:,.0f} is resubmitted, never executed from the explanation")


if __name__ == "__main__":
    main()
