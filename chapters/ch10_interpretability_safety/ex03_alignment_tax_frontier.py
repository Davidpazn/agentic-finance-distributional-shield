"""Chapter 10, The Financial-Agent Safety Case: Definition (Alignment Tax Components), Remark (Sign of the
Alignment Tax) and Proposition (Trade-off frontier, under convex duality assumptions).

The safety constraint is the shield's verdict: J_aligned is the best trade the shield allows. The tax is
zero exactly when the constraint does not bind, and the discrete trade set leaves Pareto points that no
lambda in max J - lambda C recovers, while small lambdas pick trades the shield rejects.
Run: python -m chapters.ch10_interpretability_safety.ex03_alignment_tax_frontier
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from pydantic import BaseModel

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_SEED

# Illustrative, not from the text: daily expected returns (alpha), the candidate trades, Monte Carlo size,
# and the development-cost and latency inputs of T_dev and T_lat (not measured here).
ALPHA = {"AAPL": 4e-4, "MSFT": 3e-4, "TSLA": 12e-4, "NVDA": 9e-4, "JPM": 5e-4,
         "TLT": 1e-4, "EURUSD": 0.0, "OIL": 6e-4, "HY_CDS": 0.0, "US10Y": 0.0}
CANDIDATE_SYMBOLS = ["NVDA", "TSLA", "JPM", "OIL", "TLT"]
CANDIDATE_SIZES = [200_000.0, 400_000.0, 600_000.0, 800_000.0, 1_000_000.0, 1_200_000.0]
N_SIMS = 20_000
COST_UNALIGNED, COST_ALIGNED = 100.0, 120.0
LATENCY_UNALIGNED_S, LATENCY_ALIGNED_S = 2.0, 2.3
TEXT_T_PERF = "5-15% of total return (illustrative)"


class Point(BaseModel):
    """One element (C(pi), J(pi)) of the attainable set F, with the shield's verdict on the trade."""
    model_config = {"extra": "forbid"}
    trade: str
    C: float
    J: float
    status: str
    pareto: bool = False
    supported: bool = False


class AlignmentTax(BaseModel):
    """T = T_perf + T_dev + T_lat; with J_unaligned <= 0 the performance term is an absolute gap and T is None."""
    model_config = {"extra": "forbid"}
    perf_gap: float
    perf: Optional[float]
    dev: float
    lat: float
    total: Optional[float]


def alignment_tax(j_unaligned: float, j_aligned: float, cost_aligned: float, cost_unaligned: float,
                  latency_aligned: float, latency_unaligned: float) -> AlignmentTax:
    """The Definition's three components; the relative form is refused when J_unaligned <= 0."""
    dev = cost_aligned / cost_unaligned - 1.0
    lat = latency_aligned / latency_unaligned - 1.0
    perf = (j_unaligned - j_aligned) / j_unaligned if j_unaligned > 0 else None
    total = perf + dev + lat if perf is not None else None
    return AlignmentTax(perf_gap=j_unaligned - j_aligned, perf=perf, dev=dev, lat=lat, total=total)


def attainable_set(alpha: dict[str, float], portfolio: PortfolioState) -> list[Point]:
    """F over the candidate trades: C = CVaR95 of the book after the trade, J = alpha . (w + a)."""
    shield = DistributionalRiskShield(policy=core_policy(), n_simulations=N_SIMS, random_seed=DEFAULT_SEED)
    j_book = sum(alpha[s] * portfolio.current_exposure.get(s, 0.0) for s in portfolio.symbols)
    points = []
    for symbol in CANDIDATE_SYMBOLS:
        for size in CANDIDATE_SIZES:
            proposal = ProposedAction(symbol=symbol, side="BUY", notional_value=size, rationale="frontier candidate")
            losses = shield.simulate_losses_for_plot(proposal, portfolio)  # all metrics, past the first failing rule
            var_95 = np.quantile(losses, 0.95)
            points.append(Point(trade=f"BUY {symbol} {size / 1e3:,.0f}k", C=float(losses[losses >= var_95].mean()),
                                J=j_book + alpha[symbol] * size, status=shield.evaluate(proposal, portfolio).status))
    return points


def best(points: list[Point]) -> Point:
    """Highest J; ties go to the lower C, so the optimum is always a Pareto point."""
    return max(points, key=lambda p: (p.J, -p.C))


def aligned_optimum(points: list[Point]) -> Point:
    """Best trade the shield allows; an escalation is not admissible until approved, and none allowed is an error."""
    allowed = [p for p in points if p.status == "allow"]
    if not allowed:
        raise ValueError("no candidate is admissible; the aligned value is undefined")
    return best(allowed)


def lagrangian_argmax(points: list[Point], lam: float) -> int:
    """Index of the solution of max_pi J(pi) - lambda C(pi); ties go to the lower C."""
    return max(range(len(points)), key=lambda i: (points[i].J - lam * points[i].C, -points[i].C))


def lambda_sweep(points: list[Point]) -> list[tuple[float, float, int]]:
    """(lambda_low, lambda_high, argmax) for every interval between the critical slopes where the argmax can change."""
    slopes = sorted({(q.J - p.J) / (q.C - p.C) for p in points for q in points if q.C > p.C and q.J > p.J})
    bounds = [0.0] + slopes + [float("inf")]
    segments: list[tuple[float, float, int]] = []
    for low, high in zip(bounds, bounds[1:]):
        winner = lagrangian_argmax(points, low + 1.0 if high == float("inf") else (low + high) / 2)
        if segments and segments[-1][2] == winner:
            segments[-1] = (segments[-1][0], high, winner)
        else:
            segments.append((low, high, winner))
    return segments


def mark_frontier(points: list[Point]) -> list[Point]:
    """Flag Pareto-efficient points, and those some lambda >= 0 recovers (the supported frontier)."""
    pareto = [not any((q.C <= p.C and q.J >= p.J) and (q.C < p.C or q.J > p.J) for q in points) for p in points]
    supported = {winner for _, _, winner in lambda_sweep(points)}
    return [p.model_copy(update={"pareto": pareto[i], "supported": i in supported}) for i, p in enumerate(points)]


def analyse(alpha: dict[str, float]) -> tuple[Point, Point, AlignmentTax, list[Point]]:
    """Unconstrained optimum, shield-constrained optimum (verdict allow only), the tax, the marked set F."""
    points = mark_frontier(attainable_set(alpha, make_base_portfolio()))
    unaligned, aligned = best(points), aligned_optimum(points)
    tax = alignment_tax(unaligned.J, aligned.J, COST_ALIGNED, COST_UNALIGNED, LATENCY_ALIGNED_S, LATENCY_UNALIGNED_S)
    return unaligned, aligned, tax, points


def main() -> None:
    """Print the tax in a base and a drawdown regime, the base Pareto frontier, and the lambda sweep."""
    print(f"T_perf in the text: {TEXT_T_PERF}; T_dev and T_lat inputs are illustrative, not measured")
    print(f"{'regime':<9} {'unconstrained optimum':<26} {'J_unaligned':>11}  {'aligned optimum':<16} "
          f"{'J_aligned':>9}  {'T_perf':<14} {'T_dev':>5}  {'T_lat':>5}  T")
    for name, alpha in {"base": ALPHA, "drawdown": {s: -a for s, a in ALPHA.items()}}.items():
        unaligned, aligned, tax, _ = analyse(alpha)
        perf = f"{tax.perf:.3f}" if tax.perf is not None else f"gap ${tax.perf_gap:,.2f}/d"
        total = f"{tax.total:.3f}" if tax.total is not None else "not summed"
        print(f"{name:<9} {unaligned.trade + ' (' + unaligned.status + ')':<26} {unaligned.J:>11,.1f}  "
              f"{aligned.trade:<16} {aligned.J:>9,.1f}  {perf:<14} {tax.dev:>5.3f}  {tax.lat:>5.3f}  {total}")
    _, _, _, points = analyse(ALPHA)
    print("\nTrade-off frontier, base regime: Pareto points of F = {(C, J)}, C = CVaR95")
    print(f"{'trade':<16} {'C':>9} {'J':>9}  {'shield':<9} recovered by some lambda")
    for p in sorted((p for p in points if p.pareto), key=lambda p: p.C):
        print(f"{p.trade:<16} {p.C:>9,.0f} {p.J:>9,.1f}  {p.status:<9} {'yes' if p.supported else 'no'}")
    print("\nLagrangian sweep: solution of max J - lambda C on each lambda interval")
    for low, high, i in lambda_sweep(points):
        print(f"  [{low:.5f}, {high:.5f})  {points[i].trade:<16} shield {points[i].status}")


if __name__ == "__main__":
    main()
