"""Appendix A, Human-agent committees and convex aggregation: Proposition (Convex committee existence) and Protocol Rule (Projection into an encoded feasible set).

Gamma(H_t) for one NVDA trade is built from the shield's deterministic reject gates (an extension:
the spine has no projection API; its liquidity gate escalates and is not encoded); raw proposals are
projected onto it (the protocol rule from Axioms for agentic financial rationality) and four
specialists are aggregated by the convex committee objective. Notice that the shield still rejects
actions inside Gamma: the projection certifies only what Gamma encodes. When the book already
breaches a limit, Gamma can exclude 0, so projection forces a trade and "hold" is not admissible.
Run: python -m chapters.appA_technical_appendices.ex09_feasible_set_committee
"""
from __future__ import annotations

from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from agentic_spine import (
    DistributionalRiskShield, PortfolioState, ProposedAction, RiskPolicy, core_policy, make_base_portfolio)
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

SYMBOL = "NVDA"
DEFAULT_ACTION = "hold"  # the deterministic default action (OP13; the fallback-safety axiom)
# illustrative, not from the text: risk-penalty weight lambda on post-trade P&L variance, cost weight eta
LAMBDA_RISK = 100.0
ETA_COST = 0.1


class SpecialistProposal(BaseModel):
    """One specialist's signed notional a_k with its weight omega_k (the notebook's opinion field names)."""

    model_config = {"extra": "forbid"}

    role: Literal["research", "technical", "risk", "compliance"]
    agent_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    proposed_signed_notional: float
    reason: str


# illustrative, not from the text
COMMITTEE = [
    SpecialistProposal(role="research", agent_name="research-01", confidence=0.9,
                       proposed_signed_notional=1_500_000.0, reason="Earnings momentum."),
    SpecialistProposal(role="technical", agent_name="technical-02", confidence=0.6,
                       proposed_signed_notional=800_000.0, reason="Breakout above resistance."),
    SpecialistProposal(role="risk", agent_name="risk-03", confidence=0.8,
                       proposed_signed_notional=200_000.0, reason="Tail budget is nearly used."),
    SpecialistProposal(role="compliance", agent_name="compliance-04", confidence=0.5,
                       proposed_signed_notional=-300_000.0, reason="Trim single-name concentration."),
]


def feasible_interval(symbol: str, book: PortfolioState, policy: RiskPolicy) -> tuple[float, float]:
    """Gamma(H_t): signed notionals that pass the shield's deterministic reject gates; convex, so an interval."""
    if symbol in {s.strip().upper() for s in policy.restricted_list} or symbol not in book.symbols:
        raise ValueError(f"Gamma is empty: {symbol} is restricted or outside the risk universe.")
    value, e_i = book.current_value, book.current_exposure.get(symbol, 0.0)
    others = [abs(x) for s, x in book.current_exposure.items() if s != symbol]
    if max(others, default=0.0) > policy.max_symbol_weight * value:
        raise ValueError("Gamma is empty: another position already breaches the concentration cap.")
    room = min(policy.max_symbol_weight * value, policy.max_gross_exposure_multiple * value - sum(others))
    low, high = max(-policy.desk_risk_limit, -room - e_i), min(policy.desk_risk_limit, room - e_i)
    if policy.long_only:
        low = max(low, -e_i)  # the traded name may not go short
    if low > high:
        raise ValueError("Gamma is empty: the limits leave no admissible trade.")
    return low, high


def project(a_raw: float, gamma: tuple[float, float]) -> float:
    """Euclidean projection onto a closed interval: the protocol rule's A_safe = Pi_Gamma(A_raw)."""
    return float(min(max(a_raw, gamma[0]), gamma[1]))


def committee_action(proposals: list[SpecialistProposal], gamma: tuple[float, float], book: PortfolioState,
                     symbol: str = SYMBOL, lam: float = LAMBDA_RISK, eta: float = ETA_COST) -> float:
    """argmin over Gamma of sum_k omega_k (a - a_k)^2 + lam rho(a) + eta C(a).

    rho(a) is the post-trade one-day P&L variance and C(a) = a^2 a quadratic execution-cost proxy.
    """
    covariance = np.array(book.covariance_matrix)
    exposure = np.array([book.current_exposure.get(s, 0.0) for s in book.symbols])
    i = book.symbols.index(symbol)
    omega = np.array([p.confidence for p in proposals])
    a_k = np.array([p.proposed_signed_notional for p in proposals])
    curvature = omega.sum() + lam * covariance[i, i] + eta  # half the second derivative
    if not curvature > 0.0:
        raise ValueError("The committee objective is not strictly convex, so its action is not unique.")
    unconstrained = (omega @ a_k - lam * (covariance @ exposure)[i]) / curvature
    return project(unconstrained, gamma)  # a strictly convex objective on an interval: clip the free minimiser


def committee_objective(a: float, proposals: list[SpecialistProposal], book: PortfolioState,
                        symbol: str = SYMBOL, lam: float = LAMBDA_RISK, eta: float = ETA_COST) -> float:
    """The objective of eq:committee_aggregator, for checking the closed form."""
    covariance = np.array(book.covariance_matrix)
    post = np.array([book.current_exposure.get(s, 0.0) for s in book.symbols])
    post[book.symbols.index(symbol)] += a
    spread = sum(p.confidence * (a - p.proposed_signed_notional) ** 2 for p in proposals)
    return float(spread + lam * post @ covariance @ post + eta * a**2)


def shield_route(a: float, shield: DistributionalRiskShield, book: PortfolioState,
                 symbol: str = SYMBOL) -> tuple[str, str, Optional[str]]:
    """Every non-zero action goes through the shield; a reject falls back to the default action."""
    if a == 0.0:
        return "no trade", "no order for the shield to evaluate", None
    proposal = ProposedAction(symbol=symbol, side="BUY" if a > 0 else "SELL", notional_value=abs(a),
                              rationale="Committee or projected action.")
    decision = shield.evaluate(proposal, book)
    return decision.status, decision.reason, DEFAULT_ACTION if decision.status == "reject" else None


def main() -> None:
    book, policy = make_base_portfolio(), core_policy()
    shield = DistributionalRiskShield(policy, n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    gamma = feasible_interval(SYMBOL, book, policy)
    print(f"Gamma(H_t) for {SYMBOL}: [{gamma[0]:,.0f}, {gamma[1]:,.0f}] (long-only, concentration, gross, desk limit)")
    print(f"{'proposer':<16}{'omega':>6}{'a raw':>12}{'Pi_Gamma(a)':>13}  shield")
    for p in COMMITTEE:
        a_safe = project(p.proposed_signed_notional, gamma)
        status, reason, _ = shield_route(a_safe, shield, book)
        print(f"{p.agent_name:<16}{p.confidence:>6.1f}{p.proposed_signed_notional:>12,.0f}{a_safe:>13,.0f}  "
              f"{status}: {reason}")
    a_com = committee_action(COMMITTEE, gamma, book)
    status, reason, fallback = shield_route(a_com, shield, book)
    print(f"{'committee':<16}{'':>6}{'':>12}{a_com:>13,.0f}  {status}: {reason}")
    taken = fallback or f"{SYMBOL} {a_com:+,.0f}"
    print(f"Route {status}; action taken: {taken} | lambda={LAMBDA_RISK:g}, eta={ETA_COST:g}")


if __name__ == "__main__":
    main()
