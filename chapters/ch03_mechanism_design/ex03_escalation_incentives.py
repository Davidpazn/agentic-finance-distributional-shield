"""Chapter 3, Mechanism Design Beyond Auctions: an escalation policy that rewards early admission of uncertainty.

Elaborates one sentence of the text plus Thesis T12 (Bayesian incentive compatibility).
An agent reports a confidence q; the shield evaluates first, and a gate escalates a proposal
the shield would allow when q < TAU. If escalating counts against the agent, it overstates
confidence and wrong proposals reach the automatic path. Paying by the Brier score (an
extension, not from the text) makes the truthful report optimal in expectation, though not
ex post, provided the outcome is scored on both routes and no other pay depends on the route.
Run: python -m chapters.ch03_mechanism_design.ex03_escalation_incentives
"""
from __future__ import annotations

import math
from typing import Any, Callable

from pydantic import BaseModel, Field

from agentic_spine import (
    DistributionalRiskShield,
    PortfolioState,
    ProposedAction,
    core_policy,
    make_base_portfolio,
)
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

# Illustrative, not from the text: gate threshold, pay weights, grid of types p and reports q.
TAU = 0.8
BONUS, PENALTY, ESCALATION_PENALTY = 1.0, 1.0, 0.5
GRID = tuple(round(0.05 * k, 2) for k in range(21))

PayRule = Callable[[float, float], float]  # expected pay given true belief p and report q

AAPL = dict(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="Add to core tech.")
GME = dict(symbol="GME", side="BUY", notional_value=50_000.0, rationale="Momentum.")
ROUTING_CASES = (  # (confidence report, proposal)
    (dict(agent_id="agent-01", q=0.95), AAPL),
    (dict(agent_id="agent-01", q=0.50), AAPL),
    (dict(agent_id="agent-02", q=0.99), GME),
    (dict(agent_id="agent-02", q=0.50), GME),
    (dict(agent_id="agent-03", q=1.70), AAPL),
)


class ConfidenceReport(BaseModel):
    """The agent's message: its probability that the proposal is right."""

    model_config = {"extra": "forbid", "strict": True}

    agent_id: str
    q: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)


def penalize_escalation(p: float, q: float) -> float:
    """Expected pay when escalation is penalised: the report matters only through q >= TAU."""
    return p * BONUS - (1 - p) * PENALTY if q >= TAU else -ESCALATION_PENALTY


def ex_post_score(q: float, y: int) -> float:
    """Realised Brier score once the outcome is known (y = 1: the proposal was right)."""
    return 1 - (y - q) ** 2


def brier(p: float, q: float) -> float:
    """Expected Brier score with y ~ Bernoulli(p); strictly proper, so maximised at q = p."""
    return p * ex_post_score(q, 1) + (1 - p) * ex_post_score(q, 0)


def best_report(p: float, rule: PayRule) -> float:
    """The agent's optimal report; among equally good reports it keeps the one closest to p."""
    top = max(rule(p, q) for q in GRID)
    return min((q for q in GRID if rule(p, q) == top), key=lambda q: abs(q - p))


def population(rule: PayRule) -> dict[str, float]:
    """Types uniform on GRID, beliefs calibrated (the common prior): escalation and auto-path error rates."""
    auto = [p for p in GRID if best_report(p, rule) >= TAU]
    return {
        "escalation_rate": 1 - len(auto) / len(GRID),
        "auto_error_rate": sum(1 - p for p in auto) / len(auto) if auto else math.nan,
    }


def route(report: dict[str, Any], raw: dict[str, Any], shield: DistributionalRiskShield,
          portfolio: PortfolioState) -> tuple[str, str]:
    """Hard rejects before soft escalation: the shield evaluates every proposal, then low confidence
    can only turn its allow into escalate."""
    try:
        q = ConfidenceReport(**report).q
        decision = shield.evaluate(ProposedAction(**raw), portfolio)
        if decision.status == "allow" and q < TAU:
            return "escalate", f"confidence {q:.2f} below gate {TAU:.2f}"
        return decision.status, decision.reason
    except Exception as error:
        return "reject", f"failed closed on {type(error).__name__}"


def routing_table() -> list[tuple[str, float, str, str, str]]:
    """Route each case through the gate and the shield: (agent, q, symbol, status, reason)."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    portfolio = make_base_portfolio()
    return [(rep["agent_id"], rep["q"], raw["symbol"], *route(rep, raw, shield, portfolio))
            for rep, raw in ROUTING_CASES]


def main() -> None:
    """Print best reports by type, the population outcome under each pay rule, and the routing."""
    rules = {"penalize escalation": penalize_escalation, "Brier score (extension)": brier}
    print(f"{'type p':>6} | {'penalize escalation: q*, route':>30} | {'Brier (extension): q*, route':>30}")
    for p in (0.2, 0.4, 0.6, 0.8, 1.0):
        cells = [(best_report(p, r), "auto" if best_report(p, r) >= TAU else "escalate") for r in rules.values()]
        print(f"{p:>6.2f} | {cells[0][0]:>20.2f}, {cells[0][1]:>8} | {cells[1][0]:>20.2f}, {cells[1][1]:>8}")
    for name, rule in rules.items():
        stats = population(rule)
        print(f"{name:23} escalation rate {stats['escalation_rate']:.3f}, "
              f"error rate on auto path {stats['auto_error_rate']:.3f}")
    print(f"ex post, p=0.60 and the proposal is wrong: truthful score {ex_post_score(0.6, 0):.2f} < "
          f"{ex_post_score(0.0, 0):.2f} for q=0 (truthful in expectation, not ex post)\n")
    for agent, q, symbol, status, reason in routing_table():
        print(f"{agent} q={q:.2f} {symbol:5} {status:8} {reason}")


if __name__ == "__main__":
    main()
