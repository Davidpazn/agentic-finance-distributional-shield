"""Appendix A, Tool use as a semi-Markov decision process: Definition (Latency-adjusted value of information) and Proposition (Fallback dominance condition).

A fresh-quote tool reveals the trade's edge after a random latency, while the edge decays and time is
discounted. Notice that the same informative tool (LVoI > 0) is worth calling only below a
break-even failure probability that depends on its fallback: low with a poor fallback. The tool
card's gate is an extension built from the Financial reading's registry fields; it never replaces
the shield.
Run: python -m chapters.appA_technical_appendices.ex07_tool_option_fallback
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field

SEED = 20260131
# illustrative, not from the text: edge per USD 1M notional ~ N(MU_0, S_0^2) in USD k, impact ETA,
# Gamma = [0, A_MAX] in USD M, per-step discount BETA and edge decay RHO, tool cost and timeout
MU_0, S_0 = 1.0, 3.0
ETA, A_MAX = 0.5, 5.0
BETA, RHO = 0.99, 0.90
TOOL_COST = 0.20
MEAN_LATENCY_STEPS = 2.0
TIMEOUT_STEPS = 5
STALE_QUOTE_LOSS = 8.0
MAX_TOOL_FAILURE_PROBABILITY = 0.30
N_DRAWS = 200_000


class ToolCard(BaseModel):
    """Registry entry: schema plus latency, failure modes, fallback policies and authority while pending."""

    model_config = {"extra": "forbid"}

    name: str
    schema_version: str
    mean_latency_steps: float = Field(ge=1.0)
    failure_probability: float = Field(ge=0.0, le=1.0)
    failure_modes: list[str]
    admissible_fallbacks: list[str]
    fallback: Optional[str] = None
    max_authority_while_pending: float = Field(ge=0.0)
    cost: float = Field(ge=0.0)


class ToolDecision(BaseModel):
    """Whether to call the tool, with every value the dominance condition compares."""

    model_config = {"extra": "forbid"}

    call_tool: bool
    reasons: list[str]
    v_no_tool: Optional[float] = None
    v_success: Optional[float] = None
    v_fallback: Optional[float] = None
    lvoi: Optional[float] = None
    break_even_failure_probability: Optional[float] = None


def sup_q(edge: np.ndarray) -> np.ndarray:
    """sup over a in Gamma = [0, A_MAX] of Q(edge, a) = a * edge - ETA a^2 / 2."""
    a_star = np.clip(edge / ETA, 0.0, A_MAX)
    return a_star * edge - 0.5 * ETA * a_star**2


def informed_value(mean_latency: float, n_draws: int = N_DRAWS, seed: int = SEED) -> float:
    """E[beta^tau sup_a Q(X_{t+tau}, a)]: the edge is learned, then decays by rho^tau before acting."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(MU_0, S_0, n_draws)
    tau = rng.geometric(1.0 / mean_latency, n_draws)
    return float(np.mean(BETA**tau * sup_q(RHO**tau * theta)))


def fallback_value(fallback: str) -> float:
    """Value when the call fails: hold, act on the prior after the timeout, or act on a stale quote."""
    values = {
        "hold": 0.0,  # the deterministic default action (OP13)
        "act-on-prior": float(BETA**TIMEOUT_STEPS * sup_q(np.array(RHO**TIMEOUT_STEPS * MU_0))),
        "act-on-stale-quote": -STALE_QUOTE_LOSS,
    }
    return values[fallback]


def decide(card: ToolCard, max_failure_probability: float = MAX_TOOL_FAILURE_PROBABILITY) -> ToolDecision:
    """Call only with a pre-approved fallback, p_f within budget, LVoI > 0 and the dominance condition met."""
    if card.fallback is None or card.fallback not in card.admissible_fallbacks:
        return ToolDecision(call_tool=False, reasons=["no pre-approved admissible fallback"])
    if not card.failure_probability <= max_failure_probability:  # a NaN budget fails closed
        return ToolDecision(call_tool=False, reasons=[
            f"failure probability {card.failure_probability:.0%} above the budget {max_failure_probability:.0%}"])
    try:
        v_no_tool = float(sup_q(np.array(MU_0)))
        v_success = informed_value(card.mean_latency_steps)
        v_fallback = fallback_value(card.fallback)
        break_even = (v_success - card.cost - v_no_tool) / (v_success - v_fallback)  # p_f where dominance binds
        if not all(map(math.isfinite, (v_no_tool, v_success, v_fallback, break_even))):
            raise ValueError("non-finite value")
    except Exception as error:  # fail closed: an option that cannot be valued is not called
        return ToolDecision(call_tool=False, reasons=[f"valuation failed: {type(error).__name__}"])
    lvoi = v_success - v_no_tool - card.cost
    p_f = card.failure_probability
    option_value = (1.0 - p_f) * v_success + p_f * v_fallback - card.cost
    reasons = [] if lvoi > 0 else ["LVoI is not positive"]
    reasons += [] if option_value >= v_no_tool else ["fallback dominance fails"]
    return ToolDecision(call_tool=not reasons, reasons=reasons, v_no_tool=v_no_tool, v_success=v_success,
                        v_fallback=v_fallback, lvoi=lvoi, break_even_failure_probability=break_even)


def pending_authority_gate(card: ToolCard, notional_musd: float) -> str:
    """The card's own gate while a call is pending: "pass" sends the order on to the shield, never past it."""
    return "pass" if notional_musd <= card.max_authority_while_pending else "reject"


def quote_tool(**changes: object) -> ToolCard:
    """The fresh-quote tool's registry card, with optional changes."""
    card = dict(name="fresh-quote", schema_version="quote-v2", mean_latency_steps=MEAN_LATENCY_STEPS,
                failure_probability=0.10, failure_modes=["timeout", "stale quote", "venue unavailable"],
                admissible_fallbacks=["hold", "act-on-prior", "act-on-stale-quote"], fallback="hold",
                max_authority_while_pending=1.0, cost=TOOL_COST)
    return ToolCard(**{**card, **changes})


def main() -> None:
    base = decide(quote_tool())
    print(f"Fresh-quote tool | edge ~ N({MU_0}, {S_0}^2), beta={BETA}, rho={RHO}, mean latency "
          f"{MEAN_LATENCY_STEPS:g} steps, c(o)={TOOL_COST}")
    print(f"  V no tool {base.v_no_tool:.3f} | E[beta^tau sup Q] {base.v_success:.3f} | LVoI {base.lvoi:.3f}")
    grid = (0.02, 0.10, 0.25)
    print(f"\n{'fallback':<20}{'V fallback':>11}{'break-even p_f':>16}" + "".join(f"{f'p_f={p:.2f}':>10}" for p in grid))
    for fallback in ("hold", "act-on-prior", "act-on-stale-quote"):
        decisions = [decide(quote_tool(fallback=fallback, failure_probability=p)) for p in grid]
        print(f"{fallback:<20}{decisions[0].v_fallback:>11.3f}{decisions[0].break_even_failure_probability:>16.3f}"
              + "".join(f"{'call' if d.call_tool else 'skip':>10}" for d in decisions))
    print("\nRegistry gate:")
    for label, card in (("no fallback on file", quote_tool(fallback=None)),
                        ("p_f 0.40", quote_tool(failure_probability=0.40))):
        print(f"  {label:<20} -> {decide(card).reasons[0]}")
    print(f"  USD 3M order while the call is pending (max {quote_tool().max_authority_while_pending:g}M) -> "
          f"{pending_authority_gate(quote_tool(), 3.0)}")


if __name__ == "__main__":
    main()
