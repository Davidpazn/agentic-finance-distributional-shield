"""Appendix A, Self-Contained Empirical Spine for the Distributional-Shield Companion: a minimal negotiator over the shield.

The spine has no rewrite API and stops at the first failing rule, so this module searches over
``evaluate()`` for the largest admissible size and reads the tail metrics from
``simulate_losses_for_plot``. Notice that a rewrite may only shrink the same order.
Run: python -m chapters.appA_technical_appendices.negotiation
"""
from __future__ import annotations

from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction
from chapters.appA_technical_appendices.nvda_scenario import ORDER_NOTIONAL, nvda_buy, nvda_scenario

# illustrative, not from the text: the notebook's ExecutionNegotiator terms for a staged order
STAGING_TERMS: dict[str, Any] = {"execution_style": "staged_vwap", "child_order_count": 5, "max_participation_rate": 0.10}
SEARCH_TOLERANCE = 1.0  # USD


class NegotiationOffer(BaseModel):
    """Minimal local counteroffer with the notebook's field names (the spine has no negotiator contract)."""

    model_config = {"extra": "forbid"}

    agent_name: str
    vote: Literal["counter"]
    proposed_notional_value: float = Field(gt=0.0)
    reason: str
    binding_terms: dict[str, Any]


def resized(proposal: ProposedAction, notional: float) -> ProposedAction:
    """The same proposal at another notional, re-validated by the contract."""
    return ProposedAction(**{**proposal.model_dump(), "notional_value": notional})


def post_action_metrics(shield: DistributionalRiskShield, proposal: ProposedAction,
                        book: PortfolioState) -> dict[str, float]:
    """VaR95, CVaR95 and tail probability exactly as the shield computes them, even when a gate stops it first."""
    losses = shield.simulate_losses_for_plot(proposal, book)
    var_95 = float(np.quantile(losses, 0.95))
    return {"VaR95": var_95, "CVaR95": float(losses[losses >= var_95].mean()),
            "tail_prob": float(np.mean(losses > shield.policy.loss_limit))}


def largest_admissible_notional(shield: DistributionalRiskShield, proposal: ProposedAction,
                                book: PortfolioState) -> Optional[float]:
    """Bisection over evaluate(); assumes the verdict is monotone in size, as for a buy adding to a long."""
    low, high = 0.0, proposal.notional_value
    while high - low > SEARCH_TOLERANCE:
        mid = 0.5 * (low + high)
        allowed = shield.evaluate(resized(proposal, mid), book).status == "allow"
        low, high = (mid, high) if allowed else (low, mid)
    return low if low > 0.0 else None


def validate_rewrite(original: ProposedAction, rewritten: ProposedAction) -> None:
    """Negotiation may shrink or stage an order, never enlarge or redirect it."""
    fields = ("symbol", "side", "action_type", "asset_class")
    if any(getattr(original, f) != getattr(rewritten, f) for f in fields) or \
            rewritten.notional_value > original.notional_value:
        raise ValueError("A rewrite may only reduce the notional of the same order.")


def staged_counteroffer(shield: DistributionalRiskShield, proposal: ProposedAction,
                        book: PortfolioState) -> Optional[NegotiationOffer]:
    """The largest admissible size, staged with a participation cap; None when no size is admissible."""
    size = largest_admissible_notional(shield, proposal, book)
    if size is None:
        return None
    validate_rewrite(proposal, resized(proposal, size))
    return NegotiationOffer(agent_name="negotiator-01", vote="counter", proposed_notional_value=size,
                            reason="Largest size the shield allows, staged with a participation cap.",
                            binding_terms=dict(STAGING_TERMS))


def main() -> None:
    book, policy = nvda_scenario()
    shield = DistributionalRiskShield(policy, n_simulations=20_000, random_seed=20260131)
    offer = staged_counteroffer(shield, nvda_buy(ORDER_NOTIONAL), book)
    print(f"USD {ORDER_NOTIONAL / 1e6:.0f}M NVDA buy -> counteroffer "
          f"{'none' if offer is None else f'USD {offer.proposed_notional_value / 1e6:.2f}M {offer.binding_terms}'}")


if __name__ == "__main__":
    main()
