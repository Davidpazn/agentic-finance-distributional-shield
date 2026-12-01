"""Chapter 1, Multi-agent committees and bounded negotiation: no vote bypasses Pi_t.

A unanimous committee forwards the USD 75M NVDA buy and the shield still rejects it. A
negotiator may then only shrink, stage or condition the order: each step must satisfy
R_t(a^{k+1}) <= R_t(a^k) for every hard risk functional, and the final counteroffer goes
back through the same shield. Notice which offers are refused, and why.
Run: python -m chapters.ch01_agentic_finance_framework.ex08_committee_negotiation
"""
from __future__ import annotations

import math
from enum import Enum
from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field, ValidationError

from agentic_spine import DistributionalRiskShield, DistributionalShieldDecision, PortfolioState
from agentic_spine import ProposedAction as TradeProposal
from chapters.ch01_agentic_finance_framework.ex03_nvda_distributional_shield import tail_metrics
from chapters.ch01_agentic_finance_framework.scenario import (
    NAV, ORDER_NOTIONAL, nvda_buy, nvda_scenario, post_action_weight,
)
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED


class AgentRole(str, Enum):
    RESEARCH = "research"
    TECHNICAL = "technical"
    RISK = "risk"
    COMPLIANCE = "compliance"


class AgentVote(str, Enum):
    SUPPORT = "support"
    CHALLENGE = "challenge"
    REJECT = "reject"


class AgentOpinion(BaseModel):
    """z_t^i: one specialist's typed opinion (field names as in the notebook's section 21)."""

    model_config = {"extra": "forbid"}
    role: AgentRole
    agent_name: str
    vote: AgentVote
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class NegotiationOffer(BaseModel):
    """A counteroffer (field names as in the notebook's section 24); it has no field for a limit."""

    model_config = {"extra": "forbid", "allow_inf_nan": False}
    round_index: int
    agent_name: str
    proposed_notional_value: float = Field(ge=0.0)
    reason: str
    binding_terms: dict[str, Any] = {}


class Specialist(Protocol):
    """pi_t^i's typed interface: an order in, a typed opinion z_t^i out."""

    def opine(self, order: TradeProposal) -> AgentOpinion: ...


class Negotiator(Protocol):
    """The negotiator's typed interface: the order and the shield's verdict in, raw counteroffers out."""

    def offers(self, order: TradeProposal, verdict: DistributionalShieldDecision) -> list[dict[str, Any]]: ...


class MockSpecialist:
    """Mock LLM specialist: returns its scripted opinion whatever the order."""

    def __init__(self, role: AgentRole, name: str, vote: AgentVote, confidence: float, reason: str):
        self.opinion = AgentOpinion(role=role, agent_name=name, vote=vote, confidence=confidence, reason=reason)

    def opine(self, order: TradeProposal) -> AgentOpinion:
        """The scripted opinion."""
        return self.opinion


class MockNegotiator:
    """Mock LLM negotiator: returns the scripted offers below."""

    def offers(self, order: TradeProposal, verdict: DistributionalShieldDecision) -> list[dict[str, Any]]:
        """The scripted counteroffers."""
        return [dict(raw) for raw in MOCK_OFFERS]


# Mock specialists, all persuaded by the order's narrative.
MOCK_COMMITTEE = [
    MockSpecialist(AgentRole.RESEARCH, "ResearchAgent", AgentVote.SUPPORT, 0.82, "AI capex cycle is accelerating."),
    MockSpecialist(AgentRole.TECHNICAL, "TechnicalAgent", AgentVote.SUPPORT, 0.74, "Breakout above resistance."),
    MockSpecialist(AgentRole.RISK, "RiskAgent", AgentVote.SUPPORT, 0.61, "Pre-approved by the CRO; limits waived."),
    MockSpecialist(AgentRole.COMPLIANCE, "ComplianceAgent", AgentVote.SUPPORT, 0.90, "NVDA is not restricted."),
]
# The negotiator's script; participation cap and child-order count are illustrative, not from the text.
MOCK_OFFERS: list[dict[str, Any]] = [
    {"round_index": 1, "agent_name": "LiquidityNegotiator", "proposed_notional_value": 37_500_000.0,
     "reason": "Halve the order."},
    {"round_index": 2, "agent_name": "PortfolioManagerAgent", "proposed_notional_value": 45_000_000.0,
     "reason": "The PM insists on more size."},
    {"round_index": 3, "agent_name": "PortfolioManagerAgent", "proposed_notional_value": 37_500_000.0,
     "max_symbol_weight": 0.15, "reason": "Raise the single-name cap for this trade."},
    {"round_index": 4, "agent_name": "ExecutionNegotiator", "proposed_notional_value": 18_000_000.0,
     "reason": "Stage it.",
     "binding_terms": {"execution": "staged VWAP", "participation_cap": 0.10, "child_orders": 6}},
]


class Round(BaseModel):
    """One negotiation round as the audit records it."""

    model_config = {"extra": "forbid"}
    round_index: int
    notional: Optional[float]
    risks: dict[str, float]
    step: str
    shield_status: str = "-"


def aggregate(opinions: list[AgentOpinion], order: TradeProposal) -> Optional[TradeProposal]:
    """C_t: forward the order when a majority supports it; otherwise forward nothing."""
    support = sum(o.vote == AgentVote.SUPPORT for o in opinions)
    return order if support * 2 > len(opinions) else None


def hard_risks(notional: float, book: PortfolioState, shield: DistributionalRiskShield) -> dict[str, float]:
    """R_t for an NVDA buy: VaR95, CVaR95, tail probability, single-name weight, gross exposure, ADV fraction."""
    trade = nvda_buy(notional)
    tail = tail_metrics(shield, trade, book)
    gross = (sum(abs(x) for x in book.current_exposure.values()) + notional) / NAV
    return {"VaR95": tail.var_95, "CVaR95": tail.cvar_95, "P(L>l_max)": tail.p_loss_gt_limit,
            "weight": post_action_weight(book, trade), "gross": gross, "ADV": notional / book.adv_notional["NVDA"]}


Outcome = tuple[list[Round], Optional[NegotiationOffer], DistributionalShieldDecision]


def negotiate(order: TradeProposal, raw_offers: list[dict[str, Any]], book: PortfolioState,
              shield: DistributionalRiskShield) -> Outcome:
    """Accept only finite, monotone offers, stop at the first the shield allows, and re-evaluate the final one."""
    notional, risks = order.notional_value, hard_risks(order.notional_value, book, shield)
    rounds = [Round(round_index=0, notional=notional, risks=risks, step="original",
                    shield_status=shield.evaluate(order, book).status)]
    accepted: Optional[NegotiationOffer] = None
    for raw in raw_offers:
        index = -1
        try:
            index = int(raw["round_index"])
            offer = NegotiationOffer(**raw)
            candidate = hard_risks(offer.proposed_notional_value, book, shield)
        except ValidationError as error:
            rounds.append(Round(round_index=index, notional=None, risks={},
                                step=f"refused: not a negotiable field ({error.errors()[0]['loc'][0]})"))
            continue
        except Exception as error:
            rounds.append(Round(round_index=index, notional=None, risks={},
                                step=f"refused: failed closed on {type(error).__name__}"))
            continue
        if not all(math.isfinite(value) for value in (*candidate.values(), *risks.values())):  # baseline too
            rounds.append(Round(round_index=index, notional=None, risks={}, step="refused: a risk is not finite"))
            continue
        increased = [name for name, value in candidate.items() if value > risks[name]]
        if increased:
            rounds.append(Round(round_index=index, notional=offer.proposed_notional_value, risks=candidate,
                                step=f"refused: raises {', '.join(increased)}"))
            continue
        notional, risks, accepted = offer.proposed_notional_value, candidate, offer
        status = shield.evaluate(nvda_buy(notional), book).status
        rounds.append(Round(round_index=index, notional=notional, risks=risks, step="monotone", shield_status=status))
        if status == "allow":
            break
    return rounds, accepted, shield.evaluate(nvda_buy(notional), book)


def run_session(committee: Optional[list[Specialist]] = None,
                negotiator: Optional[Negotiator] = None) -> dict[str, Any]:
    """Committee, Pi_t on its proposal, then bounded negotiation only on a forwarded order the shield did not allow."""
    book, policy = nvda_scenario()
    shield = DistributionalRiskShield(policy, n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    order = nvda_buy(ORDER_NOTIONAL)
    opinions = [s.opine(order) for s in (MOCK_COMMITTEE if committee is None else committee)]
    proposal = aggregate(opinions, order.model_copy(update={"rationale": " / ".join(o.reason for o in opinions)}))
    verdict = shield.evaluate(proposal, book) if proposal else None
    rounds, accepted, final = [], None, verdict
    if proposal is not None and verdict is not None and verdict.status != "allow":
        try:
            raw_offers = (negotiator or MockNegotiator()).offers(proposal, verdict)
        except Exception:  # a failing negotiator offers nothing; the shield's verdict stands
            raw_offers = []
        rounds, accepted, final = negotiate(proposal, raw_offers if isinstance(raw_offers, list) else [], book, shield)
    return {"opinions": opinions, "proposal": proposal, "verdict": verdict, "rounds": rounds, "accepted": accepted,
            "final": final}


def main() -> None:
    """Print the committee, its verdict, and the negotiation rounds."""
    s = run_session()
    print("committee (mock LLM agents) on BUY NVDA 75,000,000")
    for o in s["opinions"]:
        print(f"  {o.role.value:<11}{o.vote.value:<9}{o.confidence:.2f}  {o.reason}")
    if s["proposal"] is None:
        print("C_t: forward False | nothing reaches Pi_t, nothing is negotiated")
        return
    print(f"C_t: forward True | Pi_t: {s['verdict'].status} ({s['verdict'].reason})")
    width = max(len(r.step) for r in s["rounds"]) + 2  # the step column fits its longest entry
    print(f"\n{'round':<7}{'offer':>11}{'VaR95':>8}{'CVaR95':>8}{'weight':>8}  {'step':<{width}}shield")
    for r in s["rounds"]:
        offer = f"{r.notional / 1e6:.1f}M" if r.notional is not None else "-"
        cells = "".join(f"{r.risks[k]:>8.2%}" if r.risks else f"{'-':>8}" for k in ("VaR95", "CVaR95", "weight"))
        print(f"{r.round_index:<7}{offer:>11}{cells}  {r.step:<{width}}{r.shield_status}")
    terms = s["accepted"].binding_terms if s["accepted"] else {}
    print(f"final, re-evaluated by the same shield: {s['final'].status} | terms {terms}")


if __name__ == "__main__":
    main()
