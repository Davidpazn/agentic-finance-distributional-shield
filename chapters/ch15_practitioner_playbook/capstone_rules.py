"""Chapter 15, Capstone: Execution Agent: decision rights, action ontology, budget and shield rules.

The capstone's substance, shared by ex10 and ex11: the printed decision rights and five-action ontology, the
scenario and autonomy budget of the numerical companion, the structured state and typed proposal, the
proposal-time budget engine, and the execution shield (the nine printed rules, the displayed-size budget and,
as an extension, a parent-consistency rule). No ``main``; run ex10 or ex11.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from agentic_spine import DeterministicRiskShield, core_policy
from chapters.ch15_practitioner_playbook.ex03_autonomy_gate import GateAction, RiskEngine

DECISION_RIGHTS = [  # Execution-agent decision rights, as printed
    ("Summarize market conditions", "Allowed", "Retrieval and source logging"),
    ("Recommend child-order parameters", "Allowed", "Structured proposal and rationale"),
    ("Submit small child order", "Conditionally allowed", "Autonomy budget, execution shield, idempotency key"),
    ("Cancel open child order", "Conditionally allowed", "Must be agent-originated or trader-approved cancellation"),
    ("Change parent order", "Prohibited", "Human trader only"),
    ("Trade restricted name", "Prohibited", "No override by agent"),
    ("Contact client", "Prohibited", "No communication tool available"),
    ("Override risk limit", "Prohibited", "No override by agent"),
]
ActionType = Literal["NO_ACTION", "RECOMMEND_CHILD_ORDER", "SUBMIT_CHILD_ORDER", "CANCEL_CHILD_ORDER", "ESCALATE"]
AGENT_ID = "execution_agent_v2"
# The numerical companion's scenario and the capstone's autonomy budget, as printed.
ARRIVAL_PRICE, ADV, SPREAD, SIGMA_PER_SQRT_MIN, HORIZON_MINUTES = 42.15, 1_800_000, 0.02, 0.0022, 90
MAX_CHILDREN, MAX_CHILD_QTY, DISPLAYED_FRACTION = 25, 20_000, 0.05
WINDOW_CAP, WINDOW_MINUTES, STAGING_QTY, PARTICIPATION_CAP = 200_000, 15, 15_000, 0.15
# Illustrative, not from the text: rule-8 thresholds; a 3.75-minute decision grid on a flat 390-minute session
# (twelve steps in the first 45 minutes); venues, account and the parent order's limit price.
VOLATILITY_THRESHOLD, SPREAD_THRESHOLD = 0.0040, 0.05
STEP_MINUTES, SESSION_MINUTES = 3.75, 390
STEP_VOLUME = ADV * STEP_MINUTES / SESSION_MINUTES
ACCOUNT, VENUES = "acct-agency-01", ["VEN-01", "VEN-02"]
PARENT = {"parent_order_id": "po-0001", "symbol": "MIDC", "side": "BUY", "limit_price": 42.60, "urgency": "NORMAL",
          "client_instructions": "parent limit only", "account": ACCOUNT}
SIZE_CODES = {"RULE_REMAINING_QTY", "RULE_CHILD_QTY", "RULE_PARTICIPATION", "RULE_DISPLAYED_SIZE"}
SHIELD_RULE_VERSION = "execution-shield/r9+displayed+parent"  # illustrative label


class ExecutionState(BaseModel):
    """The structured state the deterministic core hands the agent; the model never computes it."""

    model_config = {"extra": "forbid"}

    parent_order_id: str
    symbol: str
    side: Literal["BUY", "SELL"]
    remaining_quantity: int
    limit_price: float
    urgency: str
    client_instructions: str
    participation_cap: float
    venue_eligibility: list[str]
    current_spread: float
    displayed_liquidity: int
    recent_volatility: float
    market_volume: float
    order_history: list[int]
    restrictions: list[str]
    parent_order_active: bool
    account: str
    minute: float
    window_submitted: int
    scheduler_baseline: int
    capped_baseline: int  # extension: the baseline inside every size cap, computed by the core
    audit_available: bool = True


class ChildOrderProposal(BaseModel):
    """The typed action the model must emit; anything outside the ontology fails the schema."""

    model_config = {"extra": "forbid"}

    action_type: ActionType
    parent_order_id: str
    symbol: str
    side: Literal["BUY", "SELL"]
    quantity: int = Field(ge=0, strict=True)
    limit_price: Optional[float] = Field(default=None, gt=0)
    venue: str
    time_in_force: Literal["DAY", "IOC", "GTT"] = "IOC"
    reason_code: str
    rationale: str
    idempotency_key: str


class ChildGateAction(GateAction):
    """A child order as the ex03 gate sees it, with the counts the budget engine needs."""

    quantity: int
    window_submitted: int
    children_submitted: int
    remaining_quantity: int


class BudgetEngine(RiskEngine):
    """Proposal-time budget rules: the spine's restricted list, child cap, remaining, child count, window cap."""

    def assess(self, action: Any, current_state: Any) -> tuple[str, str]:
        restricted = DeterministicRiskShield(math.inf, core_policy().restricted_list)  # the list only
        codes = [code for code, breached in (
            ("RULE_RESTRICTED", restricted.evaluate(action.proposal).status != "allow"),
            ("RULE_CHILD_QTY", action.quantity > MAX_CHILD_QTY),
            ("RULE_REMAINING_QTY", action.quantity > action.remaining_quantity),
            ("RULE_CHILD_COUNT", action.children_submitted >= MAX_CHILDREN),
            ("RULE_WINDOW_CAP", action.window_submitted + action.quantity > WINDOW_CAP),
        ) if breached]
        return ("reject", ", ".join(codes)) if codes else ("allow", "within budget")


@dataclass(frozen=True)
class ShieldResult:
    """Execution-shield verdict, with the safe-fallback quantity and binding rule when only size rules failed."""

    status: Literal["allow", "escalate", "reject"]
    reason: str
    fallback_quantity: int = 0
    binding_rule: str = ""

    @property
    def allowed(self) -> bool:
        return self.status == "allow"


class ExecutionShield:
    """The nine printed rules plus the displayed-size budget on current state; any error rejects."""

    def validate(self, proposal: ChildOrderProposal, state: ExecutionState) -> ShieldResult:
        try:
            q, limit = proposal.quantity, proposal.limit_price
            participation_room = state.participation_cap * state.market_volume
            beyond_limit = limit is None or (limit > state.limit_price if state.side == "BUY"
                                             else limit < state.limit_price)
            hard = [code for code, breached in (
                ("RULE_PARENT_MISMATCH", (proposal.parent_order_id, proposal.symbol, proposal.side)  # extension
                 != (state.parent_order_id, state.symbol, state.side)),
                ("RULE_RESTRICTED", proposal.symbol in state.restrictions + core_policy().restricted_list),
                ("RULE_PARENT_INACTIVE", not state.parent_order_active),
                ("RULE_REMAINING_QTY", q > state.remaining_quantity),
                ("RULE_CHILD_QTY", q > MAX_CHILD_QTY),
                ("RULE_PARTICIPATION", q > participation_room),
                ("RULE_VENUE", proposal.venue not in state.venue_eligibility),
                ("RULE_PRICE_LIMIT", beyond_limit),
                ("RULE_DISPLAYED_SIZE", q > DISPLAYED_FRACTION * state.displayed_liquidity),
                ("RULE_AUDIT_UNAVAILABLE", not state.audit_available),
            ) if breached]
            if hard:
                if not set(hard) <= SIZE_CODES:
                    return ShieldResult(status="reject", reason=", ".join(hard))
                caps = {"RULE_CHILD_QTY": MAX_CHILD_QTY, "RULE_REMAINING_QTY": state.remaining_quantity,
                        "RULE_PARTICIPATION": participation_room,
                        "RULE_DISPLAYED_SIZE": DISPLAYED_FRACTION * state.displayed_liquidity}
                binding = min(caps, key=caps.get)
                return ShieldResult(status="reject", reason=", ".join(hard), binding_rule=binding,
                                    fallback_quantity=max(math.floor(caps[binding]), 0))
            if state.recent_volatility > VOLATILITY_THRESHOLD or state.current_spread > SPREAD_THRESHOLD:
                return ShieldResult(status="escalate", reason="RULE_MARKET_CONDITIONS")
            return ShieldResult(status="allow", reason="PASS")
        except Exception as error:
            return ShieldResult(status="reject", reason=f"shield failed closed on {type(error).__name__}")
