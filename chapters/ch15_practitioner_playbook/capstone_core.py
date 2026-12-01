"""Chapter 15, Capstone: Execution Agent: the services the printed `execution_agent_step` calls.

Schema validation, step results, the audit trail (with an intent row before submission, an extension), the
handoff adapter, the order adapter (staging above 15,000 shares applies here, where an order is submitted,
and an optional venue, an extension, fills IOC orders only within their limit), the deterministic core, and
`wire`, which hands the ten services over under the listing's names. The rules are in `capstone_rules`; the
choices that decide how the two printed listings compose are in ex10. No ``main``; run ex10 or ex11.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional, Union

from pydantic import BaseModel, ValidationError

from agentic_spine import ProposedAction, core_policy
from chapters.ch15_practitioner_playbook._hashing import canonical_hash
from chapters.ch15_practitioner_playbook.capstone_rules import (
    AGENT_ID, ARRIVAL_PRICE, DISPLAYED_FRACTION, HORIZON_MINUTES, MAX_CHILD_QTY, PARTICIPATION_CAP,
    SHIELD_RULE_VERSION, STAGING_QTY, VENUES, WINDOW_MINUTES, ChildOrderProposal, ExecutionShield, ExecutionState,
    ShieldResult)
from chapters.ch15_practitioner_playbook.ex02_handoff_protocol import HandoffPacket, TimeSensitivity
from chapters.ch15_practitioner_playbook.ex03_autonomy_gate import Escalate
from chapters.ch15_practitioner_playbook.ex05_tool_registry import ENTRY, OrderSystemState, ToolGateway


@dataclass(frozen=True)
class SchemaResult:
    """Schema validation: ``ok`` and either the typed proposal or the error type."""

    ok: bool
    proposal: Optional[ChildOrderProposal]
    errors: str = ""


class SchemaValidator:
    """Validates the model's raw output against :class:`ChildOrderProposal`."""

    def validate(self, raw: Any) -> SchemaResult:
        try:  # re-validate from fields: a model built without validation must not pass on its type alone
            fields = raw.__dict__ if isinstance(raw, BaseModel) else dict(raw)
            return SchemaResult(ok=True, proposal=ChildOrderProposal(**fields))
        except (ValidationError, TypeError, ValueError) as error:
            return SchemaResult(ok=False, proposal=None, errors=type(error).__name__)


@dataclass(frozen=True)
class NoAction:
    """No order this step (spine status ``reject`` when a proposal was refused)."""

    reason: str
    status: Literal["reject"] = "reject"


@dataclass(frozen=True)
class SendToTrader:
    """A handoff packet delivered to the trader (spine status ``escalate``)."""

    packet: HandoffPacket
    proposal: Optional[ChildOrderProposal] = None
    status: Literal["escalate"] = "escalate"


StepResult = Union[NoAction, Escalate, SendToTrader, dict]


class AuditTrail:
    """Audit service: rows carry schema version, shield-rule version and PRNG state; ids come from content."""

    def __init__(self, prng_state: Callable[[], str] = lambda: "none"):
        self.rows: list[dict[str, Any]] = []
        self.prng_state = prng_state
        self.available = True

    def _log(self, kind: str, **payload: Any) -> None:
        if not self.available:
            raise ConnectionError("audit service unavailable")
        row = {"kind": kind, "schema_version": f"{ENTRY.tool_name}@{ENTRY.version}",
               "shield_rule_version": SHIELD_RULE_VERSION, "prng_state": self.prng_state(), **payload}
        self.rows.append(row | {"row_id": "row-" + canonical_hash(row, 12)})

    def log_schema_failure(self, proposal: Any, schema_result: SchemaResult) -> None:
        self._log("schema_failure", proposal=str(proposal), errors=schema_result.errors)

    def log_escalation(self, packet: HandoffPacket) -> None:
        self._log("escalation", packet=packet.model_dump(mode="json"))

    def log_rejection(self, proposal: ChildOrderProposal, shield_result: Any) -> None:
        self._log("rejection", proposal=proposal.model_dump(), reason=shield_result.reason)

    def log_intent(self, proposal: ChildOrderProposal) -> None:
        self._log("intent", proposal=proposal.model_dump())

    def log_execution(self, state: ExecutionState, context: list[str], proposal: ChildOrderProposal,
                      shield_result: ShieldResult, result: dict[str, Any], reconciliation: str) -> None:
        self._log("execution", minute=state.minute, baseline=state.scheduler_baseline, proposal=proposal.model_dump(),
                  constraint_checks=shield_result.reason, status=result["status"], reconciliation=reconciliation,
                  execution_response=result.get("execution_response"), fill_price=result.get("fill_price"))


class HandoffAdapter:
    """Builds the ex02 handoff packet for a staged, recommended or escalated child order."""

    def build_packet(self, state: ExecutionState, context: list[str], proposal: ChildOrderProposal,
                     budget_result: Any) -> HandoffPacket:
        outcome = getattr(budget_result, "outcome", budget_result)
        spine = ProposedAction(symbol=proposal.symbol, side=proposal.side, rationale=proposal.rationale,
                               notional_value=proposal.quantity * ARRIVAL_PRICE)
        return HandoffPacket(
            decision_requested=["approve", "reject", "modify"], agent_proposal=spine,
            business_rationale=proposal.rationale, constraint_status={"autonomy_gate": outcome.reason},
            uncertainty_and_conflicts=list(context), rejected_alternatives=["NO_ACTION this step"],
            time_sensitivity=TimeSensitivity(deadline_step=math.ceil(state.minute) + 2, default="abort"),
            audit_link="audit-" + canonical_hash([state.model_dump(), proposal.model_dump()], 16),
            current_state_hash=canonical_hash(state.model_dump(), 16),
            deferral_reason="policy_violation" if outcome.status == "escalate" else "exception")


Venue = Callable[[ChildOrderProposal], Optional[float]]


class OrderAdapter:
    """The narrow adapter over ex05's gateway; staging applies here, and an optional venue fills IOC orders."""

    def __init__(self, orders: OrderSystemState, venue: Optional[Venue] = None):
        self.gateway, self.orders, self.venue = ToolGateway([ENTRY]), orders, venue
        self.outcomes: dict[str, dict[str, Any]] = {}  # final outcome per idempotency key, for replays

    def submit(self, proposal: ChildOrderProposal, idempotency_key: str,
               approval: str = "policy:autonomy-budget") -> dict[str, Any]:
        staged = proposal.quantity > STAGING_QTY and not approval.startswith("human:")
        payload = {"parent_order_id": proposal.parent_order_id, "symbol": proposal.symbol, "side": proposal.side,
                   "quantity": proposal.quantity, "venue": proposal.venue, "time_in_force": proposal.time_in_force,
                   "limit_price": None if proposal.limit_price is None else f"{proposal.limit_price:.2f}"}
        result = self.gateway.invoke(AGENT_ID, ENTRY.tool_name, payload, idempotency_key,
                                     None if staged else approval, self.orders)
        if staged and result["status"] == "escalate":  # a gateway reject keeps its own reason
            return result | {"reason": f"staged for trader approval: above {STAGING_QTY:,} shares"}
        if result["reason"].startswith("idempotent replay"):  # the original outcome, nothing resubmitted
            return self.outcomes.get(idempotency_key, result) | {"reason": result["reason"], "replay": True}
        if result["status"] != "allow" or self.venue is None:
            self.outcomes[idempotency_key] = result
            return result
        price, limit = self.venue(proposal), proposal.limit_price
        if price is None or (limit is not None and (price > limit if proposal.side == "BUY" else price < limit)):
            record = self.orders.parents[proposal.parent_order_id]
            record["remaining"] += proposal.quantity  # an unfilled IOC order leaves the parent untouched
            unfilled = {"execution_response": "ioc_unfilled", "post_action_state": {"remaining": record["remaining"]}}
            result = result | unfilled
        else:
            result = result | {"execution_response": "filled", "fill_price": price}
        self.outcomes[idempotency_key] = result
        return result


class DeterministicCore:
    """System of record: parent orders (ex05 order state), the submission history and the market snapshot."""

    def __init__(self, market: Callable[[float], dict[str, float]], parent: dict[str, Any], quantity: int,
                 audit_probe: Callable[[], bool] = lambda: True):
        self.market, self.parent, self.minute, self.audit_probe = market, parent, 0.0, audit_probe
        self.orders = OrderSystemState(parents={parent["parent_order_id"]: {"active": True, "remaining": quantity}},
                                       restricted_list=core_policy().restricted_list,
                                       desk_limit=core_policy().desk_risk_limit)
        self.history: list[tuple[float, int]] = []

    def load_execution_state(self, parent_order_id: str) -> ExecutionState:
        record, snap = self.orders.parents[parent_order_id], self.market(self.minute)
        window = sum(q for m, q in self.history if self.minute - m < WINDOW_MINUTES)
        caps = (snap["baseline"], record["remaining"], MAX_CHILD_QTY, PARTICIPATION_CAP * snap["volume"],
                DISPLAYED_FRACTION * snap["displayed"])
        return ExecutionState(
            **self.parent, remaining_quantity=record["remaining"], parent_order_active=record["active"] and
            record["remaining"] > 0 and self.minute < HORIZON_MINUTES, participation_cap=PARTICIPATION_CAP,
            venue_eligibility=VENUES, current_spread=snap["spread"], displayed_liquidity=int(snap["displayed"]),
            recent_volatility=snap["volatility"], market_volume=snap["volume"],
            order_history=[q for _, q in self.history], restrictions=[], minute=self.minute, window_submitted=window,
            scheduler_baseline=int(snap["baseline"]), capped_baseline=max(math.floor(min(caps)), 0),
            audit_available=self.audit_probe())

    def reconcile(self, result: dict[str, Any]) -> str:
        """Post-action shield: record each new submission, filled or not, and check the parent's remaining."""
        if result.get("status") != "allow" or result.get("replay"):
            return "not executed"
        # The 25-child and 15-minute budgets count child orders submitted, not fills.
        self.history.append((self.minute, result["request_payload"]["quantity"]))
        remaining = self.orders.parents[result["request_payload"]["parent_order_id"]]["remaining"]
        if remaining != result["post_action_state"]["remaining"] or remaining < 0:
            return "mismatch"
        return "unfilled" if result.get("execution_response") == "ioc_unfilled" else "reconciled"


def wire(core: DeterministicCore, llm: Any, retrieval: Any, gate: Callable[..., Any],
         audit: Optional[AuditTrail] = None, venue: Optional[Venue] = None) -> dict[str, Any]:
    """The ten services of the printed listing, under its names."""
    return {"deterministic_core": core, "retrieval_layer": retrieval, "llm": llm, "schema_validator": SchemaValidator(),
            "autonomy_gate": gate, "handoff": HandoffAdapter(), "audit": audit or AuditTrail(),
            "execution_shield": ExecutionShield(), "order_adapter": OrderAdapter(core.orders, venue),
            "reconcile": core.reconcile}
