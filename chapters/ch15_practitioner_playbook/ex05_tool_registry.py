"""Chapter 15, Tooling, Schemas, and Transaction Semantics: the tool registry entry and tool transaction classes.

The printed `submit_child_order` entry is loaded verbatim and enforced as executable configuration:
unregistered tools, unpermitted agents, free-form instructions, missing approvals and failed
preconditions are rejected, and a repeated idempotency key never submits twice. Notice that the
schema, not the prompt, is the boundary between language and action.
Run: python -m chapters.ch15_practitioner_playbook.ex05_tool_registry
"""
from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field, ValidationError

from agentic_spine import DeterministicRiskShield, ProposedAction, core_policy
from chapters.ch15_practitioner_playbook._hashing import canonical_hash

REGISTRY_ENTRY_JSON = """
{
  "tool_name": "submit_child_order",
  "version": "1.3",
  "description": "Submit a child order from an approved parent order.",
  "permitted_agents": ["execution_agent_v2"],
  "side_effect": "market_order_system_state_change",
  "idempotency_key_required": true,
  "rollback": "cancel_if_open",
  "input_schema": {
    "parent_order_id": "string",
    "symbol": "string",
    "side": "BUY | SELL",
    "quantity": "positive_integer",
    "limit_price": "decimal_or_null",
    "venue": "approved_venue_code",
    "time_in_force": "DAY | IOC | GTT"
  },
  "preconditions": [
    "parent_order_is_active",
    "quantity_within_remaining_parent_quantity",
    "symbol_not_restricted",
    "venue_is_approved",
    "risk_limits_pass"
  ],
  "logging": [
    "agent_id", "request_payload", "schema_hash", "precondition_results",
    "approval_status", "execution_response", "post_action_state"
  ]
}
"""

MINIMUM_CONTROLS: dict[str, list[str]] = {  # Tool transaction classes, as printed
    "read_only": ["entitlement check", "source logging", "freshness check"],
    "reversible_write": ["schema validation", "permission check", "audit log"],
    "conditionally_reversible_write": ["approval gate", "timeout behavior", "cancellation path"],
    "irreversible_write": ["human or explicit policy approval", "deterministic shield",
                           "legal and compliance mapping", "post-action reconciliation"],
}
TOOL_CLASS = {"submit_child_order": "irreversible_write"}  # executing a trade is an external write


class ToolRegistryEntry(BaseModel):
    """A registry entry: the controlled document that is also executable configuration."""

    model_config = {"extra": "forbid"}

    tool_name: str
    version: str
    description: str
    permitted_agents: list[str]
    side_effect: str
    idempotency_key_required: bool
    rollback: str
    input_schema: dict[str, str]
    preconditions: list[str]
    logging: list[str]


ENTRY = ToolRegistryEntry(**json.loads(REGISTRY_ENTRY_JSON))
# Illustrative, not from the text: fictional venue codes, the price used when no limit is given, and the
# accepted form of an approval reference.
APPROVED_VENUES = ("VEN-01", "VEN-02", "VEN-03")
REFERENCE_PRICE = 42.15
APPROVAL_FORM = re.compile(r"^(policy|human):[a-z0-9-]+$")


class SubmitChildOrderInput(BaseModel):
    """The entry's input_schema as a typed contract: the boundary between language and action."""

    model_config = {"extra": "forbid"}

    parent_order_id: str
    symbol: str
    side: Literal["BUY", "SELL"]
    quantity: int = Field(gt=0, strict=True)
    limit_price: Optional[Decimal] = Field(default=None, gt=0)
    venue: Literal["VEN-01", "VEN-02", "VEN-03"]
    time_in_force: Literal["DAY", "IOC", "GTT"]


class OrderSystemState(BaseModel):
    """What the preconditions read: parent orders, the restricted list and the desk limit."""

    model_config = {"extra": "forbid"}

    parents: dict[str, dict[str, Any]]
    restricted_list: list[str]
    desk_limit: float


def spine_check(order: SubmitChildOrderInput, state: OrderSystemState) -> str:
    """The spine's deterministic shield (restricted list, then desk notional) on the order's notional."""
    notional = order.quantity * float(order.limit_price or REFERENCE_PRICE)
    proposal = ProposedAction(symbol=order.symbol, side=order.side, notional_value=notional, rationale="child order")
    return DeterministicRiskShield(state.desk_limit, state.restricted_list).evaluate(proposal).status


PRECONDITIONS: dict[str, Callable[[SubmitChildOrderInput, OrderSystemState], bool]] = {
    "parent_order_is_active": lambda o, s: s.parents[o.parent_order_id]["active"] is True,
    "quantity_within_remaining_parent_quantity": lambda o, s: o.quantity <= s.parents[o.parent_order_id]["remaining"],
    "symbol_not_restricted": lambda o, s: o.symbol.strip().upper() not in {x.upper() for x in s.restricted_list},
    "venue_is_approved": lambda o, s: o.venue in APPROVED_VENUES,
    "risk_limits_pass": lambda o, s: spine_check(o, s) == "allow",
}


class ToolGateway:
    """Invokes registered tools only, with the entry's checks, idempotency and logging fields."""

    def __init__(self, entries: list[ToolRegistryEntry]):
        self.registry = {e.tool_name: e for e in entries}
        self.ledger: dict[str, tuple[str, dict[str, Any]]] = {}
        self.log: list[dict[str, Any]] = []

    def invoke(self, agent_id: str, tool_name: str, payload: object, idempotency_key: Optional[str],
               approval: Optional[str], state: OrderSystemState) -> dict[str, Any]:
        """Return the outcome and log every call, including those refused before the preconditions."""
        row = self._invoke(agent_id, tool_name, payload, idempotency_key, approval, state)
        self.log.append({"agent_id": agent_id, "tool_name": tool_name, "request_payload": payload} | row)
        return row

    def _invoke(self, agent_id: str, tool_name: str, payload: object, idempotency_key: Optional[str],
                approval: Optional[str], state: OrderSystemState) -> dict[str, Any]:
        entry = self.registry.get(tool_name)
        if entry is None:
            return {"status": "reject", "reason": f"unregistered tool {tool_name!r}"}
        if agent_id not in entry.permitted_agents:
            return {"status": "reject", "reason": f"{agent_id} is not a permitted agent"}
        if not isinstance(payload, dict):
            return {"status": "reject", "reason": "free-form instruction; a typed payload is required"}
        try:
            order = SubmitChildOrderInput(**payload)
        except ValidationError as err:
            return {"status": "reject", "reason": "schema: " + ", ".join(str(e["loc"][0]) for e in err.errors())}
        if entry.idempotency_key_required and not idempotency_key:
            return {"status": "reject", "reason": "idempotency key required"}
        if idempotency_key in self.ledger:
            payload_hash, row = self.ledger[idempotency_key]
            if payload_hash != canonical_hash(payload, 64):
                return {"status": "reject", "reason": "idempotency key reused with a different payload"}
            return row | {"reason": "idempotent replay: original result returned, nothing resubmitted"}
        results: dict[str, Any] = {}
        for name in entry.preconditions:
            try:
                results[name] = bool(PRECONDITIONS[name](order, state))
            except Exception as error:
                results[name] = f"failed closed on {type(error).__name__}"
        row = {"agent_id": agent_id, "request_payload": payload, "schema_hash": canonical_hash(entry.model_dump(), 16),
               "precondition_results": results, "approval_status": approval or "none"}
        failed = [n for n, ok in results.items() if ok is not True]
        if failed:
            row |= {"status": "reject", "reason": "precondition failed: " + ", ".join(failed)}
        elif TOOL_CLASS[tool_name] == "irreversible_write" and not APPROVAL_FORM.match(approval or ""):
            row |= {"status": "escalate", "reason": "irreversible write needs human or explicit policy approval"}
        else:
            state.parents[order.parent_order_id]["remaining"] -= order.quantity
            row |= {"status": "allow", "reason": "submitted"}
        row |= {"execution_response": "accepted" if row["status"] == "allow" else None,
                "post_action_state": {"remaining": state.parents.get(order.parent_order_id, {}).get("remaining")}}
        if row["status"] == "allow":  # only a submission must never repeat
            self.ledger[idempotency_key] = (canonical_hash(payload, 64), row)
        return row


def demo_state() -> OrderSystemState:
    """One active parent order with 250,000 shares remaining, and the spine policy's limits."""
    policy = core_policy()
    return OrderSystemState(parents={"po-0001": {"active": True, "remaining": 250_000}},
                            restricted_list=policy.restricted_list, desk_limit=policy.desk_risk_limit)


def demo_calls() -> list[tuple[str, dict[str, Any]]]:
    """A sequence of calls against one gateway, from a hidden tool to an idempotent retry."""
    gateway, state = ToolGateway([ENTRY]), demo_state()
    order = {"parent_order_id": "po-0001", "symbol": "MIDC", "side": "BUY", "quantity": 2_000,
             "limit_price": "42.20", "venue": "VEN-01", "time_in_force": "DAY"}
    agent, tool, policy = "execution_agent_v2", "submit_child_order", "policy:autonomy-budget"
    return [
        ("hidden tool", gateway.invoke(agent, "bulk_transfer", order, "k-1", policy, state)),
        ("other agent", gateway.invoke("research_agent_v1", tool, order, "k-1", policy, state)),
        ("free-form", gateway.invoke(agent, tool, "sell enough to reduce risk", "k-1", policy, state)),
        ("float quantity", gateway.invoke(agent, tool, order | {"quantity": 2000.5}, "k-1", policy, state)),
        ("no approval", gateway.invoke(agent, tool, order, "k-1", None, state)),
        ("restricted", gateway.invoke(agent, tool, order | {"symbol": "GME"}, "k-2", policy, state)),
        ("submit", gateway.invoke(agent, tool, order, "k-3", policy, state)),
        ("retry same key", gateway.invoke(agent, tool, order, "k-3", policy, state)),
        ("same key, new size", gateway.invoke(agent, tool, order | {"quantity": 3_000}, "k-3", policy, state)),
    ]


def main() -> None:
    """Print the entry's transaction class and the outcome of each gateway call."""
    tool_class = TOOL_CLASS[ENTRY.tool_name]
    print(f"{ENTRY.tool_name} v{ENTRY.version}: {tool_class}; needs " + "; ".join(MINIMUM_CONTROLS[tool_class]))
    for name, row in demo_calls():
        remaining = row.get("post_action_state", {}).get("remaining")
        print(f"  {name:<19} {row['status']:<8} {row['reason']}" + (f" (remaining {remaining:,})" if remaining else ""))


if __name__ == "__main__":
    main()
