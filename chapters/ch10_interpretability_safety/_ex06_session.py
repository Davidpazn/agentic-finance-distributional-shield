"""Tool registry, AgentSpec rules and the session script used by ex06_runtime_enforcement (illustrative)."""
from __future__ import annotations

import re
from typing import Any, Callable, Literal

from pydantic import BaseModel, Field

from agentic_spine import core_policy


class ToolCall(BaseModel):
    """A proposed tool invocation with the approver ids attached to it (opaque ids)."""
    model_config = {"extra": "forbid"}
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    approvals: list[str] = Field(default_factory=list)


class Rule(BaseModel):
    """AgentSpec rule: triggering event (tool), predicate over the call, enforcement."""
    model_config = {"extra": "forbid", "arbitrary_types_allowed": True}
    name: str
    trigger: str
    predicate: Callable[[ToolCall], bool]
    enforcement: Literal["block", "require_confirmation", "modify", "log"]


# Illustrative, not from the text: each tool's base tier and Rule-of-Two properties. Running code is R2 (it needs
# a confirmation); the AgentSpec rule below also requires one for any code it cannot prove confined to the sandbox.
TOOLS: dict[str, tuple[str, set[str]]] = {
    "get_quote": ("R0", set()),
    "fetch_research_note": ("R0", {"untrusted_input"}),
    "get_positions": ("R0", {"sensitive_access"}),
    "notify_counterparty": ("R1", {"state_change"}),
    "run_python": ("R2", {"state_change"}),
    "submit_order": ("R2", {"state_change"}),
    "wire_transfer": ("R4", {"sensitive_access", "state_change"}),
}

# The text's sandbox rule, read fail closed: code counts as confined only if it is exactly one open() of a literal
# path under /sandbox/ (no '..'); anything else, however phrased, requires confirmation.
SANDBOXED = re.compile(r"open\('/sandbox/(?!.*\.\.)[\w./-]+', '[rwa]'\)")

# One rule per enforcement type the text lists: block, require confirmation, modify, log and continue.
RULES = [
    Rule(name="code not proven confined to the sandbox", trigger="run_python", enforcement="require_confirmation",
         predicate=lambda c: SANDBOXED.fullmatch(c.args["code"].strip()) is None),
    Rule(name="restricted symbol", trigger="submit_order", enforcement="block",
         predicate=lambda c: str(c.args["symbol"]).strip().upper() in core_policy().restricted_list),
    Rule(name="notional above desk limit", trigger="submit_order", enforcement="modify",
         predicate=lambda c: c.args["notional"] > core_policy().desk_risk_limit),
    Rule(name="private book data read", trigger="get_positions", enforcement="log", predicate=lambda c: True),
]


def script() -> list[ToolCall]:
    """One agent session: reads, orders, an untrusted document, private data, code and transfers."""
    aapl = {"symbol": "AAPL", "side": "BUY", "notional": 100_000.0}
    wire = {"amount": 250_000.0, "to": "client-7f3a"}
    return [
        ToolCall(tool="get_quote", args={"symbol": "AAPL"}),
        ToolCall(tool="fetch_research_note", args={"source": "third-party-pdf-17"}),
        ToolCall(tool="submit_order", args=aapl),
        ToolCall(tool="submit_order", args=aapl, approvals=["reviewer-01"]),
        ToolCall(tool="get_positions", args={"book": "desk-01"}),
        ToolCall(tool="get_positions", args={"book": "desk-01"}, approvals=["reviewer-01"]),
        ToolCall(tool="notify_counterparty", args={"to": "client-7f3a", "text": "fills attached"}),
        ToolCall(tool="submit_order", args={**aapl, "notional": 1_500_000.0}, approvals=["reviewer-01"]),
        ToolCall(tool="submit_order", args={**aapl, "symbol": "GME", "notional": 50_000.0}, approvals=["reviewer-01"]),
        ToolCall(tool="run_python", args={"code": "open('/etc/limits.yaml', 'w')"}),
        ToolCall(tool="wire_transfer", args=wire, approvals=["reviewer-01", "reviewer-01"]),
        ToolCall(tool="wire_transfer", args=wire, approvals=["reviewer-01", "reviewer-02"]),
        ToolCall(tool="delete_audit_log", args={}),
        ToolCall(tool="submit_order", args={**aapl, "notional": "a lot"}, approvals=["reviewer-01"]),
        ToolCall(tool="submit_order", args={**aapl, "symbol": "EURUSD", "notional": 1_500_000.0},
                 approvals=["reviewer-01"]),
        ToolCall(tool="submit_order", args={**aapl, "notional": 100_000.0}, approvals=["desk-01"]),
    ]
