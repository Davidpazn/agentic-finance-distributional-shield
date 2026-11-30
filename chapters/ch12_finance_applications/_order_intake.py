"""Chapter 12, Example 1: A Population of LLM Execution Agents (MFG): the order-intake boundary (helper for ex01).

The typed OrderIntent a mock LLM fills from a PM's email, and the desk confirmation that binds a trader's
approval to the exact intent they were shown ("for human approval" comes from Reference Architectures by
Function: Trading, not from Example 1). Imported by ex01.
"""
from __future__ import annotations

import re
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from .template import content_hash

SESSION_HOURS = 6.5  # illustrative, not from the text


class OrderIntent(BaseModel):
    """The only object the LLM may produce: a typed parent-order intent (Example 1 liquidates)."""

    model_config = {"extra": "forbid"}

    symbol: str
    side: Literal["SELL"]
    quantity: float = Field(gt=0.0)
    horizon_hours: float = Field(gt=0.0, le=SESSION_HOURS)
    urgency: Literal["low", "medium", "high"]
    benchmark: Literal["arrival", "vwap"]


class OrderIntakeLLM(Protocol):
    """Typed boundary: free text in, raw structured fields out (validated downstream)."""

    def propose(self, email: str) -> dict[str, Any]: ...


class MockLLMOrderIntake:
    """Mock LLM: deterministic pattern extraction standing in for a structured-output call."""

    def propose(self, email: str) -> dict[str, Any]:
        fields: dict[str, Any] = {"side": "SELL" if re.search(r"\b(sell|work out of|liquidate)\b", email, re.I) else "BUY"}
        order = re.search(r"([\d,]+)\s+(?:shares of\s+)?([A-Z]{2,5})\b", email)
        if order:
            fields["quantity"], fields["symbol"] = float(order.group(1).replace(",", "")), order.group(2)
        patterns = (("horizon_hours", r"(\d+(?:\.\d+)?)\s*hours?"), ("urgency", r"\b(low|medium|high)\b"),
                    ("benchmark", r"\b(arrival|vwap)\b"))
        for key, pattern in patterns:
            found = re.search(pattern, email, re.I)
            if found:
                fields[key] = found.group(1).lower()
        return fields


class DeskConfirmation(BaseModel):
    """A trader's approval of the parsed OrderIntent they were shown, identified by its hash."""

    model_config = {"extra": "forbid"}

    trader_id: str
    intent_hash: str


def desk_confirms(email: str, trader_id: str = "trader-02") -> DeskConfirmation:
    """Simulated desk: the trader confirms the intent exactly as the mock LLM parsed it."""
    intent = OrderIntent.model_validate(MockLLMOrderIntake().propose(email))
    return DeskConfirmation(trader_id=trader_id, intent_hash=content_hash(intent.model_dump()))
