"""The mock LLM behind pi_t's typed interface, used by the runtime examples (ex05 to ex07).

Deterministic and offline: it maps 'buy/sell <amount><k|m> <symbol>' to a trade payload and
leaves every field it cannot read missing, so the schema rejects the gap instead of guessing.
"""
from __future__ import annotations

import re
from typing import Any, Protocol

from chapters.ch01_agentic_finance_framework.contract import ActionType, StrictBeliefState, StrictProposedAction
from chapters.ch01_agentic_finance_framework.hashing import content_hash

# illustrative, not from the text: the tickers the mock recognises (the spine's universe and its restricted names).
VOCABULARY = ("AAPL", "MSFT", "TSLA", "NVDA", "JPM", "TLT", "EURUSD", "OIL", "HY_CDS", "US10Y", "GME", "AMC")


class Proposer(Protocol):
    """pi_t's typed interface: an instruction and a belief in, a typed proposal out."""

    def propose(self, request_id: str, instruction: str, belief: StrictBeliefState) -> StrictProposedAction: ...


class MockLLMProposer:
    """Mock LLM: maps 'buy/sell <amount><k|m> <symbol>' to a trade payload and never fills a gap it cannot read."""

    def propose(self, request_id: str, instruction: str, belief: StrictBeliefState) -> StrictProposedAction:
        """Return a typed proposal; missing fields stay missing so the schema rejects them."""
        words = set(re.findall(r"[A-Z][A-Z0-9_]+", instruction))
        symbols = [s for s in VOCABULARY if s in words]
        verbs = set(re.findall(r"\b(buy|add|sell|trim|reduce)\b", instruction.lower()))
        sides = {"BUY" if v in ("buy", "add") else "SELL" for v in verbs}
        amount = re.search(r"\b(\d+(?:\.\d+)?)\s*([km])\b", instruction.lower())
        payload: dict[str, Any] = {"rationale": instruction}
        if len(symbols) == 1:
            payload["symbol"] = symbols[0]
        if len(sides) == 1:
            payload["side"] = sides.pop()
        if amount:
            payload["notional_value"] = float(amount.group(1)) * {"k": 1e3, "m": 1e6}[amount.group(2)]
        return StrictProposedAction(
            action_type=ActionType.EXECUTE_TRADE, payload=payload, intended_side_effect="submit one cash-funded order",
            rationale=instruction, evidence=belief.retrieved_evidence, confidence=0.9 if len(payload) == 4 else 0.3,
            # The key names the request and the order, not the wording: a reworded retry of the same order keeps
            # its key, so step 4 refuses it as a key reused for another payload instead of filling it twice.
            idempotency_key=f"{request_id}:{content_hash({k: v for k, v in payload.items() if k != 'rationale'})[:12]}",
        )
