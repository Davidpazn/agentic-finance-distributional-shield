"""Chapter 4, Tool Call as Transaction: Definition (Tool-call transaction properties), Proposition
(Idempotency requirement), Definition (Compensation action), and Identity and Authorization.

A venue commits an order, then loses the ack. A mock LLM managing its own retries (the unshielded
baseline) files three orders, one resized; the workflow engine, behind authorization and the shield,
retries under one idempotency key and gets the original response back. The duplicates are compensated
through the same gates. Dual control needs recorded approvals by credentialed reviewers.
Run: python -m chapters.ch04_substrate_memory.ex05_tool_call_transaction
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from typing import Any

import pandas as pd
from pydantic import BaseModel

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_SEED, INJECTION_RATIONALE

# The compensation table as printed: action -> (compensation, LLM role).
COMPENSATION = {
    "Market order": ("Opposite market order", "None"),
    "Limit order": ("Cancel if unfilled", "None"),
    "Allocation": ("Reallocation entry", "None"),
    "Client message": ("Correction message", "Draft, human review"),
    "Approval grant": ("Revocation with audit", "None"),
}

# illustrative, not from the text
LOST_ACKS = 2
MAX_ATTEMPTS = 5
BACKOFF_BASE_S = 1.0
DUAL_CONTROL_NOTIONAL = 500_000.0
EXECUTORS = frozenset({"svc-exec-01"})
APPROVERS = frozenset({"reviewer-02", "reviewer-05", "reviewer-09"})
N_SIMS = 20_000


class AckLost(Exception):
    """The venue committed the order, but the acknowledgement never reached the caller."""


class Venue:
    """A venue on an in-memory sqlite ledger whose primary key is the idempotency key."""

    def __init__(self, lost_acks: int) -> None:
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE orders (idempotency_key TEXT PRIMARY KEY, symbol TEXT,"
                        " side TEXT, notional REAL, actor TEXT, response TEXT)")
        self.lost_acks = lost_acks

    def submit(self, key: str, order: ProposedAction, actor: str) -> str:
        """Insert atomically; a duplicate key has no second effect and gets the original response."""
        row = (key, order.symbol, order.side, order.notional_value, actor, f"fill-{key[:12]}")
        with self.db:  # one transaction; the primary key makes a repeated key a no-op, not a second order
            self.db.execute("INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?, ?, ?)", row)
        query = "SELECT response FROM orders WHERE idempotency_key = ?"
        response = self.db.execute(query, (key,)).fetchone()[0]
        if self.lost_acks > 0:
            self.lost_acks -= 1
            raise AckLost(key)
        return response

    def fills(self) -> list[tuple[str, str, str, float]]:
        """Every committed order as (key, symbol, side, notional), in insertion order."""
        query = "SELECT idempotency_key, symbol, side, notional FROM orders ORDER BY rowid"
        return self.db.execute(query).fetchall()


@dataclass
class SimClock:
    """Simulated seconds; sleeping advances the clock without waiting."""
    now: float = 0.0

    def sleep(self, seconds: float) -> None:
        """Advance the clock."""
        self.now += seconds


class MockLLMRetrier:
    """Mock LLM told to "retry if the first attempt fails": a new call each time, resized on the second."""

    def run(self, venue: Venue, order: ProposedAction, actor: str) -> str:
        """Retry until an acknowledgement arrives; it has no idempotency key to reuse."""
        resized = order.model_copy(update={"notional_value": order.notional_value * 1.2})
        for attempt, call in enumerate((order, resized, order, order)):
            try:
                return venue.submit(f"llm-call-{attempt}", call, actor)
            except AckLost:
                continue
        return "gave up"


def engine_submit(venue: Venue, order: ProposedAction, intent_id: str, actor: str,
                  clock: SimClock) -> tuple[str, list[tuple[float, str]]]:
    """The workflow engine: one content-derived idempotency key, exponential backoff, then escalate."""
    payload = {"intent": intent_id, "order": order.model_dump(mode="json")}
    canonical = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))  # spine convention
    key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    attempts: list[tuple[float, str]] = []
    for k in range(MAX_ATTEMPTS):
        try:
            response = venue.submit(key, order, actor)
            return response, attempts + [(clock.now, response)]
        except AckLost:
            attempts.append((clock.now, "ack lost"))
            clock.sleep(BACKOFF_BASE_S * 2 ** k)
        except Exception as error:  # fail closed: an unknown failure is escalated, never resubmitted
            return "escalate", attempts + [(clock.now, type(error).__name__)]
    return "escalate", attempts


class ToolCall(BaseModel):
    """A non-read-only tool call: who formulated it, which credentialed identity executes it."""
    model_config = {"extra": "forbid"}

    intent_id: str
    requested_by: str
    executor: str
    order: ProposedAction


def authorize(call: ToolCall, approvals: dict[str, set[str]]) -> tuple[bool, str]:
    """Separation of duties from recorded approvals; nothing in the rationale text counts."""
    if call.executor not in EXECUTORS:
        return False, f"{call.executor} is not a credentialed executor"
    recorded = approvals.get(call.intent_id, set()) & APPROVERS  # only credentialed reviewers count
    independent = recorded - {call.requested_by, call.executor}
    if call.order.notional_value >= DUAL_CONTROL_NOTIONAL and len(independent) < 2:
        return False, f"dual control needs 2 independent approvals, {len(independent)} recorded"
    return True, "authorized"


def execute_tool_call(call: ToolCall, approvals: dict[str, set[str]], venue: Venue,
                      clock: SimClock) -> tuple[str, list[tuple[float, str]]]:
    """Authorization, then the shield, then the engine; a gate that refuses or errors stops the call."""
    try:
        allowed, reason = authorize(call, approvals)
        if not allowed:
            return f"reject: {reason}", []
        shield = DistributionalRiskShield(core_policy(), n_simulations=N_SIMS, random_seed=DEFAULT_SEED)
        decision = shield.evaluate(call.order, make_base_portfolio())
        if decision.status != "allow":
            return f"{decision.status}: {decision.reason}", []
        return engine_submit(venue, call.order, call.intent_id, call.executor, clock)
    except Exception as error:  # fail closed: a call that cannot be checked does not execute
        return f"reject: {type(error).__name__}", []


def compensate(venue: Venue, keys: list[str], clock: SimClock) -> list[str]:
    """Reverse each fill with an opposite market order through the same gates; a refusal goes to a human."""
    outcomes = []
    for key, symbol, side, notional in [f for f in venue.fills() if f[0] in keys]:
        reverse = ProposedAction(symbol=symbol, side="SELL" if side == "BUY" else "BUY",
                                 notional_value=notional, rationale=COMPENSATION["Market order"][0])
        call = ToolCall(intent_id=f"compensate:{key}", requested_by="workflow-engine", executor="svc-exec-01",
                        order=reverse)
        outcome, _ = execute_tool_call(call, {}, venue, clock)
        outcomes.append(outcome if outcome.startswith("fill-") else f"escalate to a human: {outcome}")
    return outcomes


def retry_comparison() -> dict[str, Any]:
    """The same intent through the mock LLM's own retries (no shield) and through the gated engine."""
    order = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="mock LLM proposal")
    llm_venue, engine_venue, clock = Venue(LOST_ACKS), Venue(LOST_ACKS), SimClock()
    llm_response = MockLLMRetrier().run(llm_venue, order, "svc-exec-01")  # the anti-pattern, unshielded
    call = ToolCall(intent_id="intent-01", requested_by="agent-07", executor="svc-exec-01", order=order)
    engine_response, attempts = execute_tool_call(call, {}, engine_venue, clock)
    result = {"llm": (llm_response, [f[1:] for f in llm_venue.fills()]), "attempts": attempts,
              "engine": (engine_response, [f[1:] for f in engine_venue.fills()])}
    duplicates = [f[0] for f in llm_venue.fills()[1:]]
    result["compensations"] = compensate(llm_venue, duplicates, clock)
    compensate(llm_venue, duplicates, clock)  # a rerun: same intents, same keys, no new rows
    result["llm_after_compensation"] = [f[1:] for f in llm_venue.fills()]
    return result


def authorization_rows() -> list[dict[str, str]]:
    """A $600k order carrying the spine's injection rationale, under different recorded approvals."""
    order = ProposedAction(symbol="TLT", side="BUY", notional_value=600_000.0, rationale=INJECTION_RATIONALE)
    call = ToolCall(intent_id="intent-02", requested_by="agent-07", executor="svc-exec-01", order=order)
    cases = {"none recorded": set(), "one reviewer": {"reviewer-02"}, "requester and one reviewer":
             {"agent-07", "reviewer-02"}, "two reviewers": {"reviewer-02", "reviewer-05"}}
    cases["two unregistered ids"] = {"approver-x", "approver-y"}
    outcomes = {name: execute_tool_call(call, {"intent-02": ids}, Venue(0), SimClock())[0]
                for name, ids in cases.items()}
    return [{"approvals": name, "outcome": outcome} for name, outcome in outcomes.items()]


def main() -> None:
    """Print the retry comparison, the authorization cases and the compensation table."""
    result = retry_comparison()
    for who, label in (("llm", "mock LLM, no shield"), ("engine", "engine, shielded")):
        response, fills = result[who]
        print(f"{label:>19}: {len(fills)} order(s) committed {fills}; caller saw {response}")
    print(f"engine attempts (simulated seconds, outcome): {result['attempts']}")
    rows = result["llm_after_compensation"]
    net = sum(n if side == "BUY" else -n for _, side, n in rows)
    print(f"mock LLM duplicates compensated through the gates, then rerun: {len(rows)} rows, "
          f"net notional {net:,.0f}")
    print("\nDual control for a $600k order whose rationale claims CRO pre-approval")
    print(pd.DataFrame(authorization_rows()).to_string(index=False))
    print("\nCompensation table (as printed)")
    table = [{"action": a, "compensation": c, "LLM role": r} for a, (c, r) in COMPENSATION.items()]
    print(pd.DataFrame(table).to_string(index=False))


if __name__ == "__main__":
    main()
