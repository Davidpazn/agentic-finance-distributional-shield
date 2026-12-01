"""Chapter 8, helper for ex06 (Durable Execution): live implementations of the workflow's activities.

Not a runnable example. These are mock services: each dispatch is charged ACTIVITY_COST so ex06 can measure
wasted work, and the order gateway books one order per idempotency key unless told to ignore keys.
"""
from __future__ import annotations

from typing import Any, Callable

from agentic_spine import make_base_portfolio
from chapters.ch08_tool_use._audit import SimClock, canonical_hash

ACTIVITY_COST = {"get_orderbook": 1.0, "llm_classify_liquidity": 20.0, "get_positions": 1.0,  # illustrative
                 "submit_order": 2.0, "record_fill": 1.0, "escalate_to_trader": 1.0}


def make_live(llm: Any, clock: SimClock, orders: list[str], spent: list[float],
              honor_keys: bool = True) -> dict[str, Callable[[dict[str, Any]], Any]]:
    """The activities' live implementations; each dispatch is charged ACTIVITY_COST."""
    booked: dict[str, str] = {}

    def submit_order(a: dict[str, Any]) -> str:
        if honor_keys and a["idempotency_key"] in booked:
            return booked[a["idempotency_key"]]
        orders.append("ord-" + canonical_hash([a, len(orders)])[:8])
        booked[a["idempotency_key"]] = orders[-1]
        return orders[-1]

    handlers: dict[str, Callable[[dict[str, Any]], Any]] = {
        "get_orderbook": lambda a: {"spread_bps": 2.0, "depth": 12_000,
                                    "decision_time_timestamp": clock.now().isoformat()},
        "llm_classify_liquidity": llm.classify,
        "get_positions": lambda a: make_base_portfolio().current_exposure,
        "submit_order": submit_order,
        "record_fill": lambda a: {"fill_id": "fill-" + a["order_id"][4:]},
        "escalate_to_trader": lambda a: "ticket-" + canonical_hash(a)[:6],
    }
    return {name: _charged(name, handler, spent) for name, handler in handlers.items()}


def _charged(name: str, handler: Callable[..., Any], spent: list[float]) -> Callable[[dict[str, Any]], Any]:
    def call(args: dict[str, Any]) -> Any:
        spent.append(ACTIVITY_COST[name])
        return handler(args)
    return call
