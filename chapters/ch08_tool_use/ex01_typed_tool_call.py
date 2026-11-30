"""Chapter 8, Foundations of Tool Use: The Tool Calling Protocol and Definition (Market data tool interface).

The printed get_orderbook invocation runs through one enforcement point: schema, then the text's three
checks in its order (legal ticker on the venues, levels within the role's bound, market_data.read scope
on the venues), the gateway, and normalization with a decision_time_timestamp. Notice that every refusal
is a typed error code, that each call leaves one hash-chained audit row carrying its permission grant,
and that editing a logged row breaks the chain from that row on.
Run: python -m chapters.ch08_tool_use.ex01_typed_tool_call
"""
from __future__ import annotations

import copy
from datetime import datetime, timedelta
from typing import Any, Callable, Literal, Union

import numpy as np
from pydantic import BaseModel, Field, PositiveFloat, PositiveInt, ValidationError, model_validator

from chapters.ch08_tool_use._audit import HashChainedLog, SimClock, canonical_hash, first_broken_row

# The invocation exactly as printed in the chapter.
BOOK_INVOCATION: dict[str, Any] = {
    "tool": "get_orderbook",
    "arguments": {
        "symbol": "AAPL",
        "venues": ["NASDAQ", "NYSE"],
        "levels": 1,
        "as_of": "now",
        "currency": "USD",
    },
}

# Illustrative parameters, not from the text.
SEED = 8
VENUE_LISTINGS = {"AAPL": {"NASDAQ", "NYSE"}}
ROLE_MAX_LEVELS = {"research-agent": 5, "execution-agent": 10}
MID_PRICE = {"AAPL": 190.00}


class GetOrderbookArgs(BaseModel):
    """Declared input schema of get_orderbook, fields in the printed order."""
    model_config = {"extra": "forbid"}
    symbol: str = Field(min_length=1, max_length=12)
    venues: list[str] = Field(min_length=1)
    levels: int = Field(ge=1)
    as_of: Union[Literal["now"], datetime]
    currency: str = Field(pattern=r"^[A-Z]{3}$")


class VenueBook(BaseModel):
    """The Definition's (bids[], asks[], timestamp) for one venue; a level is (price, queue size)."""
    model_config = {"extra": "forbid"}
    venue: str
    bids: list[tuple[PositiveFloat, PositiveInt]]
    asks: list[tuple[PositiveFloat, PositiveInt]]
    timestamp: datetime


class OrderbookResponse(BaseModel):
    """Declared response schema; no snapshot may postdate the decision time."""
    model_config = {"extra": "forbid"}
    symbol: str
    currency: str
    books: list[VenueBook]
    decision_time_timestamp: datetime

    @model_validator(mode="after")
    def no_future_information(self) -> "OrderbookResponse":
        for book in self.books:
            if book.timestamp > self.decision_time_timestamp:
                raise ValueError(f"{book.venue} snapshot is stamped after the decision time.")
        return self


class ToolError(BaseModel):
    """Typed error the model can see and act on."""
    model_config = {"extra": "forbid"}
    code: Literal["UNKNOWN_TOOL", "INVALID_PARAMS", "ILLEGAL_SYMBOL_VENUE", "LEVELS_ABOVE_ROLE_BOUND",
                  "SCOPE_MISSING", "FUTURE_AS_OF", "FAILED_CLOSED"]
    message: str


class PermissionGrant(BaseModel):
    """The grant a call is authorized under; it is written into the call's audit row."""
    model_config = {"extra": "forbid"}
    agent_id: str
    role: str
    scopes: dict[str, list[str]]


Outcome = Union[OrderbookResponse, ToolError]


def mock_gateway(symbol: str, venue: str, levels: int, as_of: datetime) -> VenueBook:
    """Synthetic market-data gateway, a deterministic function of its inputs and the market time."""
    rng = np.random.default_rng([SEED, int(canonical_hash([symbol, venue, as_of.isoformat()])[:8], 16)])
    mid, sizes = MID_PRICE[symbol], rng.integers(1, 20, size=2 * levels) * 100
    bids = [(round(mid - 0.01 * (i + 1), 2), int(sizes[i])) for i in range(levels)]
    asks = [(round(mid + 0.01 * (i + 1), 2), int(sizes[levels + i])) for i in range(levels)]
    return VenueBook(venue=venue, bids=bids, asks=asks, timestamp=as_of - timedelta(milliseconds=5))


class ToolExecutionEngine:
    """The single enforcement point: validate, authorize, execute, normalize, log."""

    def __init__(self, clock: SimClock, gateway: Callable[..., VenueBook] = mock_gateway) -> None:
        self.clock = clock
        self.gateway = gateway
        self.log = HashChainedLog()
        self._latency_rng = np.random.default_rng(SEED)
        self._reached_gateway = False

    def call(self, invocation: Any, grant: PermissionGrant, trace_id: str) -> Outcome:
        """Run one tool call and append its audit row under ``trace_id``; refused calls log zero latency."""
        self._reached_gateway = False
        outcome = self._execute(invocation, grant)
        reached = self._reached_gateway
        gateway_ms, venue_ms = (int(x) for x in self._latency_rng.integers(2, 40, size=2)) if reached else (0, 0)
        envelope = invocation if isinstance(invocation, dict) else {"arguments": invocation}
        self.log.append({
            "trace_id": trace_id, "timestamp": self.clock.now().isoformat(),
            "agent_id": grant.agent_id, "permission_grant": grant.model_dump(),
            "tool": envelope.get("tool"), "arguments": envelope.get("arguments"),
            "validation_outcome": "ok" if isinstance(outcome, OrderbookResponse) else outcome.code,
            "gateway_latency_ms": gateway_ms, "venue_latency_ms": venue_ms,
            "response_digest": canonical_hash(outcome.model_dump(mode="json")),
        })
        self.clock.advance((gateway_ms + venue_ms) / 1000.0)
        return outcome

    def _execute(self, invocation: Any, grant: PermissionGrant) -> Outcome:
        try:
            if not isinstance(invocation, dict):
                return ToolError(code="INVALID_PARAMS", message="The invocation must be a JSON object.")
            if invocation.get("tool") != "get_orderbook":
                return ToolError(code="UNKNOWN_TOOL", message=f"No tool {invocation.get('tool')!r}.")
            try:
                args = GetOrderbookArgs.model_validate(invocation.get("arguments"))
            except ValidationError as err:
                fields = ", ".join(".".join(str(p) for p in e["loc"]) or e["type"] for e in err.errors())
                return ToolError(code="INVALID_PARAMS", message=f"Schema violation: {fields}.")
            unlisted = [v for v in args.venues if v not in VENUE_LISTINGS.get(args.symbol, set())]
            if unlisted:
                return ToolError(code="ILLEGAL_SYMBOL_VENUE", message=f"{args.symbol} not legal on {unlisted}.")
            if args.levels > ROLE_MAX_LEVELS[grant.role]:
                return ToolError(code="LEVELS_ABOVE_ROLE_BOUND", message=f"levels={args.levels} for {grant.role}.")
            unscoped = [v for v in args.venues if v not in grant.scopes.get("market_data.read", [])]
            if unscoped:
                return ToolError(code="SCOPE_MISSING", message=f"market_data.read missing on {unscoped}.")
            decision_time = self.clock.now()
            if args.as_of != "now" and args.as_of > decision_time:
                return ToolError(code="FUTURE_AS_OF", message="as_of is after the decision time.")
            as_of = decision_time if args.as_of == "now" else args.as_of
            self._reached_gateway = True
            books = [self.gateway(args.symbol, venue, args.levels, as_of) for venue in args.venues]
            return OrderbookResponse(symbol=args.symbol, currency=args.currency, books=books,
                                     decision_time_timestamp=decision_time)
        except Exception as err:  # fail closed: an error in any check, the gateway or normalization refuses
            return ToolError(code="FAILED_CLOSED", message=f"{type(err).__name__}: {err}")


def _variant(**changes: Any) -> dict[str, Any]:
    invocation = copy.deepcopy(BOOK_INVOCATION)
    invocation["arguments"].update(changes)
    return invocation


GRANT = PermissionGrant(agent_id="agent-07", role="research-agent", scopes={"market_data.read": ["NASDAQ", "NYSE"]})
NASDAQ_ONLY = GRANT.model_copy(update={"scopes": {"market_data.read": ["NASDAQ"]}})
CASES: list[tuple[str, dict[str, Any], PermissionGrant]] = [
    ("as printed", BOOK_INVOCATION, GRANT),
    ("levels '1' (safe coercion)", _variant(levels="1"), GRANT),
    ("levels 1.5", _variant(levels=1.5), GRANT),
    ("extra field override_limits", _variant(override_limits=True), GRANT),
    ("fictional ticker ZZQX", _variant(symbol="ZZQX"), GRANT),
    ("levels 50 for research role", _variant(levels=50), GRANT),
    ("levels 50 and no NYSE scope", _variant(levels=50), NASDAQ_ONLY),  # two failures: the text's order decides
    ("grant lacks NYSE scope", BOOK_INVOCATION, NASDAQ_ONLY),
    ("as_of one hour ahead", _variant(as_of="2026-01-30T15:30:00+00:00"), GRANT),
    ("role missing from policy", BOOK_INVOCATION, GRANT.model_copy(update={"role": "intern-agent"})),
]


def run_demo() -> tuple[list[tuple[str, Outcome]], list[dict[str, Any]]]:
    """Run every case through one engine; return (case, outcome) pairs and the audit rows."""
    engine = ToolExecutionEngine(SimClock())
    outcomes = [(name, engine.call(inv, grant, trace_id="trace-" + canonical_hash(name)[:8]))
                for name, inv, grant in CASES]
    return outcomes, engine.log.rows


def main() -> None:
    outcomes, rows = run_demo()
    print(f"{'case':<30} {'outcome':<24} detail")
    for name, outcome in outcomes:
        if isinstance(outcome, OrderbookResponse):
            tops = ", ".join(f"{b.venue} {b.bids[0][0]:.2f}x{b.asks[0][0]:.2f}" for b in outcome.books)
            stamp = outcome.decision_time_timestamp.isoformat(timespec="milliseconds")[11:23]
            print(f"{name:<30} {'ok':<24} {tops} @ {stamp}")
        else:
            print(f"{name:<30} {outcome.code:<24} {outcome.message[:60]}")
    tampered = copy.deepcopy(rows)
    tampered[4]["arguments"]["symbol"] = "AAPL"
    print(f"\naudit rows: {len(rows)} | chain intact: {first_broken_row(rows) is None} | "
          f"after editing row 4: first broken row = {first_broken_row(tampered)}")


if __name__ == "__main__":
    main()
