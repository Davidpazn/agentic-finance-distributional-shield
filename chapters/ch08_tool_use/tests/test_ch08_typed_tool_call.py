"""Tests for ex01: the printed get_orderbook listing, typed refusals, fail-closed paths, audit chain."""
from __future__ import annotations

import copy
from datetime import datetime, timedelta

import pytest

from chapters.ch08_tool_use._audit import SimClock, canonical_hash, first_broken_row
from chapters.ch08_tool_use.ex01_typed_tool_call import (
    BOOK_INVOCATION,
    GRANT,
    OrderbookResponse,
    ToolError,
    ToolExecutionEngine,
    VenueBook,
    run_demo,
)
from experiments.execution_spine import _sha


def test_listing_is_reproduced_as_printed() -> None:
    assert BOOK_INVOCATION == {
        "tool": "get_orderbook",
        "arguments": {"symbol": "AAPL", "venues": ["NASDAQ", "NYSE"], "levels": 1, "as_of": "now", "currency": "USD"},
    }
    assert list(BOOK_INVOCATION["arguments"]) == ["symbol", "venues", "levels", "as_of", "currency"]


def test_each_case_gets_its_expected_typed_outcome() -> None:
    outcomes, _ = run_demo()
    codes = [o.code if isinstance(o, ToolError) else "ok" for _, o in outcomes]
    assert codes == ["ok", "ok", "INVALID_PARAMS", "INVALID_PARAMS", "ILLEGAL_SYMBOL_VENUE",
                     "LEVELS_ABOVE_ROLE_BOUND", "LEVELS_ABOVE_ROLE_BOUND", "SCOPE_MISSING", "FUTURE_AS_OF",
                     "FAILED_CLOSED"]


def test_checks_run_in_the_texts_order() -> None:
    outcomes = dict(run_demo()[0])
    assert outcomes["levels 50 and no NYSE scope"].code == "LEVELS_ABOVE_ROLE_BOUND"  # levels before scope
    assert outcomes["fictional ticker ZZQX"].code == "ILLEGAL_SYMBOL_VENUE"
    both = copy.deepcopy(BOOK_INVOCATION)
    both["arguments"].update(symbol="ZZQX", levels=50)
    assert ToolExecutionEngine(SimClock()).call(both, GRANT, "trace-o").code == "ILLEGAL_SYMBOL_VENUE"  # ticker first


def test_refused_calls_never_reach_the_gateway_and_log_zero_latency() -> None:
    _, rows = run_demo()
    for row in rows:
        reached = row["validation_outcome"] == "ok"
        assert (row["gateway_latency_ms"] > 0) == reached and (row["venue_latency_ms"] > 0) == reached


def test_a_non_object_invocation_is_refused_and_logged() -> None:
    engine = ToolExecutionEngine(SimClock())
    outcome = engine.call("get_orderbook AAPL", GRANT, "trace-s")  # type: ignore[arg-type]
    assert isinstance(outcome, ToolError) and outcome.code == "INVALID_PARAMS"
    assert engine.log.rows[0]["validation_outcome"] == "INVALID_PARAMS"


def test_response_carries_decision_time_and_no_future_snapshot() -> None:
    clock = SimClock()
    response = ToolExecutionEngine(clock).call(BOOK_INVOCATION, GRANT, "trace-t")
    assert isinstance(response, OrderbookResponse)
    assert response.decision_time_timestamp == SimClock().now()
    assert [b.venue for b in response.books] == ["NASDAQ", "NYSE"]
    assert all(b.timestamp <= response.decision_time_timestamp for b in response.books)


def test_audit_row_records_grant_and_chain_detects_tampering() -> None:
    _, rows = run_demo()
    assert len(rows) == 10 and first_broken_row(rows) is None
    assert rows[0]["permission_grant"] == GRANT.model_dump()
    assert rows[0]["validation_outcome"] == "ok" and rows[7]["validation_outcome"] == "SCOPE_MISSING"
    tampered = copy.deepcopy(rows)
    tampered[4]["arguments"]["symbol"] = "AAPL"
    assert first_broken_row(tampered) == 4


def test_unknown_tool_is_refused() -> None:
    outcome = ToolExecutionEngine(SimClock()).call({"tool": "submit_order", "arguments": {}}, GRANT, "trace-u")
    assert isinstance(outcome, ToolError) and outcome.code == "UNKNOWN_TOOL"


def _raising_gateway(*_: object) -> VenueBook:
    raise TimeoutError("venue feed did not answer")


def _future_stamped_gateway(symbol: str, venue: str, levels: int, as_of: datetime) -> VenueBook:
    return VenueBook(venue=venue, bids=[(1.0, 100)], asks=[(1.1, 100)], timestamp=as_of + timedelta(seconds=1))


@pytest.mark.parametrize("gateway, exc_name", [(_raising_gateway, "TimeoutError"),
                                               (_future_stamped_gateway, "ValidationError")])
def test_gateway_failures_fail_closed(gateway, exc_name: str) -> None:
    engine = ToolExecutionEngine(SimClock(), gateway=gateway)
    outcome = engine.call(BOOK_INVOCATION, GRANT, "trace-f")
    assert isinstance(outcome, ToolError) and outcome.code == "FAILED_CLOSED"
    assert outcome.message.startswith(exc_name)
    assert engine.log.rows[0]["validation_outcome"] == "FAILED_CLOSED"


def test_hash_convention_matches_execution_spine() -> None:
    obj = {"b": [1, 2.5], "a": "x"}
    assert canonical_hash(obj) == _sha(obj, 64)


def test_demo_is_deterministic() -> None:
    _, first = run_demo()
    _, second = run_demo()
    assert [r["row_hash"] for r in first] == [r["row_hash"] for r in second]
