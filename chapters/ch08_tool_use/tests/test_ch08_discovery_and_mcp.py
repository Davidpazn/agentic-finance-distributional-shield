"""Tests for ex02: negotiation as printed vs variant, discovery decisions, JSON-RPC codes, discovery cost."""
from __future__ import annotations

import json

import numpy as np
import pytest
from scipy.stats import norm

from agentic_spine import make_base_portfolio
from chapters.ch08_tool_use.ex02_discovery_and_mcp import (
    CATALOG,
    CONTEXT_BUDGET_K,
    CONTEXT_WINDOW_K,
    SERVER_CAPS,
    MockMCPServer,
    negotiate,
    negotiate_as_printed,
    run_demo,
)


def test_printed_rule_keeps_only_mandatory_and_variant_keeps_optional() -> None:
    client = frozenset({"tools/list", "tools/call", "tools/search", "resources/list"})
    assert negotiate_as_printed(client, SERVER_CAPS) == {"tools/list", "tools/call"}
    assert negotiate(client, SERVER_CAPS) == client


def test_printed_rule_is_non_empty_without_tools_call_while_variant_fails_closed() -> None:
    client = frozenset({"tools/list"})
    assert negotiate_as_printed(client, SERVER_CAPS) == {"tools/list"}
    assert negotiate(client, SERVER_CAPS) is None


def test_discovery_selects_or_asks_for_clarification() -> None:
    picks = [(agent, name, ok) for agent, _, name, _, ok in run_demo()["discovery"]]
    assert picks == [("agent-07", "get_orderbook", True), ("agent-07", "compute_var", True),
                     ("agent-07", "get_orderbook", False), ("agent-12", "submit_order", True),
                     ("agent-07", "get_orderbook", False)]


def test_call_outcomes_use_the_texts_error_codes() -> None:
    outcomes = {label: reply.get("error", {}).get("code", reply.get("result", {}).get("isError"))
                for label, reply in run_demo()["calls"]}
    assert outcomes == {"compute_var alpha=0.95": False, "compute_var alpha=1.5": -32602,
                        "unknown tool get_weather": -32602, "get_ohlcv in an outage": -32603,
                        "submit_order, read-only agent": True, "prompts/list, not negotiated": -32601}


def test_compute_var_matches_the_closed_form_within_one_percent() -> None:
    reply = dict(run_demo()["calls"])["compute_var alpha=0.95"]
    metrics = json.loads(reply["result"]["content"][0]["text"])
    book = make_base_portfolio()
    e = np.array([book.current_exposure[s] for s in book.symbols])
    sigma = float(np.sqrt(e @ np.array(book.covariance_matrix) @ e))
    assert metrics["VaR"] == pytest.approx(sigma * norm.ppf(0.95), rel=0.01)  # 54,585
    assert metrics["CVaR"] == pytest.approx(sigma * norm.pdf(norm.ppf(0.95)) / 0.05, rel=0.01)  # 68,452


def test_a_failed_handshake_leaves_no_session() -> None:
    server = MockMCPServer(CATALOG, SERVER_CAPS)
    server.rpc("initialize", agent_id="agent-07", capabilities=["tools/list", "tools/call"])
    assert server.rpc("initialize", agent_id="agent-12")["error"]["code"] == -32603
    assert server.rpc("tools/list")["error"]["code"] == -32601


def test_order_tools_never_succeed_without_the_shield() -> None:
    server = MockMCPServer(CATALOG, SERVER_CAPS)
    server.rpc("initialize", agent_id="agent-12", capabilities=["tools/list", "tools/call"])
    reply = server.rpc("tools/call", name="submit_order", arguments={
        "symbol": "GME", "side": "BUY", "qty": 1e9, "type": "market", "price": 1.0, "TIF": "day"})
    assert reply["result"]["isError"] is True and "shield" in reply["result"]["content"][0]["text"]


def test_no_session_and_unknown_agent_fail_closed() -> None:
    server = MockMCPServer(CATALOG, SERVER_CAPS)
    assert server.rpc("tools/list")["error"]["code"] == -32601
    assert server.rpc("initialize", agent_id="agent-99", capabilities=["tools/list", "tools/call"])["error"]["code"] == -32603
    assert server.rpc("tools/list")["error"]["code"] == -32601


def test_discovery_bandwidth_is_o_k_while_listing_is_o_n() -> None:
    cost = run_demo()["cost"]
    (n1, list1, search1, trips1, cmp1), _, (n3, list3, search3, trips3, cmp3) = cost
    assert n3 / n1 == 16
    assert 12 < list3 / list1 < 20
    assert search3 / search1 < 1.5
    assert (trips1, trips3) == (1, 1)  # counted requests for one tools/search
    assert (cmp1, cmp3) == (14, 224)  # counted cosines: one per permitted tool (read-only agent)


def test_context_budget_matches_the_text() -> None:
    used = sum(CONTEXT_BUDGET_K.values())
    assert (used, CONTEXT_WINDOW_K - used) == (32, 168)


def test_demo_is_deterministic() -> None:
    assert run_demo() == run_demo()
