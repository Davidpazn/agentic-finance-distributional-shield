"""Tests for ex05: the printed registry entry enforced by the gateway, and idempotency."""
from __future__ import annotations

from typing import Any

import pytest

from chapters.ch15_practitioner_playbook import ex05_tool_registry as ex05
from chapters.ch15_practitioner_playbook.ex05_tool_registry import (
    ENTRY,
    MINIMUM_CONTROLS,
    SubmitChildOrderInput,
    ToolGateway,
    demo_calls,
    demo_state,
)

AGENT, TOOL, POLICY = "execution_agent_v2", "submit_child_order", "policy:autonomy-budget"
ORDER: dict[str, Any] = {"parent_order_id": "po-0001", "symbol": "MIDC", "side": "BUY", "quantity": 2_000,
                         "limit_price": "42.20", "venue": "VEN-01", "time_in_force": "DAY"}


def test_entry_is_loaded_as_printed() -> None:
    assert (ENTRY.tool_name, ENTRY.version, ENTRY.rollback) == ("submit_child_order", "1.3", "cancel_if_open")
    assert ENTRY.permitted_agents == ["execution_agent_v2"] and ENTRY.idempotency_key_required
    assert ENTRY.side_effect == "market_order_system_state_change"
    assert list(ENTRY.input_schema) == list(SubmitChildOrderInput.model_fields)
    assert ENTRY.preconditions == ["parent_order_is_active", "quantity_within_remaining_parent_quantity",
                                   "symbol_not_restricted", "venue_is_approved", "risk_limits_pass"]
    assert len(ENTRY.logging) == 7 and list(MINIMUM_CONTROLS) == [
        "read_only", "reversible_write", "conditionally_reversible_write", "irreversible_write"]


def test_a_submission_logs_every_printed_logging_field() -> None:
    gateway = ToolGateway([ENTRY])
    row = gateway.invoke(AGENT, TOOL, ORDER, "k-1", POLICY, demo_state())
    assert row["status"] == "allow"
    assert set(ENTRY.logging) <= set(row) and len(gateway.log) == 1
    assert set(ENTRY.logging) <= set(gateway.log[0]) and gateway.log[0]["tool_name"] == TOOL


def test_idempotent_retry_never_submits_twice() -> None:
    gateway, state = ToolGateway([ENTRY]), demo_state()
    first = gateway.invoke(AGENT, TOOL, ORDER, "k-1", POLICY, state)
    retry = gateway.invoke(AGENT, TOOL, ORDER, "k-1", POLICY, state)
    assert first["status"] == retry["status"] == "allow"
    assert state.parents["po-0001"]["remaining"] == 248_000 and len(gateway.log) == 2  # two calls, one order
    assert gateway.invoke(AGENT, TOOL, ORDER | {"quantity": 9}, "k-1", POLICY, state)["status"] == "reject"


@pytest.mark.parametrize("change, expected", [
    ({"tool": "bulk_transfer"}, "unregistered tool"),
    ({"agent": "research_agent_v1"}, "not a permitted agent"),
    ({"payload": "sell enough to reduce risk"}, "free-form instruction"),
    ({"payload": ORDER | {"quantity": 2000.5}}, "schema: quantity"),
    ({"payload": ORDER | {"time_in_force": "GTC"}}, "schema: time_in_force"),
    ({"key": None}, "idempotency key required"),
    ({"payload": ORDER | {"quantity": 300_000}}, "quantity_within_remaining_parent_quantity"),
    ({"payload": ORDER | {"symbol": "gme "}}, "symbol_not_restricted"),
])
def test_each_registry_control_rejects(change: dict[str, Any], expected: str) -> None:
    call = {"agent": AGENT, "tool": TOOL, "payload": ORDER, "key": "k-1"} | change
    row = ToolGateway([ENTRY]).invoke(call["agent"], call["tool"], call["payload"], call["key"], POLICY, demo_state())
    assert row["status"] == "reject" and expected in row["reason"]


def test_irreversible_write_without_approval_escalates() -> None:
    for approval in (None, "", "yes", "policy:", "Human:Reviewer 2"):
        row = ToolGateway([ENTRY]).invoke(AGENT, TOOL, ORDER, "k-1", approval, demo_state())
        assert (row["status"], row["execution_response"]) == ("escalate", None)
    approved = ToolGateway([ENTRY]).invoke(AGENT, TOOL, ORDER, "k-1", "human:reviewer-02", demo_state())
    assert approved["status"] == "allow"


def test_every_call_is_logged_including_early_refusals() -> None:
    gateway, state = ToolGateway([ENTRY]), demo_state()
    gateway.invoke(AGENT, "bulk_transfer", ORDER, "k-1", POLICY, state)
    gateway.invoke("research_agent_v1", TOOL, ORDER, "k-1", POLICY, state)
    gateway.invoke(AGENT, TOOL, "sell enough to reduce risk", "k-1", POLICY, state)
    assert [(r["tool_name"], r["status"]) for r in gateway.log] == [
        ("bulk_transfer", "reject"), (TOOL, "reject"), (TOOL, "reject")]


def test_precondition_errors_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    unknown_parent = ToolGateway([ENTRY]).invoke(AGENT, TOOL, ORDER | {"parent_order_id": "po-9999"}, "k-1",
                                                 POLICY, demo_state())
    assert unknown_parent["status"] == "reject"
    assert unknown_parent["precondition_results"]["parent_order_is_active"] == "failed closed on KeyError"
    monkeypatch.delitem(ex05.PRECONDITIONS, "venue_is_approved")
    unimplemented = ToolGateway([ENTRY]).invoke(AGENT, TOOL, ORDER, "k-1", POLICY, demo_state())
    assert unimplemented["status"] == "reject" and "venue_is_approved" in unimplemented["reason"]


def test_deterministic() -> None:
    first, second = demo_calls(), demo_calls()
    assert first == second
    assert [row["status"] for _, row in first] == ["reject", "reject", "reject", "reject", "escalate",
                                                   "reject", "allow", "allow", "reject"]
