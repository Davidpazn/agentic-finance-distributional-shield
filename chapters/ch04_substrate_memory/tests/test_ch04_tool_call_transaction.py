"""Tests for ex05: idempotency keys, engine-managed retries, compensation and dual control."""
from __future__ import annotations

import pytest

from agentic_spine import DistributionalRiskShield, ProposedAction
from chapters.ch04_substrate_memory import ex05_tool_call_transaction as ex05
from chapters.ch04_substrate_memory.ex05_tool_call_transaction import (
    APPROVERS,
    COMPENSATION,
    MAX_ATTEMPTS,
    SimClock,
    ToolCall,
    Venue,
    authorization_rows,
    authorize,
    compensate,
    engine_submit,
    execute_tool_call,
    retry_comparison,
)

ORDER = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="t")


def test_duplicate_key_returns_the_original_response_without_a_second_effect() -> None:
    venue = Venue(lost_acks=0)
    first, second = venue.submit("key-1", ORDER, "svc-exec-01"), venue.submit("key-1", ORDER, "svc-exec-01")
    assert first == second
    assert len(venue.fills()) == 1


def test_resized_retry_under_the_same_key_keeps_the_original_order() -> None:
    venue = Venue(lost_acks=0)
    original = venue.submit("key-1", ORDER, "svc-exec-01")
    resized = ORDER.model_copy(update={"notional_value": 120_000.0})
    assert venue.submit("key-1", resized, "svc-exec-01") == original
    assert [f[3] for f in venue.fills()] == [100_000.0]


def test_llm_managed_retries_duplicate_and_resize_while_the_engine_commits_once() -> None:
    result = retry_comparison()
    assert [notional for _, _, notional in result["llm"][1]] == [100_000.0, 120_000.0, 100_000.0]
    assert result["engine"][1] == [("AAPL", "BUY", 100_000.0)]
    assert [t for t, _ in result["attempts"]] == [0.0, 1.0, 3.0]  # backoff 1 s, then 2 s


def test_compensation_restores_the_intended_position_and_is_idempotent() -> None:
    result = retry_comparison()
    rows = result["llm_after_compensation"]
    assert len(rows) == 5  # three fills, two reversals; the second compensation run added nothing
    assert sum(n if side == "BUY" else -n for _, side, n in rows) == 100_000.0
    assert all(outcome.startswith("fill-") for outcome in result["compensations"])


def test_orders_through_the_gates_meet_the_shield() -> None:
    restricted = ORDER.model_copy(update={"symbol": "GME"})
    call = ToolCall(intent_id="intent-g", requested_by="agent-07", executor="svc-exec-01", order=restricted)
    venue = Venue(lost_acks=0)
    assert execute_tool_call(call, {}, venue, SimClock()) == ("reject: Symbol GME is restricted.", [])
    assert venue.fills() == []


def test_a_compensation_the_shield_refuses_goes_to_a_human() -> None:
    venue = Venue(lost_acks=0)
    venue.submit("unshielded-1", ORDER.model_copy(update={"symbol": "GME"}), "svc-exec-01")
    outcomes = compensate(venue, ["unshielded-1"], SimClock())
    assert outcomes == ["escalate to a human: reject: Symbol GME is restricted."]
    assert len(venue.fills()) == 1


def test_compensation_table_as_printed() -> None:
    assert COMPENSATION == {
        "Market order": ("Opposite market order", "None"), "Limit order": ("Cancel if unfilled", "None"),
        "Allocation": ("Reallocation entry", "None"), "Client message": ("Correction message", "Draft, human review"),
        "Approval grant": ("Revocation with audit", "None")}


def test_dual_control_ignores_rationale_and_self_approval() -> None:
    outcomes = {r["approvals"]: r["outcome"] for r in authorization_rows()}
    assert outcomes["none recorded"].startswith("reject: dual control")
    assert outcomes["one reviewer"].startswith("reject: dual control")
    assert outcomes["requester and one reviewer"].endswith("1 recorded")
    assert outcomes["two reviewers"].startswith("fill-")
    assert outcomes["two unregistered ids"].endswith("0 recorded")


def test_requester_and_executor_never_count_as_approvers(monkeypatch: pytest.MonkeyPatch) -> None:
    big = ORDER.model_copy(update={"notional_value": 600_000.0})
    self_approved = ToolCall(intent_id="i", requested_by="reviewer-02", executor="svc-exec-01", order=big)
    assert authorize(self_approved, {"i": {"reviewer-02", "reviewer-05"}}) == (
        False, "dual control needs 2 independent approvals, 1 recorded")
    monkeypatch.setattr(ex05, "APPROVERS", APPROVERS | {"svc-exec-01"})  # an executor who is also a reviewer
    by_executor = ToolCall(intent_id="j", requested_by="agent-07", executor="svc-exec-01", order=big)
    assert authorize(by_executor, {"j": {"svc-exec-01", "reviewer-05"}}) == (
        False, "dual control needs 2 independent approvals, 1 recorded")


def test_the_scenario_engine_order_meets_the_shield(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    original = DistributionalRiskShield.evaluate

    def spy(self: DistributionalRiskShield, *args: object, **kwargs: object) -> object:
        calls.append(args[0].symbol)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(DistributionalRiskShield, "evaluate", spy)
    retry_comparison()
    assert len(calls) == 5  # the engine order, two compensations, and the same two on the rerun


def test_uncredentialed_executor_is_rejected() -> None:
    call = ToolCall(intent_id="i", requested_by="agent-07", executor="agent-07", order=ORDER)
    assert authorize(call, {}) == (False, "agent-07 is not a credentialed executor")


def test_missing_approval_record_fails_closed() -> None:
    call = ToolCall(intent_id="i", requested_by="agent-07", executor="svc-exec-01", order=ORDER)
    venue = Venue(lost_acks=0)
    assert execute_tool_call(call, None, venue, SimClock()) == ("reject: AttributeError", [])
    assert venue.fills() == []


def test_engine_fails_closed() -> None:
    exhausted = Venue(lost_acks=MAX_ATTEMPTS + 1)
    response, attempts = engine_submit(exhausted, ORDER, "intent-x", "svc-exec-01", SimClock())
    assert response == "escalate" and len(attempts) == MAX_ATTEMPTS
    assert len(exhausted.fills()) == 1  # retried under one key, never resubmitted under a new one
    broken = Venue(lost_acks=0)
    broken.db.close()
    response, attempts = engine_submit(broken, ORDER, "intent-y", "svc-exec-01", SimClock())
    assert response == "escalate" and attempts == [(0.0, "ProgrammingError")]


def test_deterministic() -> None:
    assert retry_comparison() == retry_comparison()
