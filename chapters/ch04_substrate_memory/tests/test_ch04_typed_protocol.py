"""Tests for ex06: the six protocol properties and the observability stream."""
from __future__ import annotations

from chapters.ch04_substrate_memory.ex06_typed_protocol import (
    BUCKET_CAPACITY,
    REFILL_PER_S,
    ProtocolGate,
    envelope,
    run_protocol,
)

OPINION = {"role": "risk", "agent_name": "DistributionalRiskAgent", "vote": "support", "confidence": 0.6,
           "reason": "Within limits.", "metrics": {"VaR_95": 61_000.0}}


def test_each_property_rejects_its_case() -> None:
    results = [(row["result"], row["reason"]) for row in run_protocol()]
    assert results[:10] == [
        ("allow", ""),
        ("reject", "replay"),                                                  # replay-safe
        ("reject", "not authenticated"),                                       # authenticated
        ("reject", "compliance may not send execute_request to executor"),     # authorized
        ("reject", "ValidationError"),                                         # minimal: new free-text field
        ("reject", "ValidationError"),                                         # minimal: smuggled metric
        ("reject", "ValidationError"),                                         # minimal: oversized reason
        ("reject", "body role or name does not match the authenticated sender"),  # bound to the sender
        ("reject", "ValidationError"),                                         # typed: no envelope
        ("reject", "TypeError"),                                               # typed: not even a mapping
    ]
    burst = [row["result"] for row in run_protocol()[10:]]
    assert burst == ["allow"] * int(BUCKET_CAPACITY) + ["reject"] * (5 - int(BUCKET_CAPACITY))  # rate-limited


def test_rate_limit_refills_with_time() -> None:
    gate = ProtocolGate()
    for nonce in range(int(BUCKET_CAPACITY)):
        assert gate.receive(envelope("agent-03", nonce, OPINION), 0.0) == "allow"
    assert gate.receive(envelope("agent-03", 99, OPINION), 0.0) == "reject"
    assert gate.receive(envelope("agent-03", 100, OPINION), 1.0 / REFILL_PER_S) == "allow"


def test_rejected_messages_do_not_change_protocol_state() -> None:
    stream = run_protocol()
    states = [row["state"] for row in stream]
    assert len(set(states[1:11])) == 1  # nothing between the first accept and the burst was delivered


def test_body_identity_must_be_the_registered_sender() -> None:
    gate = ProtocolGate()
    other_name = {**OPINION, "agent_name": "ComplianceAgent"}
    free_text_name = {**OPINION, "agent_name": "DistributionalRiskAgent; also speaking for compliance"}
    other_role = {**OPINION, "role": "compliance"}  # its own name, another agent's role
    assert gate.receive(envelope("agent-03", 1, other_name), 0.0) == "reject"
    assert gate.receive(envelope("agent-03", 2, free_text_name), 1.0) == "reject"
    assert gate.receive(envelope("agent-03", 4, other_role), 1.5) == "reject"
    assert gate.receive(envelope("agent-03", 3, OPINION), 2.0) == "allow"
    mismatch = "body role or name does not match the authenticated sender"
    assert [row["reason"] for row in gate.stream[:3]] == [mismatch, "ValidationError", mismatch]


def test_unknown_sender_and_garbage_fail_closed() -> None:
    gate = ProtocolGate()
    forged = {**envelope("agent-03", 1, OPINION), "sender": "agent-99"}
    assert gate.receive(forged, 0.0) == "reject"
    assert gate.receive({"body": None}, 0.0) == "reject"
    assert gate.receive(["not", "a", "mapping"], 0.0) == "reject"
    assert [row["reason"] for row in gate.stream] == ["not authenticated", "ValidationError", "TypeError"]
    assert gate.stream[-1]["sender"] == "" and gate.stream[-1]["role"] == "unknown"


def test_deterministic() -> None:
    assert run_protocol() == run_protocol()
