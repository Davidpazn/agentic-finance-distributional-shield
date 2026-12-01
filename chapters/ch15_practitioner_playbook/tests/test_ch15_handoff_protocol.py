"""Tests for ex02: the delegation contract, the handoff packet, timeouts and the confidence gate."""
from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from agentic_spine import DistributionalRiskShield, ProposedAction, make_base_portfolio
from chapters.ch15_practitioner_playbook._hashing import canonical_hash
from chapters.ch15_practitioner_playbook.ex02_handoff_protocol import (
    CONSERVATIVE_TRADE,
    DEMO_CONTRACT,
    ESCALATED_TRADE,
    PM_OVERRIDE_POLICY,
    DelegationContract,
    HandoffPacket,
    TimeSensitivity,
    build_packet,
    check_delegated_action,
    confidence_gate,
    demo,
    missing_fields,
    resolve,
)

TABLE_FIELDS = ["decision_requested", "agent_proposal", "business_rationale", "constraint_status",
                "uncertainty_and_conflicts", "rejected_alternatives", "time_sensitivity", "audit_link"]


@pytest.fixture(scope="module")
def setup() -> tuple:
    portfolio = make_base_portfolio()
    shield = DistributionalRiskShield(PM_OVERRIDE_POLICY, 25_000, random_seed=7)
    decision = shield.evaluate(ESCALATED_TRADE, portfolio)
    return portfolio, shield, decision


def packet_with(setup: tuple, default: str, conservative: ProposedAction = CONSERVATIVE_TRADE) -> HandoffPacket:
    portfolio, _shield, decision = setup
    timing = TimeSensitivity(deadline_step=4, default=default, conservative_action=conservative)
    return build_packet(ESCALATED_TRADE, decision, portfolio, timing, ["smaller size"], "policy_violation")


def test_contract_is_the_six_tuple_and_packet_has_the_eight_table_fields() -> None:
    assert len(DelegationContract.model_fields) == 6
    assert list(HandoffPacket.model_fields)[:8] == TABLE_FIELDS


def test_contract_bounds_actions_observations_and_duration() -> None:
    assert check_delegated_action(DEMO_CONTRACT, "propose_trade", ["positions"], 3, set()).status == "allow"
    assert check_delegated_action(DEMO_CONTRACT, "send_client_email", [], 3, set()).route == "outside_A_perm"
    assert check_delegated_action(DEMO_CONTRACT, "draft_note", ["client_records"], 3, set()).route == "outside_I_obs"
    assert check_delegated_action(DEMO_CONTRACT, "draft_note", [], 20, set()).reason == "terminated by time_limit"
    revoked = check_delegated_action(DEMO_CONTRACT, "draft_note", [], 3, {"explicit_revocation"})
    assert revoked.reason == "terminated by explicit_revocation"
    narrow = DEMO_CONTRACT.model_copy(update={"tau": ["time_limit"]})
    assert check_delegated_action(narrow, "draft_note", [], 3, {"state_change"}).status == "allow"


def test_the_shield_escalates_and_a_proceed_default_needs_a_preset_action(setup: tuple) -> None:
    assert setup[2].status == "escalate"
    with pytest.raises(ValidationError):
        TimeSensitivity(deadline_step=4, default="proceed")


def test_timeout_applies_the_default_and_proceed_goes_back_through_the_shield(setup: tuple) -> None:
    portfolio, shield, _ = setup
    proceed = packet_with(setup, "proceed")
    assert resolve(proceed, None, 3, shield, portfolio).route == "awaiting_human"
    assert resolve(proceed, None, 4, shield, portfolio).status == "allow"
    blocked = packet_with(setup, "proceed", CONSERVATIVE_TRADE.model_copy(update={"symbol": "GME"}))
    assert resolve(blocked, None, 4, shield, portfolio).status == "reject"
    assert resolve(packet_with(setup, "abort"), "approve", 5, shield, portfolio).route == "timeout_abort"
    assert resolve(packet_with(setup, "escalate"), None, 4, shield, portfolio).status == "escalate"


def test_reviewer_responses(setup: tuple) -> None:
    portfolio, shield, _ = setup
    packet = packet_with(setup, "abort")
    assert resolve(packet, "approve", 1, shield, portfolio).status == "allow"
    assert resolve(packet, "reject", 1, shield, portfolio).status == "reject"
    assert resolve(packet, "modify", 1, shield, portfolio, modified=CONSERVATIVE_TRADE).status == "allow"


def test_nobody_can_approve_a_reject(setup: tuple) -> None:
    portfolio, shield, _ = setup
    restricted = ESCALATED_TRADE.model_copy(update={"symbol": "GME"})
    decision = shield.evaluate(restricted, portfolio)
    assert decision.status == "reject"
    timing = TimeSensitivity(deadline_step=4, default="abort")
    packet = build_packet(restricted, decision, portfolio, timing, ["none"], "policy_violation")
    assert resolve(packet, "approve", 1, shield, portfolio).status == "reject"
    escalated = packet_with(setup, "abort")
    assert resolve(escalated, "modify", 1, shield, portfolio, modified=restricted).status == "reject"
    assert resolve(escalated, "modify", 1, shield, portfolio, modified=ESCALATED_TRADE).status == "allow"


def test_incomplete_packets_and_unoffered_responses_fail_closed(setup: tuple) -> None:
    portfolio, shield, _ = setup
    packet = packet_with(setup, "abort")
    assert missing_fields(packet) == []
    gutted = packet.model_copy(update={"audit_link": None, "deferral_reason": None})
    result = resolve(gutted, "approve", 1, shield, portfolio)
    assert (result.status, result.reason) == ("reject", "missing audit_link, deferral_reason")
    assert resolve(packet, "execute_anyway", 1, shield, portfolio).route == "invalid_response"
    assert resolve(packet, "modify", 1, shield, portfolio).status == "reject"


def test_gate_uses_the_composed_pipeline_confidence() -> None:
    assert math.isclose(0.95 ** 3, 0.857375)
    assert confidence_gate("conditionally_reversible_write", [0.95]).status == "allow"
    assert confidence_gate("conditionally_reversible_write", [0.95, 0.95, 0.95]).status == "escalate"
    assert confidence_gate("reversible_write", [0.95, 0.95, 0.95]).status == "allow"
    assert confidence_gate("irreversible_write", [1.0]).status == "escalate"


def test_uncalibrated_scores_fail_closed() -> None:
    for scores in ([], [0.9, float("nan")], [1.2]):
        assert confidence_gate("read_only", scores).route == "invalid_scores"


def test_deterministic() -> None:
    first, second = demo(), demo()
    assert first["packet"] == second["packet"]
    # The link is the content hash of the decision, never its random audit_id. Its exact value is not pinned:
    # the risk report it hashes can differ in the last floating-point bits between BLAS builds.
    decision = DistributionalRiskShield(PM_OVERRIDE_POLICY, 25_000, random_seed=7).evaluate(
        ESCALATED_TRADE, make_base_portfolio())
    assert decision.audit_id != first["packet"].audit_link
    evidence = decision.model_dump(mode="json", exclude={"audit_id"})
    assert first["packet"].audit_link == "audit-" + canonical_hash(evidence, 16)


def test_a_human_may_approve_an_escalation_even_after_raising_the_size(setup: tuple) -> None:
    portfolio, shield, _ = setup
    larger = ESCALATED_TRADE.model_copy(update={"notional_value": 850_000.0})
    assert shield.evaluate(larger, portfolio).status == "escalate"
    result = resolve(packet_with(setup, "abort"), "modify", 1, shield, portfolio, modified=larger)
    assert (result.status, result.route) == ("allow", "human_modified")
