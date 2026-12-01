"""Tests for ex07: replay-complete records, replay determinism and the refusals."""
from __future__ import annotations

from chapters.ch15_practitioner_playbook.ex07_replay_audit import (
    DEFINITION_FIELDS,
    DEMO_DOCUMENTS,
    MockSamplingLLM,
    Store,
    decide,
    demo,
    make_stores,
    missing_definition_fields,
    replay_decision,
    verify_replay,
)

PRINTED_ITEMS = ["observation identifiers", "retrieval identifiers", "tool schemas and versions", "model identifier",
                 "prompt template identifier", "realized model output", "deterministic code hash",
                 "random seeds used outside the model", "shield state", "shield decision", "executed action",
                 "post-action state update"]


def test_definition_items_as_printed_and_records_are_complete() -> None:
    assert list(DEFINITION_FIELDS) == PRINTED_ITEMS
    for record in demo()["records"]:
        assert missing_definition_fields(record) == []


def test_printed_listing_returns_its_keys_in_order() -> None:
    stores = make_stores()
    record = decide("rq-1", DEMO_DOCUMENTS, MockSamplingLLM(), stores)
    out = replay_decision(record.decision_id, **stores)
    assert list(out) == ["input", "context", "state", "proposal", "schema_result", "shield_result", "final_action",
                         "tool_response", "human_decision"]
    assert out["context"] == DEMO_DOCUMENTS and out["schema_result"] == "valid"


def test_replay_from_the_log_reproduces_action_and_post_state() -> None:
    replays = demo()["replays"]
    outcomes = list(replays.values())
    assert outcomes[0] == outcomes[1] == "reproduced"
    records = demo()["records"]
    assert records[0].final_action["action"] == "execute" and records[1].final_action == {"action": "none"}
    assert records[0].post_action_state_hash != records[1].post_action_state_hash  # only the allowed trade moved state


def test_regenerating_the_model_output_breaks_replay() -> None:
    stores, llm = make_stores(), MockSamplingLLM()
    record = decide("rq-1", DEMO_DOCUMENTS, llm, stores)
    assert verify_replay(record.decision_id, stores, llm) == "diverged"
    assert verify_replay(record.decision_id, stores) == "reproduced"


def test_incomplete_or_foreign_records_are_refused() -> None:
    outcomes = list(demo()["replays"].values())
    assert outcomes[3] == "refused: missing realized model output"
    assert outcomes[4] == "refused: shield code differs from the logged code hash"
    stores = make_stores()
    record = decide("rq-1", DEMO_DOCUMENTS, MockSamplingLLM(), stores)
    gutted = record.model_copy(update={"seeds": None, "shield_decision": None})
    stores["audit_log"] = Store({record.decision_id: gutted})
    expected = "refused: missing random seeds used outside the model, shield decision"
    assert verify_replay(record.decision_id, stores) == expected


def test_unparseable_model_output_fails_closed_and_still_replays() -> None:
    class Garbled(MockSamplingLLM):
        def propose(self, context: list[str]) -> str:
            return "BUY a lot of AAPL right now"

    stores = make_stores()
    record = decide("rq-1", DEMO_DOCUMENTS, Garbled(), stores)
    assert record.shield_decision["status"] == "reject" and record.final_action == {"action": "none"}
    assert verify_replay(record.decision_id, stores) == "reproduced"


def test_a_forged_model_output_is_detected() -> None:
    stores = make_stores()
    record = decide("rq-1", DEMO_DOCUMENTS, MockSamplingLLM(), stores)
    output = record.realized_model_output.replace("150000", "900000")
    forged = record.model_copy(update={"realized_model_output": output})
    stores["audit_log"][record.decision_id] = forged
    assert verify_replay(record.decision_id, stores) == "diverged"


def test_deterministic() -> None:
    first, second = demo(), demo()
    assert [r.decision_id for r in first["records"]] == [r.decision_id for r in second["records"]]
    assert first["records"] == second["records"] and first["replays"] == second["replays"]


def test_an_unknown_schema_version_is_invalid() -> None:
    stores = make_stores()
    record = decide("rq-1", DEMO_DOCUMENTS, MockSamplingLLM(), stores)
    stores["audit_log"][record.decision_id] = record.model_copy(update={"schema_version": "ProposedAction@v0"})
    out = replay_decision(record.decision_id, **stores)
    assert out["schema_result"] == "invalid (unknown schema version 'ProposedAction@v0')"
