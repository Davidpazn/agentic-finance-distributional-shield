"""ex08: AAT fields, tamper and splice evidence, anchored truncation, real erasure, export, integrity with replay."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_spine import core_policy, make_base_portfolio
from chapters.ch13_model_risk_sr26._canonical import sha256_hex
from chapters.ch13_model_risk_sr26.ex08_aat_ledger import (
    GENESIS,
    AATRecord,
    Ledger,
    build_ledger,
    export_jsonl,
    verify_chain,
    verify_payloads,
)
from experiments.execution_spine import SpineResult, build_packet, replay_b3, run_experiment


@pytest.fixture(scope="module")
def result() -> SpineResult:
    return run_experiment()


@pytest.fixture()
def ledger(result: SpineResult) -> Ledger:
    return build_ledger(result)


def test_records_carry_the_fields_the_text_names(ledger: Ledger) -> None:
    named = {"agent_id", "agent_version", "policy_version", "input_hash", "output_hash", "human_reviewer",
             "tool_call_refs", "context_refs", "model_call_refs", "model_identifier"}
    assert named <= set(AATRecord.model_fields)
    first = ledger.records[0]
    assert (first.agent_id, first.model_identifier) == ("agent-exec-01", "vendor-llm-a@2026-03")
    assert first.policy_version.startswith("Core teaching policy@")


def test_envelope_is_ascii_so_spine_json_is_rfc8785(ledger: Ledger) -> None:
    data = ledger.records[0].model_dump()
    with pytest.raises(ValidationError):
        AATRecord(**{**data, "agent_id": "agent-é"})
    with pytest.raises(ValidationError):
        AATRecord(**{**data, "context_refs": ["state:é"]})


def test_chain_verifies_from_a_genesis_of_64_zeros_against_its_anchor(ledger: Ledger) -> None:
    assert ledger.records[0].prev_hash == GENESIS
    assert verify_chain(ledger.records, ledger.head()) == (True, None, "8 records verified")


def test_tampering_is_caught_at_its_index(ledger: Ledger) -> None:
    records, anchor = ledger.records, ledger.head()
    flipped = records[5].model_copy(update={"decision": "allow"})
    assert verify_chain(records[:5] + [flipped] + records[6:], anchor) == (
        False, 5, "row_hash does not match the record")
    rehashed = flipped.model_copy(update={"row_hash": sha256_hex(flipped.model_dump(exclude={"row_hash", "signature"}))})
    assert verify_chain(records[:5] + [rehashed] + records[6:], anchor) == (False, 5, "signature invalid")
    assert verify_chain(records[:3] + records[4:], anchor) == (False, 3, "sequence gap")


def test_a_validly_signed_record_from_another_ledger_breaks_the_link(result: SpineResult, ledger: Ledger) -> None:
    other = build_ledger(result, salt_seed=99)
    spliced = ledger.records[:5] + [other.records[5]] + ledger.records[6:]
    assert verify_chain(spliced, ledger.head()) == (False, 5, "prev_hash does not link")


def test_truncation_empty_and_substitution_are_caught_only_by_the_anchor(result: SpineResult, ledger: Ledger) -> None:
    anchor = ledger.head()
    for keep in (7, 4, 1):
        assert verify_chain(ledger.records[:keep], anchor)[2].startswith("head does not match the anchor")
    assert verify_chain([], anchor) == (False, 0, "empty ledger")
    substitute = build_ledger(result, salt_seed=99)
    assert verify_chain(substitute.records, substitute.head())[0]
    assert verify_chain(substitute.records, anchor)[2].startswith("head does not match the anchor")


def test_wrong_key_or_malformed_record_fails_closed(ledger: Ledger) -> None:
    assert verify_chain(ledger.records, ledger.head(), key=b"another-key") == (False, 0, "signature invalid")
    ok, index, reason = verify_chain(ledger.records[:2] + [None], ledger.head())  # type: ignore[list-item]
    assert (ok, index) == (False, 2) and reason.startswith("AttributeError")


def test_erasure_removes_both_payloads_and_keeps_the_chain_valid(ledger: Ledger) -> None:
    target = ledger.records[0]
    tombstone = ledger.erase(target.record_id, requested_by="privacy-officer-01")
    assert target.input_hash not in ledger.payloads and target.output_hash not in ledger.payloads
    assert tombstone.tombstone_for == target.record_id and tombstone.seq == 8
    assert verify_chain(ledger.records, ledger.head()) == (True, None, "9 records verified")
    assert verify_payloads(ledger) == {"erased (tombstoned)": 2, "match": 16}
    assert all(ref.endswith(target.input_hash[:16]) for ref in target.model_call_refs + target.tool_call_refs)


def test_erasing_twice_raises_without_appending(ledger: Ledger) -> None:
    target = ledger.records[0].record_id
    ledger.erase(target, requested_by="privacy-officer-01")
    with pytest.raises(KeyError):
        ledger.erase(target, requested_by="privacy-officer-01")
    assert len(ledger.records) == 9


def test_erasing_an_unknown_record_raises_without_appending(ledger: Ledger) -> None:
    with pytest.raises(KeyError):
        ledger.erase("aat-000000000000", requested_by="privacy-officer-01")
    assert len(ledger.records) == 8


def test_payload_deleted_without_tombstone_is_missing(ledger: Ledger) -> None:
    del ledger.payloads[ledger.records[2].output_hash]
    assert verify_payloads(ledger) == {"match": 15, "missing": 1}


def test_tombstone_without_deletion_is_pending(ledger: Ledger) -> None:
    target = ledger.records[0]
    saved = {d: ledger.payloads[d] for d in (target.input_hash, target.output_hash)}
    ledger.erase(target.record_id, requested_by="privacy-officer-01")
    ledger.payloads.update(saved)
    assert verify_payloads(ledger) == {"erasure pending": 2, "match": 16}


def test_altered_stored_payload_is_detected(ledger: Ledger) -> None:
    digest = ledger.records[5].output_hash
    salt, payload = ledger.payloads[digest]
    ledger.payloads[digest] = (salt, {**payload, "status": "allow"})
    assert verify_payloads(ledger) == {"match": 15, "altered": 1}


def test_jsonl_export_round_trips_and_verifies(ledger: Ledger) -> None:
    lines = export_jsonl(ledger.records).splitlines()
    assert len(lines) == 8
    assert verify_chain([AATRecord.model_validate_json(line) for line in lines], ledger.head())[0]


def test_integrity_and_replay_together(result: SpineResult, ledger: Ledger) -> None:
    assert verify_chain(ledger.records, ledger.head())[0]
    assert replay_b3(build_packet(), result.outcomes["B3"], core_policy(), result.seed, result.n_sims,
                     make_base_portfolio()) == (4, 4)


def test_ledger_is_deterministic(result: SpineResult, ledger: Ledger) -> None:
    assert export_jsonl(build_ledger(result).records) == export_jsonl(ledger.records)
