"""ex08: AAT fields, tamper and splice evidence, anchored truncation, timestamps, the erasure gate, real erasure,
export, and replay from the ledger."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError

from agentic_spine import core_policy, make_base_portfolio
from chapters.ch13_model_risk_sr26._canonical import sha256_hex
from chapters.ch13_model_risk_sr26.ex05_three_file_governance import companion_package
from chapters.ch13_model_risk_sr26.ex08_aat_ledger import (
    DEMO_START,
    GENESIS,
    AATRecord,
    Approval,
    DemoClock,
    ErasureRequest,
    Ledger,
    approve,
    authorize_erasure,
    build_ledger,
    export_jsonl,
    replay_from_ledger,
    retention_ends,
    verify_chain,
    verify_payloads,
)
from experiments.execution_spine import SpineResult, build_packet, replay_b3, run_experiment

RETENTION = companion_package().agent_control_file.audit.retention_period
TWO = ("privacy-officer-02", "compliance-officer-01")


@pytest.fixture(scope="module")
def result() -> SpineResult:
    return run_experiment()


@pytest.fixture()
def ledger(result: SpineResult) -> Ledger:
    return build_ledger(result)


def request_for(record: AATRecord, requested_by: str = "privacy-officer-01") -> ErasureRequest:
    return ErasureRequest(record_id=record.record_id, row_hash=record.row_hash, ground="17(1)(a)",
                          request_ref="dsr-0001", requested_by=requested_by)


def past_retention(ledger: Ledger, record: AATRecord) -> None:
    clock = ledger.clock
    assert isinstance(clock, DemoClock)
    clock.move_to(retention_ends(record.recorded_at, RETENTION) + timedelta(days=1))


def refused_without_erasing(ledger: Ledger, request: ErasureRequest, approvals: list[Approval]) -> str:
    """Erase, expect a chained refusal, and check that nothing was deleted; return the reason."""
    target, before = ledger.find(request.record_id), len(ledger.records)
    assert target is not None
    status, reason, record = ledger.erase(request, approvals)
    assert status == "reject" and record.decision == "erasure_refused" and record.tombstone_for is None
    assert (record.agent_id, record.policy_version) == ("erasure-gate", "retention 7y")
    assert len(ledger.records) == before + 1
    assert record.context_refs == [f"record:{target.record_id}", f"requested-by:{request.requested_by}"]
    assert target.input_hash in ledger.payloads and target.output_hash in ledger.payloads
    assert verify_chain(ledger.records, ledger.head())[0]
    return reason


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


def test_every_record_hashes_its_timestamp(ledger: Ledger) -> None:
    records, anchor = ledger.records, ledger.head()
    assert [r.recorded_at for r in records[:2]] == ["2026-06-02T09:00:00Z", "2026-06-02T09:01:00Z"]
    assert all(a.recorded_at < b.recorded_at for a, b in zip(records, records[1:]))
    for at in range(len(records)):  # moving any record's time back, retention with it, breaks the chain there
        backdated = records[at].model_copy(update={"recorded_at": "2019-06-02T09:00:00Z"})
        assert verify_chain(records[:at] + [backdated] + records[at + 1:], anchor) == (
            False, at, "row_hash does not match the record")
    data = records[0].model_dump()
    for stamp in ("2026-6-2T09:00:00Z", "2026-02-30T09:00:00Z", "2026-06-02 09:00:00", "2026-06-02T09:00:00+02:00"):
        with pytest.raises(ValidationError):
            AATRecord(**{**data, "recorded_at": stamp})


def test_a_signed_record_dated_before_its_predecessor_fails(ledger: Ledger) -> None:
    last = ledger.records[-1]
    fields = last.model_dump(exclude={"seq", "record_id", "recorded_at", "prev_hash", "row_hash", "signature"})
    ledger.append(at=DEMO_START - timedelta(days=1), **fields)  # the producer's own key, an earlier clock
    assert verify_chain(ledger.records, ledger.head()) == (False, 8, "timestamp earlier than the record before")


def test_retention_ends_on_the_calendar() -> None:
    assert RETENTION == "7y"
    assert retention_ends("2026-06-02T09:00:00Z", "7y") == datetime(2033, 6, 2, 9, 0, tzinfo=timezone.utc)
    assert retention_ends("2026-08-31T09:00:00Z", "6m") == datetime(2027, 2, 28, 9, 0, tzinfo=timezone.utc)
    assert retention_ends("2028-02-29T09:00:00Z", "1y") == datetime(2029, 2, 28, 9, 0, tzinfo=timezone.utc)
    assert retention_ends("2026-05-31T09:00:00Z", "7y") == datetime(2033, 5, 31, 9, 0, tzinfo=timezone.utc)
    assert retention_ends("2026-01-31T09:00:00Z", "1m") == datetime(2026, 2, 28, 9, 0, tzinfo=timezone.utc)
    assert retention_ends("2026-03-31T09:00:00Z", "6m") == datetime(2026, 9, 30, 9, 0, tzinfo=timezone.utc)
    assert retention_ends("2026-07-31T09:00:00Z", "18m") == datetime(2028, 1, 31, 9, 0, tzinfo=timezone.utc)
    for period in ("7 years", "0y", "7d", "-1y", "", "७y"):
        with pytest.raises(ValueError):
            retention_ends("2026-06-02T09:00:00Z", period)
    with pytest.raises(ValueError):
        Ledger(retention_period="seven years")  # no ledger without a readable retention period


def test_the_retention_period_is_the_ledgers_not_the_callers(ledger: Ledger) -> None:
    assert ledger.retention_period == RETENTION
    with pytest.raises(AttributeError):
        ledger.retention_period = "6m"  # type: ignore[misc]
    asked = request_for(ledger.records[0])
    with pytest.raises(TypeError):
        ledger.erase(asked, approve(asked, *TWO), "6m")  # type: ignore[call-arg]
    ledger.clock.move_to(datetime(2027, 1, 1, tzinfo=timezone.utc))  # type: ignore[attr-defined]
    assert refused_without_erasing(ledger, asked, approve(asked, *TWO)) == "inside retention until 2033-06-02"


def test_an_agent_is_refused_as_requester_before_retention_is_read(ledger: Ledger) -> None:
    target = ledger.records[0]
    asked = request_for(target, requested_by=target.agent_id)
    assert refused_without_erasing(ledger, asked, approve(asked, *TWO)) == "agent-exec-01 may not request an erasure"


def test_retention_ends_at_the_minute_it_names(ledger: Ledger) -> None:
    target = ledger.records[0]
    asked = request_for(target)
    ledger.clock.move_to(datetime(2033, 6, 2, 8, 59, tzinfo=timezone.utc))  # type: ignore[attr-defined]
    assert refused_without_erasing(ledger, asked, approve(asked, *TWO)) == "inside retention until 2033-06-02"
    assert ledger.erase(asked, approve(asked, *TWO))[0] == "allow"  # the clock now reads 09:00, the end itself


def test_an_agent_or_unknown_identity_may_not_request(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    for requester in (target.agent_id, "privacy-officer-99", "compliance-officer-01"):
        asked = request_for(target, requested_by=requester)
        assert refused_without_erasing(ledger, asked, approve(asked, *TWO)) == f"{requester} may not request an erasure"


def test_inside_retention_or_under_a_legal_hold_is_refused(ledger: Ledger) -> None:
    target = ledger.records[0]
    asked = request_for(target)
    assert refused_without_erasing(ledger, asked, approve(asked, *TWO)) == "inside retention until 2033-06-02"
    ledger.clock.move_to(datetime(2033, 6, 2, 8, 59, tzinfo=timezone.utc))  # type: ignore[attr-defined]
    assert refused_without_erasing(ledger, asked, approve(asked, *TWO)) == "inside retention until 2033-06-02"
    ledger.legal_holds.add(target.record_id)
    ledger.clock.move_to(datetime(2040, 1, 1, tzinfo=timezone.utc))  # type: ignore[attr-defined]
    assert refused_without_erasing(ledger, asked, approve(asked, *TWO)) == "under legal hold"


@pytest.mark.parametrize("approvers, reason", [
    (("privacy-officer-01", "compliance-officer-01"), "the requester approved their own request"),
    (("compliance-officer-01", "compliance-officer-01"), "needs two distinct entitled approvers"),
    (("compliance-officer-01",), "needs two distinct entitled approvers"),
    ((), "needs two distinct entitled approvers"),
    (("compliance-officer-01", "agent-exec-01"), "needs two distinct entitled approvers"),
    (("compliance-officer-01", "privacy-officer-02", "compliance-officer-01"), "needs two distinct entitled approvers"),
])
def test_approvals_need_two_distinct_entitled_humans_other_than_the_requester(
        ledger: Ledger, approvers: tuple[str, ...], reason: str) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    asked = request_for(target)
    assert refused_without_erasing(ledger, asked, approve(asked, *approvers)) == reason


def test_approvals_bind_to_the_request_they_approved(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    asked = request_for(target)
    for changed in ({"ground": "17(1)(d)"}, {"request_ref": "dsr-0002"}, {"requested_by": "privacy-officer-02"}):
        other = asked.model_copy(update=changed)
        assert refused_without_erasing(ledger, asked, approve(other, *TWO)) == "an approval names another request"
    approved_elsewhere = request_for(ledger.records[1])
    assert refused_without_erasing(ledger, asked, approve(approved_elsewhere, *TWO)) == (
        "an approval names another request")
    other = ErasureRequest(**{**asked.model_dump(), "ground": "17(1)(d)"})
    for mixed in ([*approve(asked, TWO[0]), *approve(other, TWO[1])], [*approve(other, TWO[0]), *approve(asked, TWO[1])]):
        assert refused_without_erasing(ledger, asked, mixed) == "an approval names another request"


def test_approvals_are_read_once_whatever_their_container(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    asked = request_for(target)
    other = ErasureRequest(**{**asked.model_dump(), "ground": "17(1)(d)"})
    assert refused_without_erasing(ledger, asked, iter(approve(other, *TWO))) == "an approval names another request"
    status, _, tombstone = ledger.erase(asked, (a for a in approve(asked, *TWO)))
    assert status == "allow" and tombstone.human_reviewer == "privacy-officer-02,compliance-officer-01"
    assert len(ledger.payloads[tombstone.input_hash][1]["approvals"]) == 2


def test_the_request_must_name_an_erasable_record_by_its_row_hash(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    wrong = request_for(target).model_copy(update={"row_hash": ledger.records[1].row_hash})
    assert refused_without_erasing(ledger, wrong, approve(wrong, *TWO)) == (
        "the request does not name an erasable record by its row hash")
    refusal = ledger.records[-1]
    asked = request_for(refusal)
    assert refused_without_erasing(ledger, asked, approve(asked, *TWO)) == (
        "the request does not name an erasable record by its row hash")
    with pytest.raises(KeyError):
        ledger.erase(request_for(target).model_copy(update={"record_id": "aat-000000000000"}), [])
    assert len(ledger.records) == 10


def test_request_contents_are_validated() -> None:
    good = {"record_id": "aat-1", "row_hash": "a" * 64, "ground": "17(1)(a)", "request_ref": "dsr-0001",
            "requested_by": "privacy-officer-01"}
    assert ErasureRequest(**good).digest() == sha256_hex(good)
    for bad in ({"ground": "17(3)(b)"}, {"row_hash": "A" * 64}, {"request_ref": "Jane Doe"}, {"requested_by": "Jane Doe"},
                {"extra": "x"}):  # a name would reach the chain in plain text, in a record that is never erased
        with pytest.raises(ValidationError):
            ErasureRequest(**{**good, **bad})
    with pytest.raises(ValidationError):
        Approval(approver="compliance-officer-01", request_hash="not-a-hash")


def test_the_gate_fails_closed(result: SpineResult, ledger: Ledger) -> None:
    target = ledger.records[0]
    asked = request_for(target)
    late = datetime(2040, 1, 1, tzinfo=timezone.utc)
    assert authorize_erasure(ledger, asked, approve(asked, *TWO), late)[0] == "allow"  # the control case
    status, reason = authorize_erasure(ledger, asked, approve(asked, *TWO), datetime(2040, 1, 1))
    assert status == "reject" and reason.startswith("TypeError")  # a time without a time zone
    status, reason = authorize_erasure(ledger, asked, [None], late)  # type: ignore[list-item]
    assert status == "reject" and reason.startswith("ValidationError")
    forged = asked.model_copy(update={"ground": "17(3)(b) legal claims", "request_ref": "Jane Doe, 12 Main St"})
    status, reason = authorize_erasure(ledger, forged, approve(forged, *TWO), late)
    assert status == "reject" and reason.startswith("ValidationError")  # model_copy skipped validation; the gate does not
    renamed = approve(asked, TWO[0])[0].model_copy(update={"approver": "Jane Doe"})
    assert authorize_erasure(ledger, asked, [renamed, *approve(asked, TWO[1])], late)[1].startswith("ValidationError")
    for request, approvals in ((asked, [None]), (forged, approve(forged, *TWO))):
        with pytest.raises(ValidationError):  # erase validates first, so nothing is written
            ledger.erase(request, approvals)  # type: ignore[arg-type]
    assert len(ledger.records) == 8 and len(ledger.payloads) == 16 and target.input_hash in ledger.payloads
    with pytest.raises(ValueError):
        build_ledger(result, clock=DemoClock(start=datetime(2026, 6, 2, 9, 0)))  # a clock without a time zone
    ledger.clock = lambda: datetime(2040, 1, 1)  # erase meets a clock without a time zone
    with pytest.raises(ValueError):
        ledger.erase(asked, approve(asked, *TWO))
    assert len(ledger.records) == 8 and len(ledger.payloads) == 16


def test_the_gate_verifies_the_chain_before_it_decides(ledger: Ledger) -> None:
    target = ledger.records[0]
    asked = request_for(target)
    ledger.records[0] = target.model_copy(update={"recorded_at": "2019-06-01T09:00:00Z"})  # retention looks ended
    status, reason, _ = ledger.erase(asked, approve(asked, *TWO))
    assert (status, reason) == ("reject", "the ledger does not verify at record 0: row_hash does not match the record")
    assert target.input_hash in ledger.payloads and target.output_hash in ledger.payloads


def test_a_record_appended_with_an_earlier_time_is_not_erased(ledger: Ledger) -> None:
    fields = ledger.records[0].model_dump(exclude={"seq", "record_id", "recorded_at", "prev_hash", "row_hash",
                                                   "signature", "input_hash", "output_hash"})
    late = ledger.append(at=datetime(2019, 1, 1, tzinfo=timezone.utc), input_hash=ledger.commit({"case": "x"}),
                         output_hash=ledger.commit({"status": "allow"}), **fields)
    asked = request_for(late)
    status, reason, _ = ledger.erase(asked, approve(asked, *TWO))
    assert (status, reason) == ("reject", "the ledger does not verify at record 8: timestamp earlier than the record before")
    assert late.input_hash in ledger.payloads


def test_the_demo_clock_runs_forward_in_utc(result: SpineResult) -> None:
    clock = DemoClock()
    clock.move_to(datetime(2027, 1, 1, tzinfo=timezone.utc))
    with pytest.raises(ValueError):
        clock.move_to(datetime(2026, 1, 1, tzinfo=timezone.utc))
    madrid = DemoClock(start=datetime(2026, 6, 2, 11, 0, tzinfo=timezone(timedelta(hours=2))))
    assert build_ledger(result, clock=madrid).records[0].recorded_at == "2026-06-02T09:00:00Z"


def test_dual_approved_erasure_after_retention_removes_both_payloads(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    asked = request_for(target)
    approvals = approve(asked, *TWO)
    status, reason, tombstone = ledger.erase(asked, approvals)
    assert (status, reason) == ("allow", "approved by privacy-officer-02, compliance-officer-01")
    assert target.input_hash not in ledger.payloads and target.output_hash not in ledger.payloads
    assert (tombstone.decision, tombstone.tombstone_for, tombstone.seq) == ("tombstone", target.record_id, 8)
    assert tombstone.human_reviewer == "privacy-officer-02,compliance-officer-01"
    assert tombstone.recorded_at == "2033-06-03T09:00:00Z"
    _, evidence = ledger.payloads[tombstone.input_hash]
    assert evidence == {"erasure_request": asked.model_dump(), "approvals": [a.model_dump() for a in approvals]}
    assert ledger.payloads[tombstone.output_hash][1] == {"status": status, "reason": reason, "retention_period": "7y"}
    assert (tombstone.agent_id, tombstone.policy_version) == ("erasure-gate", "retention 7y")
    assert tombstone.context_refs == [f"record:{target.record_id}", "requested-by:privacy-officer-01"]
    assert verify_chain(ledger.records, ledger.head()) == (True, None, "9 records verified")
    assert verify_payloads(ledger) == {"erased (tombstoned)": 2, "match": 16}
    assert all(ref.endswith(target.input_hash[:16]) for ref in target.model_call_refs + target.tool_call_refs)


def test_erasing_twice_is_refused_and_chained(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    asked = request_for(target)
    assert ledger.erase(asked, approve(asked, *TWO))[0] == "allow"
    status, reason, record = ledger.erase(asked, approve(asked, *TWO))
    assert (status, reason, record.decision) == ("reject", "payloads already erased or never stored", "erasure_refused")
    assert len(ledger.records) == 10 and verify_chain(ledger.records, ledger.head())[0]


def test_payload_deleted_without_tombstone_is_missing(ledger: Ledger) -> None:
    del ledger.payloads[ledger.records[2].output_hash]
    assert verify_payloads(ledger) == {"match": 15, "missing": 1}


def test_tombstone_without_deletion_is_pending(ledger: Ledger) -> None:
    target = ledger.records[0]
    saved = {d: ledger.payloads[d] for d in (target.input_hash, target.output_hash)}
    past_retention(ledger, target)
    asked = request_for(target)
    ledger.erase(asked, approve(asked, *TWO))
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
    assert replay_from_ledger(ledger, result) == (4, 4, [])


def test_an_erased_decision_no_longer_replays_from_the_ledger(result: SpineResult, ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    asked = request_for(target)
    ledger.erase(asked, approve(asked, *TWO))
    assert replay_from_ledger(ledger, result) == (3, 4, [target.record_id])
    assert verify_chain(ledger.records, ledger.head())[0]


def test_an_altered_input_is_not_replayed(result: SpineResult, ledger: Ledger) -> None:
    record = ledger.records[1]
    salt, raw = ledger.payloads[record.input_hash]
    ledger.payloads[record.input_hash] = (salt, {**raw, "notional_value": 900_000.0})
    assert replay_from_ledger(ledger, result) == (3, 4, [record.record_id])


def test_ledger_is_deterministic(result: SpineResult, ledger: Ledger) -> None:
    assert export_jsonl(build_ledger(result).records) == export_jsonl(ledger.records)
