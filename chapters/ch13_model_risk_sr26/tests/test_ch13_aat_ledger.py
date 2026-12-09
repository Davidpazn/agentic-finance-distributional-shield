"""ex08: AAT fields, tamper and splice evidence, the outside anchor, timestamps, the erasure gate (assessment,
retention basis, holds, approvals), erasure and its completion, governance checks, incidents, behaviour under
failure, export, replay from the ledger alone, the notebook's section 08, and trusted time."""
from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import pytest
from pydantic import ValidationError

from agentic_spine import core_policy, make_base_portfolio
from chapters.ch13_model_risk_sr26 import ex08_aat_ledger as ex08
from chapters.ch13_model_risk_sr26._canonical import sha256_hex
from chapters.ch13_model_risk_sr26.ex05_three_file_governance import companion_package
from chapters.ch13_model_risk_sr26.ex08_aat_ledger import (
    APPROVERS,
    ASSESSORS,
    ASSUMED_BASIS,
    DEMO_SIGNING_KEY,
    DEMO_START,
    DEMO_TIME_KEY,
    GENESIS,
    HOLD_OFFICERS,
    REQUESTERS,
    TIME_AUTHORITY_ID,
    AATRecord,
    AnchorStore,
    Approval,
    ClockReading,
    Assessment,
    DemoClock,
    DeterministicTimeAuthority,
    ErasureRequest,
    IntegrityError,
    Ledger,
    RetentionPolicy,
    TemporalPolicy,
    TimeAttestation,
    approve,
    attestation_problem,
    authorize_erasure,
    build_ledger,
    case_digest,
    export_jsonl,
    forge_tombstone,
    holds_in,
    ref,
    replay_from_ledger,
    retention_ends,
    sign,
    time_binding,
    verify_chain,
    verify_governance,
    verify_payloads,
    verify_temporal_validity,
)
from experiments.execution_spine import SpineResult, build_packet, replay_b3, run_experiment

RETENTION = companion_package().agent_control_file.audit.retention_period
TWO = ("privacy-officer-02", "compliance-officer-01")
COUNSEL = "legal-counsel-01"
UTC = timezone.utc


@pytest.fixture(scope="module")
def result() -> SpineResult:
    return run_experiment()


@pytest.fixture()
def ledger(result: SpineResult) -> Ledger:
    return build_ledger(result)


def request_for(record: AATRecord, requested_by: str = "privacy-officer-01", ground: str = "17(1)(a)") -> ErasureRequest:
    return ErasureRequest(record_id=record.record_id, row_hash=record.row_hash, ground=ground,  # type: ignore[arg-type]
                          request_ref="dsr-0001", requested_by=requested_by)


def assess(request: ErasureRequest, exception: Optional[str] = None, ground_applies: bool = True,
           assessor: str = COUNSEL, ref: str = "assessment-0001") -> Assessment:
    return Assessment(request_hash=request.digest(), assessor=assessor, ground_applies=ground_applies,
                      exception=exception, assessment_ref=ref)  # type: ignore[arg-type]


def approvals(ledger: Ledger, request: ErasureRequest, assessment: Assessment, *who: str) -> list[Approval]:
    return approve(case_digest(request, assessment, ledger.policy), *who)


def case_of(ledger: Ledger, record: AATRecord, *who: str,
            requested_by: str = "privacy-officer-01") -> tuple[ErasureRequest, Assessment, list[Approval]]:
    """A complete request for this record: the request, an entitled assessment, and approvals by `who` (default TWO)."""
    request = request_for(record, requested_by)
    assessment = assess(request)
    return request, assessment, approvals(ledger, request, assessment, *(who or TWO))


def world_of(ledger: Ledger) -> DemoClock:
    """The demo's time, which the fixture's time authority reads and its ledger reads through a `ClockReading`."""
    authority = ledger.time_authority
    if isinstance(authority, DeterministicTimeAuthority):
        return authority.world
    assert isinstance(ledger.clock, ClockReading)
    return ledger.clock._world  # a test's stand-in authority reads it too


def past_retention(ledger: Ledger, record: AATRecord) -> None:
    world_of(ledger).move_to(retention_ends(record.recorded_at, RETENTION) + timedelta(days=1))  # time passes


def refused_without_erasing(ledger: Ledger, request: ErasureRequest, assessment: Optional[Assessment],
                            given: list[Approval]) -> str:
    """Erase, expect a chained refusal, and check that nothing was deleted; return the reason."""
    target, before = ledger.find(request.record_id), len(ledger.records)
    assert target is not None
    status, reason, record = ledger.erase(request, assessment, given)
    assert status == "reject" and record.decision == "erasure_refused" and record.tombstone_for is None
    assert (record.agent_id, record.policy_version) == ("erasure-gate", "aat-records@1")
    assert len(ledger.records) == before + 1 and ledger.anchors.latest() == ledger.head()
    assert record.context_refs == [f"record:{target.record_id}", f"requested-by:{request.requested_by}"]
    assert target.input_hash in ledger.payloads and target.output_hash in ledger.payloads
    assert ledger.verify()[0]
    return reason


def written_nothing(ledger: Ledger, records: list[AATRecord], payloads: int) -> bool:
    return ledger.records == records and len(ledger.payloads) == payloads


def signed(ledger: Ledger, **changes: object) -> AATRecord:
    """A record the producer's key signs directly, past `append` and its checks."""
    body = {**ledger.records[-1].model_dump(exclude={"row_hash", "signature"}), "seq": len(ledger.records),
            "prev_hash": ledger.records[-1].row_hash, **changes}
    row_hash = sha256_hex(body)
    return AATRecord(**body, row_hash=row_hash, signature=sign(DEMO_SIGNING_KEY, row_hash))


# --- the chain the text describes -----------------------------------------------------------------------------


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


def test_chain_verifies_from_a_genesis_of_64_zeros_against_its_outside_anchor(ledger: Ledger) -> None:
    assert ledger.records[0].prev_hash == GENESIS
    assert ledger.anchors.latest() == ledger.head()
    assert ledger.verify() == verify_chain(ledger.records, ledger.anchors.latest()) == (True, None, "8 records verified")


def test_tampering_is_caught_at_its_index(ledger: Ledger) -> None:
    records, anchor = ledger.records, ledger.anchors.latest()
    flipped = records[5].model_copy(update={"decision": "allow"})
    assert verify_chain(records[:5] + [flipped] + records[6:], anchor) == (
        False, 5, "row_hash does not match the record")
    rehashed = flipped.model_copy(update={"row_hash": sha256_hex(flipped.model_dump(exclude={"row_hash", "signature"}))})
    assert verify_chain(records[:5] + [rehashed] + records[6:], anchor) == (False, 5, "signature invalid")
    assert verify_chain(records[:3] + records[4:], anchor) == (False, 3, "sequence gap")


def test_a_validly_signed_record_from_another_ledger_breaks_the_link(result: SpineResult, ledger: Ledger) -> None:
    other = build_ledger(result, salt_seed=99)
    spliced = ledger.records[:5] + [other.records[5]] + ledger.records[6:]
    assert verify_chain(spliced, ledger.anchors.latest()) == (False, 5, "prev_hash does not link")


def test_truncation_empty_and_substitution_are_caught_only_by_the_anchor(result: SpineResult, ledger: Ledger) -> None:
    anchor = ledger.anchors.latest()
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
    records, anchor = ledger.records, ledger.anchors.latest()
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
    early = signed(ledger, recorded_at="2026-06-01T09:00:00Z")  # the producer's key, past append's own check
    assert verify_chain(ledger.records + [early], (9, early.row_hash)) == (
        False, 8, "timestamp earlier than the record before")


def test_retention_ends_on_the_calendar() -> None:
    assert RETENTION == "7y"
    assert retention_ends("2026-06-02T09:00:00Z", "7y") == datetime(2033, 6, 2, 9, 0, tzinfo=UTC)
    assert retention_ends("2026-08-31T09:00:00Z", "6m") == datetime(2027, 2, 28, 9, 0, tzinfo=UTC)
    assert retention_ends("2028-02-29T09:00:00Z", "1y") == datetime(2029, 2, 28, 9, 0, tzinfo=UTC)
    assert retention_ends("2026-05-31T09:00:00Z", "7y") == datetime(2033, 5, 31, 9, 0, tzinfo=UTC)
    assert retention_ends("2026-01-31T09:00:00Z", "1m") == datetime(2026, 2, 28, 9, 0, tzinfo=UTC)
    assert retention_ends("2026-03-31T09:00:00Z", "6m") == datetime(2026, 9, 30, 9, 0, tzinfo=UTC)
    assert retention_ends("2026-07-31T09:00:00Z", "18m") == datetime(2028, 1, 31, 9, 0, tzinfo=UTC)
    for period in ("7 years", "0y", "7d", "-1y", "", "७y"):
        with pytest.raises(ValueError):
            retention_ends("2026-06-02T09:00:00Z", period)


# --- the outside anchor and the clock: integrity before any decision --------------------------------------------


def test_the_gate_reads_the_outside_anchor_not_the_ledgers_own_head(result: SpineResult, ledger: Ledger) -> None:
    records, payloads = list(ledger.records), len(ledger.payloads)
    ledger.records.pop()  # truncated: internally consistent, short of the anchor
    assert verify_chain(ledger.records, ledger.head())[0] and not ledger.verify()[0]
    with pytest.raises(IntegrityError, match="7 records, anchor 8"):
        ledger.erase(*case_of(ledger, records[0]))
    with pytest.raises(IntegrityError):  # the store refuses to move the anchor back
        ledger.publish_anchor()
    ledger.records = build_ledger(result, salt_seed=99).records  # substituted: a valid chain of its own
    with pytest.raises(IntegrityError, match="head does not match the anchor"):
        ledger.erase(*case_of(ledger, ledger.records[0]))
    with pytest.raises(IntegrityError):
        ledger.publish_anchor()
    assert len(ledger.payloads) == payloads and len(ledger.incidents) == 2


def test_a_missing_unreadable_or_stale_anchor_stops_the_gate(result: SpineResult) -> None:
    unanchored = build_ledger(result)
    unanchored.anchors = AnchorStore()  # the rows were written, no anchor was ever published to this store
    assert unanchored.verify() == (False, None, "no outside anchor (LookupError)")
    unreadable = build_ledger(result)
    unreadable.anchors = None  # type: ignore[assignment]
    assert unreadable.verify() == (False, None, "no outside anchor (AttributeError)")
    stale = build_ledger(result)
    stale.append(**stale.records[-1].model_dump(include={"input_hash", "output_hash", "agent_id", "agent_version",
                                                         "policy_version", "model_identifier", "decision",
                                                         "human_reviewer", "tool_call_refs", "context_refs",
                                                         "model_call_refs"}))
    assert stale.verify()[2] == "head does not match the anchor (9 records, anchor 8)"
    for ledger in (unanchored, unreadable, stale):
        records, payloads = list(ledger.records), len(ledger.payloads)
        past_retention(ledger, ledger.records[0])
        with pytest.raises(IntegrityError):
            ledger.erase(*case_of(ledger, ledger.records[0]))
        assert written_nothing(ledger, records, payloads) and ledger.incidents[0].startswith("ledger does not verify")
    stale.publish_anchor()  # once the producer publishes, the same request goes through
    assert stale.erase(*case_of(stale, stale.records[0]))[0] == "allow"


def test_append_refuses_a_time_before_the_newest_record(ledger: Ledger) -> None:
    records = list(ledger.records)
    with pytest.raises(ValueError, match="earlier than the newest record"):
        ledger.append(at=DEMO_START - timedelta(days=1), **records[-1].model_dump(include={"input_hash"}))
    assert ledger.records == records


def test_a_clock_behind_the_ledger_writes_nothing_even_past_retention(ledger: Ledger) -> None:
    world_of(ledger).move_to(datetime(2040, 1, 1, tzinfo=UTC))
    ledger.place_hold(ledger.records[1].record_id, COUNSEL, "hold-0001")  # the newest record is now dated 2040
    request, assessment, given = case_of(ledger, ledger.records[0])
    behind = datetime(2034, 1, 1, tzinfo=UTC)  # after record 0's retention ends, before the newest record
    assert authorize_erasure(ledger, request, assessment, given, behind) == (
        "reject", "the clock reads earlier than the newest record")
    records, payloads = list(ledger.records), len(ledger.payloads)
    ledger.clock = lambda: behind
    with pytest.raises(IntegrityError):
        ledger.erase(request, assessment, given)
    assert written_nothing(ledger, records, payloads) and ledger.verify()[0]
    assert ledger.incidents == ["the clock reads earlier than the newest record"]
    ledger.clock = lambda: datetime(2040, 1, 1)  # a clock without a time zone
    with pytest.raises(IntegrityError):
        ledger.erase(request, assessment, given)
    assert written_nothing(ledger, records, payloads) and ledger.incidents[-1] == "the clock has no time zone"


def test_the_demo_clock_runs_forward_in_utc(result: SpineResult) -> None:
    clock = DemoClock()
    clock.move_to(datetime(2027, 1, 1, tzinfo=UTC))
    with pytest.raises(ValueError):
        clock.move_to(datetime(2026, 1, 1, tzinfo=UTC))
    madrid = DemoClock(start=datetime(2026, 6, 2, 11, 0, tzinfo=timezone(timedelta(hours=2))))
    assert build_ledger(result, world=madrid).records[0].recorded_at == "2026-06-02T09:00:00Z"
    with pytest.raises(ValueError):
        build_ledger(result, world=DemoClock(start=datetime(2026, 6, 2, 9, 0)))  # a clock without a time zone


# --- the retention policy and the legal assessment --------------------------------------------------------------


def test_the_retention_policy_names_its_legal_basis(ledger: Ledger) -> None:
    policy = ledger.policy
    assert (policy.retention_period, policy.legal_basis, policy.basis_ref) == (
        "7y", "17(3)(b)", "assumed-record-keeping-obligation")
    with pytest.raises(AttributeError):
        ledger.policy = policy  # type: ignore[misc]
    for bad in ({"retention_period": "seven years"}, {"basis_ref": None}, {"legal_basis": None},
                {"legal_basis": "17(1)(a)"}, {"basis_ref": "Statute of Jane Doe"}):
        with pytest.raises(ValidationError):
            RetentionPolicy(**{**ASSUMED_BASIS, "retention_period": "7y", **bad})
    with pytest.raises(ValidationError):  # the ledger validates the policy it is given again
        Ledger(policy=policy.model_copy(update={"retention_period": "forever"}), anchors=AnchorStore())


def test_a_retention_obligation_refuses_until_it_ends_beyond_the_attested_uncertainty(ledger: Ledger) -> None:
    """Retention runs from the latest time the record's attestation allows, and the decision is taken at the earliest
    time its own allows: the authority's uncertainty never counts towards an erasure."""
    request, assessment, given = case_of(ledger, ledger.records[0])
    reason = "retention obligation (17(3)(b)) until 2033-06-02"
    assert refused_without_erasing(ledger, request, assessment, given) == reason
    world_of(ledger).move_to(datetime(2033, 6, 2, 8, 59, tzinfo=UTC))
    assert refused_without_erasing(ledger, request, assessment, given) == reason  # 08:59
    assert refused_without_erasing(ledger, request, assessment, given) == reason  # 09:00, the end itself, +- 1 s
    assert ledger.erase(request, assessment, given)[0] == "allow"  # 09:01, past the end by more than the uncertainty
    assert ledger.attestations[ledger.records[-2].seq].attested_at == "2033-06-02T09:01:00Z"


def test_an_internal_retention_policy_alone_does_not_refuse_a_valid_request(result: SpineResult) -> None:
    internal = RetentionPolicy(policy_id="aat-records", version="2", retention_period="7y", legal_basis=None,
                               basis_ref=None)
    ledger = build_ledger(result)
    ledger._policy = internal  # the same records, under a policy that names no legal obligation
    request, assessment, given = case_of(ledger, ledger.records[0])
    status, reason, tombstone = ledger.erase(request, assessment, given)
    assert (status, tombstone.recorded_at[:4]) == ("allow", "2026")  # inside the seven years
    assert ledger.payloads[tombstone.output_hash][1]["policy"] == internal.model_dump()


@pytest.mark.parametrize("change", [
    {"assessment": None},
    {"ground_applies": False},
    {"assessor": "privacy-officer-02"},
    {"assessor": "agent-exec-01"},
    {"other_request": True},
])
def test_no_erasure_without_an_entitled_assessment_that_the_ground_applies(ledger: Ledger, change: dict) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)  # expiry alone does not authorise a request
    request = request_for(target)
    if "assessment" in change:
        assessment = None
    elif "other_request" in change:
        assessment = assess(request_for(ledger.records[1]))
    else:
        assessment = assess(request, **change)
    given = approve(case_digest(request, assessment or assess(request), ledger.policy), *TWO)
    assert refused_without_erasing(ledger, request, assessment, given) == "no entitled assessment that 17(1)(a) applies"


@pytest.mark.parametrize("exception", ["17(3)(b)", "17(3)(e)"])
def test_an_assessed_exception_refuses_even_after_retention(ledger: Ledger, exception: str) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    request = request_for(target)
    assessment = assess(request, exception=exception)
    given = approvals(ledger, request, assessment, *TWO)
    assert refused_without_erasing(ledger, request, assessment, given) == f"assessed exception {exception} applies"


def test_roles_keep_assessment_apart_from_request_and_approval() -> None:
    assert ASSESSORS == HOLD_OFFICERS == {COUNSEL}
    assert not ASSESSORS & (REQUESTERS | APPROVERS)
    assert not any(who.startswith("agent") for who in REQUESTERS | APPROVERS | ASSESSORS | HOLD_OFFICERS)


# --- who asks, who approves, and what they approve -----------------------------------------------------------


def test_an_agent_or_a_known_identity_without_the_role_may_not_request(ledger: Ledger) -> None:
    target = ledger.records[0]
    for requester in (target.agent_id, "compliance-officer-01", COUNSEL, "erasure-gate"):
        request, assessment, given = case_of(ledger, target, requested_by=requester)
        assert refused_without_erasing(ledger, request, assessment, given) == f"{requester} may not request an erasure"


@pytest.mark.parametrize("who", ["requester", "approver", "assessor"])
def test_an_identity_the_ledger_does_not_know_is_an_incident_never_chained(ledger: Ledger, who: str) -> None:
    target = ledger.records[0]
    request, assessment, given = case_of(ledger, target)
    if who == "requester":
        request = request_for(target, requested_by="jane-doe")  # an opaque shape, a name inside
        assessment = assess(request)
        given = approvals(ledger, request, assessment, *TWO)
    elif who == "approver":
        given = approvals(ledger, request, assessment, "privacy-officer-02", "jane-doe")
    else:
        assessment = assess(request, assessor="jane-doe")
    records, payloads = list(ledger.records), len(ledger.payloads)
    with pytest.raises(PermissionError):
        ledger.erase(request, assessment, given)
    assert written_nothing(ledger, records, payloads)
    assert ledger.incidents == ["erasure request naming an identity this ledger does not know"]
    assert "jane" not in export_jsonl(ledger.records) + repr(ledger.payloads) + repr(ledger.incidents)


@pytest.mark.parametrize("approvers, reason", [
    (("privacy-officer-01", "compliance-officer-01"), "the requester approved their own request"),
    (("compliance-officer-01", "compliance-officer-01"), "needs two distinct entitled approvers"),
    (("compliance-officer-01",), "needs two distinct entitled approvers"),
    (("compliance-officer-01", "agent-exec-01"), "needs two distinct entitled approvers"),
    (("compliance-officer-01", COUNSEL), "needs two distinct entitled approvers"),
    (("compliance-officer-01", "privacy-officer-02", "compliance-officer-01"), "needs two distinct entitled approvers"),
])
def test_approvals_need_two_distinct_entitled_humans_other_than_the_requester(
        ledger: Ledger, approvers: tuple[str, ...], reason: str) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    assert refused_without_erasing(ledger, *case_of(ledger, target, *approvers)) == reason
    request, assessment, _ = case_of(ledger, target)
    assert refused_without_erasing(ledger, request, assessment, []) == "needs two distinct entitled approvers"


def test_approvals_bind_to_the_request_its_assessment_and_the_policy(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    request, assessment, _ = case_of(ledger, target)
    changed_policy = RetentionPolicy(**{**ledger.policy.model_dump(), "version": "2"})
    other_request = ErasureRequest(**{**request.model_dump(), "request_ref": "dsr-0002"})
    for case in (case_digest(other_request, assessment, ledger.policy),
                 case_digest(request, assess(request, ref="assessment-0002"), ledger.policy),
                 case_digest(request, assessment, changed_policy),
                 case_digest(*case_of(ledger, ledger.records[1])[:2], ledger.policy)):
        assert refused_without_erasing(ledger, request, assessment, approve(case, *TWO)) == (
            "an approval names another case")
    good, bad = approvals(ledger, request, assessment, *TWO), approve(case_digest(other_request, assessment,
                                                                                 ledger.policy), *TWO)
    for mixed in ([good[0], bad[1]], [bad[0], good[1]]):
        assert refused_without_erasing(ledger, request, assessment, mixed) == "an approval names another case"


def test_approvals_are_read_once_whatever_their_container(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    request, assessment, given = case_of(ledger, target)
    other = approve(case_digest(request, assess(request, ref="assessment-0002"), ledger.policy), *TWO)
    assert refused_without_erasing(ledger, request, assessment, iter(other)) == "an approval names another case"  # type: ignore[arg-type]
    status, _, tombstone = ledger.erase(request, assessment, (a for a in given))
    assert status == "allow" and tombstone.human_reviewer == "privacy-officer-02,compliance-officer-01"
    assert len(ledger.payloads[tombstone.input_hash][1]["approvals"]) == 2


def test_the_request_must_name_an_erasable_record_by_its_row_hash(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    request, assessment, _ = case_of(ledger, target)
    wrong = ErasureRequest(**{**request.model_dump(), "row_hash": ledger.records[1].row_hash})
    assert refused_without_erasing(ledger, wrong, assess(wrong), approvals(ledger, wrong, assess(wrong), *TWO)) == (
        "the request does not name an erasable record by its row hash")
    refusal = ledger.records[-1]
    assert refused_without_erasing(ledger, *case_of(ledger, refusal)) == (
        "the request does not name an erasable record by its row hash")


# --- legal holds as records ---------------------------------------------------------------------------------


def test_legal_holds_are_placed_and_released_as_records(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    placed = ledger.place_hold(target.record_id, COUNSEL, "hold-0001")
    assert (placed.decision, placed.agent_id, placed.human_reviewer) == ("legal_hold_placed", "legal-hold-register",
                                                                        COUNSEL)
    assert placed.context_refs == [f"record:{target.record_id}", "hold:hold-0001"]
    assert ledger.legal_holds == {target.record_id} == holds_in(ledger.records)
    assert refused_without_erasing(ledger, *case_of(ledger, target)) == "under legal hold"
    released = ledger.release_hold(target.record_id, COUNSEL, "hold-0001")
    assert released.decision == "legal_hold_released" and ledger.legal_holds == frozenset()
    assert holds_in(ledger.records[:released.seq]) == {target.record_id}  # the history stays on the chain
    assert ledger.erase(*case_of(ledger, target))[0] == "allow"
    assert verify_governance(ledger) == []
    with pytest.raises(AttributeError):
        ledger.legal_holds.add(target.record_id)  # type: ignore[attr-defined]


def test_a_hold_change_needs_the_hold_role_and_a_record_it_can_cover(ledger: Ledger) -> None:
    records, payloads = list(ledger.records), len(ledger.payloads)
    for by, hold_ref in (("privacy-officer-01", "hold-0001"), ("agent-exec-01", "hold-0001"), (COUNSEL, "Jane Doe")):
        with pytest.raises(PermissionError):
            ledger.place_hold(records[0].record_id, by, hold_ref)
    with pytest.raises(KeyError):
        ledger.place_hold("aat-000000000000", COUNSEL, "hold-0001")
    with pytest.raises(ValueError):
        ledger.release_hold(records[0].record_id, COUNSEL, "hold-0001")  # not held
    assert written_nothing(ledger, records, payloads) and len(ledger.incidents) == 3
    assert not any("Jane" in incident for incident in ledger.incidents)
    with pytest.raises(PermissionError):
        ledger.place_hold(records[0].record_id, COUNSEL, "jane-doe")  # a reference is a register number
    ledger.place_hold(records[0].record_id, COUNSEL, "hold-0001")
    with pytest.raises(ValueError):
        ledger.place_hold(records[0].record_id, COUNSEL, "hold-0001")  # that hold is already placed
    with pytest.raises(KeyError):
        ledger.place_hold(ledger.records[-1].record_id, COUNSEL, "hold-0003")  # a hold record is not data to hold


def test_a_release_names_the_hold_it_releases(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    ledger.place_hold(target.record_id, COUNSEL, "hold-0001")
    ledger.place_hold(target.record_id, COUNSEL, "hold-0002")  # a second matter holds the same record
    with pytest.raises(ValueError, match="no such hold"):
        ledger.release_hold(target.record_id, COUNSEL, "hold-9999")
    ledger.release_hold(target.record_id, COUNSEL, "hold-0001")
    assert ledger.legal_holds == {target.record_id}
    assert refused_without_erasing(ledger, *case_of(ledger, target)) == "under legal hold"
    ledger.release_hold(target.record_id, COUNSEL, "hold-0002")
    assert ledger.erase(*case_of(ledger, target))[0] == "allow" and verify_governance(ledger) == []
    ledger.place_hold(ledger.records[1].record_id, COUNSEL, "hold-0003")
    ledger.records.append(signed(ledger, decision="legal_hold_released", human_reviewer=COUNSEL,
                                 recorded_at=ledger.records[-1].recorded_at,  # held, but not under this reference
                                 context_refs=[f"record:{ledger.records[1].record_id}", "hold:hold-9999"]))
    assert verify_governance(ledger) == [f"record {len(ledger.records) - 1}: a release of a hold that was not placed"]


# --- erasure: tombstone, deletion, completion --------------------------------------------------------------


def test_an_authorised_erasure_is_a_tombstone_then_a_verified_completion(ledger: Ledger) -> None:
    target, kept = ledger.records[0], ledger.records[1]
    past_retention(ledger, target)
    request, assessment, given = case_of(ledger, target)
    status, reason, tombstone = ledger.erase(request, assessment, given)
    assert (status, reason) == ("allow", "approved by privacy-officer-02, compliance-officer-01")
    assert target.input_hash not in ledger.payloads and target.output_hash not in ledger.payloads
    assert kept.input_hash in ledger.payloads and kept.output_hash in ledger.payloads  # no shared payload goes with it
    assert (tombstone.decision, tombstone.tombstone_for, tombstone.seq) == ("tombstone", target.record_id, 8)
    assert tombstone.human_reviewer == "privacy-officer-02,compliance-officer-01"
    assert tombstone.recorded_at == "2033-06-03T09:00:00Z"
    assert ledger.payloads[tombstone.input_hash][1] == {
        "erasure_request": request.model_dump(), "assessment": assessment.model_dump(),
        "approvals": [a.model_dump() for a in given]}
    assert ledger.payloads[tombstone.output_hash][1] == {"status": status, "reason": reason,
                                                         "policy": ledger.policy.model_dump()}
    completion = ledger.records[-1]
    assert (completion.seq, completion.decision, completion.agent_id) == (9, "erasure_completed", "erasure-gate")
    assert completion.context_refs == [f"record:{target.record_id}", f"tombstone:{tombstone.record_id}"]
    assert ledger.payloads[completion.input_hash][1]["deleted"] == [target.input_hash, target.output_hash]
    assert ledger.verify() == (True, None, "10 records verified") and ledger.anchors.latest() == ledger.head()
    assert verify_payloads(ledger) == {"erased": 2, "match": 18}
    assert verify_governance(ledger) == [] and ledger.complete_erasures() == []
    assert all(ref.endswith(target.input_hash[:16]) for ref in target.model_call_refs + target.tool_call_refs)


def fail_the_second_deletion(monkeypatch: pytest.MonkeyPatch) -> None:
    """The store deletes the first payload and fails on the second."""
    forget, calls = Ledger.forget, []

    def crash_on_second(self: Ledger, digest: str) -> None:
        calls.append(digest)
        if len(calls) == 2:
            raise OSError("storage unavailable")
        forget(self, digest)

    monkeypatch.setattr(Ledger, "forget", crash_on_second)


def test_a_deletion_that_fails_part_way_is_finished_once_on_recovery(ledger: Ledger,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    forget = Ledger.forget
    fail_the_second_deletion(monkeypatch)
    with pytest.raises(OSError):
        ledger.erase(*case_of(ledger, target))
    assert ledger.records[-1].decision == "tombstone" and ledger.verify()[0]  # authorised, not completed
    assert target.input_hash not in ledger.payloads and target.output_hash in ledger.payloads
    assert verify_payloads(ledger) == {"erasure pending": 2, "match": 16}  # eight decisions and the tombstone
    assert ledger.erase(*case_of(ledger, target))[1] == "an erasure of this record is already authorised"
    monkeypatch.setattr(Ledger, "forget", forget)
    completed = ledger.complete_erasures()
    assert [r.decision for r in completed] == ["erasure_completed"] and ledger.complete_erasures() == []
    assert verify_payloads(ledger)["erased"] == 2 and verify_governance(ledger) == []


def test_no_completion_is_recorded_while_the_store_still_holds_the_payload(ledger: Ledger,
                                                                          monkeypatch: pytest.MonkeyPatch) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    monkeypatch.setattr(Ledger, "forget", lambda self, digest: None)  # a store that acknowledges and keeps
    with pytest.raises(IntegrityError, match="deletion not verified"):
        ledger.erase(*case_of(ledger, target))
    assert [r.decision for r in ledger.records[-1:]] == ["tombstone"]
    assert ledger.incidents == ["deletion not verified for the tombstone at record 8"]


def test_a_payload_held_again_after_its_erasure_is_an_incident(ledger: Ledger) -> None:
    target = ledger.records[0]
    saved = {d: ledger.payloads[d] for d in (target.input_hash, target.output_hash)}
    past_retention(ledger, target)
    ledger.erase(*case_of(ledger, target))
    ledger.payloads.update(saved)  # restored from a backup
    assert verify_payloads(ledger) == {"held after its erasure": 2, "match": 18}


def test_payload_deleted_without_tombstone_is_missing(ledger: Ledger) -> None:
    del ledger.payloads[ledger.records[2].output_hash]
    assert verify_payloads(ledger) == {"match": 15, "missing": 1}


def test_altered_stored_payload_is_detected(ledger: Ledger) -> None:
    digest = ledger.records[5].output_hash
    salt, payload = ledger.payloads[digest]
    ledger.payloads[digest] = (salt, {**payload, "status": "allow"})
    assert verify_payloads(ledger) == {"match": 15, "altered": 1}


def test_erasing_twice_is_refused_and_chained(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    assert ledger.erase(*case_of(ledger, target))[0] == "allow"
    status, reason, record = ledger.erase(*case_of(ledger, target))
    assert (status, reason, record.decision) == ("reject", "an erasure of this record is already authorised",
                                                 "erasure_refused")
    assert len(ledger.records) == 11 and ledger.verify()[0]


def test_payloads_gone_without_a_tombstone_are_not_erased_again(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    ledger.forget(target.output_hash)  # lost outside the gate: missing, not erased
    status, reason, record = ledger.erase(*case_of(ledger, target))
    assert (status, reason, record.decision) == ("reject", "payloads already erased or never stored", "erasure_refused")
    assert target.input_hash in ledger.payloads and verify_payloads(ledger)["missing"] == 1


# --- a valid signature is not a valid decision ----------------------------------------------------------------


def test_a_signed_tombstone_without_approval_fails_the_governance_check(ledger: Ledger) -> None:
    forged = forge_tombstone(ledger, ledger.records[1])
    assert ledger.verify()[0]  # the producer's key signs it and the anchor follows
    assert verify_governance(ledger) == [f"record {forged.seq}: no entitled assessment that 17(1)(a) applies"]


def test_the_governance_check_finds_what_the_rules_forbid(result: SpineResult) -> None:
    def fresh() -> Ledger:
        ledger = build_ledger(result)
        past_retention(ledger, ledger.records[0])
        return ledger

    ledger = fresh()  # the evidence under a tombstone altered after the fact
    ledger.erase(*case_of(ledger, ledger.records[0]))
    tombstone = ledger.records[-2]
    salt, evidence = ledger.payloads[tombstone.input_hash]
    ledger.payloads[tombstone.input_hash] = (salt, {**evidence, "approvals": evidence["approvals"][:1]})
    assert verify_governance(ledger) == [f"record {tombstone.seq}: its evidence is missing or altered",
                                         f"record {tombstone.seq + 1}: a completion without its tombstone"]

    ledger = fresh()  # a completion with no tombstone behind it, and a hold changed by someone without the role
    for record in (signed(ledger, decision="erasure_completed", recorded_at="2033-06-03T09:00:00Z",
                          context_refs=[f"record:{ledger.records[2].record_id}", "tombstone:aat-000000000000"]),):
        ledger.records.append(record)
    ledger.records.append(signed(ledger, decision="legal_hold_released", human_reviewer="privacy-officer-01",
                                 recorded_at="2033-06-03T09:00:00Z"))
    assert verify_governance(ledger) == ["record 8: a completion without its tombstone",
                                         "record 9: a hold changed by an identity without the hold role"]

    ledger = fresh()  # a valid tombstone written a second time for the same record
    ledger.erase(*case_of(ledger, ledger.records[0]))
    tombstone = ledger.records[-2]
    copy_of = signed(ledger, **{k: v for k, v in tombstone.model_dump().items()
                                if k not in {"seq", "prev_hash", "row_hash", "signature", "record_id"}},
                     record_id="aat-0000000000aa")
    ledger.records.append(copy_of)
    assert verify_governance(ledger) == ["record 10: a second tombstone for its record"]


def write_tombstone(ledger: Ledger, target: AATRecord, *, evidence: Optional[dict] = None,
                    outcome: Optional[dict] = None, **fields: object) -> AATRecord:
    """A tombstone written with the producer's key, past the gate; by default its evidence meets every rule."""
    request, assessment, given = case_of(ledger, target)
    body = {"erasure_request": request.model_dump(), "assessment": assessment.model_dump(),
            "approvals": [a.model_dump() for a in given], **(evidence or {})}
    decided = {"status": "allow", "reason": "approved", "policy": ledger.policy.model_dump(), **(outcome or {})}
    record = ledger.append(**{
        "input_hash": ledger.commit(body), "output_hash": ledger.commit(decided), "agent_id": "erasure-gate",
        "agent_version": "1", "policy_version": "aat-records@1", "model_identifier": "none", "decision": "tombstone",
        "human_reviewer": ",".join(TWO), "tool_call_refs": [], "context_refs": [f"record:{target.record_id}"],
        "model_call_refs": [], "tombstone_for": target.record_id, **fields})
    ledger.publish_anchor()
    return record


def test_a_tombstone_with_entitled_ids_passes_which_is_the_stated_assumption(ledger: Ledger) -> None:
    past_retention(ledger, ledger.records[0])
    write_tombstone(ledger, ledger.records[0])  # the key holder writes the evidence the gate would have
    assert verify_governance(ledger) == []  # identities are taken as authenticated; signed approvals would catch it


@pytest.mark.parametrize("case, finding", [
    ("refused by the gate", "it is not the gate's record of an allowed erasure"),
    ("written by the agent", "it is not the gate's record of an allowed erasure"),
    ("decision payload removed", "its evidence is missing or altered"),
    ("another row hash", "it does not name an erasable earlier record by its row hash"),
    ("a refusal as target", "it does not name an erasable earlier record by its row hash"),
    ("tombstone names another record", "it does not name an erasable earlier record by its row hash"),
    ("another policy", "it names another retention policy"),
    ("inside retention", "retention obligation (17(3)(b)) until 2033-06-02"),
    ("held at the time", "under legal hold"),
    ("evidence that does not parse", "its evidence does not parse (TypeError)"),
])
def test_the_governance_check_reads_each_rule_from_the_committed_evidence(
        ledger: Ledger, case: str, finding: str) -> None:
    target = ledger.records[0]
    if case != "inside retention":
        past_retention(ledger, target)
    kwargs: dict = {}
    if case == "refused by the gate":
        kwargs = {"outcome": {"status": "reject"}}
    elif case == "written by the agent":
        kwargs = {"agent_id": target.agent_id}
    elif case == "another row hash":
        kwargs = {"evidence": {"erasure_request": {**request_for(target).model_dump(),
                                                   "row_hash": ledger.records[1].row_hash}}}
    elif case == "a refusal as target":
        ledger.erase(request_for(target), None, [])  # a refusal, then a tombstone for that refusal
        target = ledger.records[-1]
    elif case == "tombstone names another record":
        kwargs = {"tombstone_for": ledger.records[1].record_id}
    elif case == "another policy":
        kwargs = {"outcome": {"policy": {**ledger.policy.model_dump(), "version": "2"}}}
    elif case == "held at the time":
        ledger.place_hold(target.record_id, COUNSEL, "hold-0001")
    elif case == "evidence that does not parse":
        kwargs = {"evidence": {"approvals": None}}
    tombstone = write_tombstone(ledger, target, **kwargs)
    if case == "decision payload removed":
        ledger.forget(tombstone.output_hash)
    assert verify_governance(ledger) == [f"record {tombstone.seq}: {finding}"]


def test_holds_count_as_they_stood_when_the_tombstone_was_written(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    write_tombstone(ledger, target)
    ledger.place_hold(target.record_id, COUNSEL, "hold-0001")  # held after the tombstone, not before
    assert verify_governance(ledger) == []


def test_completion_deletes_only_what_a_valid_tombstone_authorised(ledger: Ledger) -> None:
    victim, target = ledger.records[1], ledger.records[0]
    past_retention(ledger, target)
    forged = forge_tombstone(ledger, victim)  # pending, and against the rules
    status, _, tombstone = ledger.erase(*case_of(ledger, target))
    assert status == "allow" and target.input_hash not in ledger.payloads
    assert victim.input_hash in ledger.payloads and victim.output_hash in ledger.payloads
    assert [ref for r in ledger.records if r.decision == "erasure_completed" for ref in r.context_refs] == [
        f"record:{target.record_id}", f"tombstone:{tombstone.record_id}"]
    assert ledger.incidents == [f"tombstone at record {forged.seq} breaks the rules; nothing deleted"]


def test_completion_checks_the_anchor_before_it_deletes(ledger: Ledger) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    write_tombstone(ledger, target)
    ledger.records.append(signed(ledger, recorded_at=ledger.records[-1].recorded_at))  # written, never anchored
    with pytest.raises(IntegrityError):
        ledger.complete_erasures()
    assert target.input_hash in ledger.payloads and target.output_hash in ledger.payloads


def test_a_hold_placed_after_the_tombstone_stops_the_deletion_until_released(
        ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    monkeypatch.setattr(Ledger, "forget", lambda self, digest: (_ for _ in ()).throw(OSError("storage unavailable")))
    with pytest.raises(OSError):
        ledger.erase(*case_of(ledger, target))
    monkeypatch.undo()
    ledger.place_hold(target.record_id, COUNSEL, "hold-0001")
    assert ledger.complete_erasures() == [] and target.input_hash in ledger.payloads  # waits, deletes nothing
    released = ledger.release_hold(target.record_id, COUNSEL, "hold-0001")  # and the release finishes it
    assert [r.decision for r in ledger.records[released.seq:]] == ["legal_hold_released", "erasure_completed"]
    assert target.input_hash not in ledger.payloads and verify_governance(ledger) == []
    assert ledger.complete_erasures() == [] and ledger.incidents == []


def test_a_held_erasure_does_not_hold_up_the_next(ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    first, second = ledger.records[0], ledger.records[1]
    past_retention(ledger, second)
    monkeypatch.setattr(Ledger, "forget", lambda self, digest: (_ for _ in ()).throw(OSError("storage unavailable")))
    for target in (first, second):
        with pytest.raises(OSError):
            ledger.erase(*case_of(ledger, target))
    monkeypatch.undo()
    ledger.place_hold(first.record_id, COUNSEL, "hold-0001")
    assert [ref(r, "record") for r in ledger.complete_erasures()] == [second.record_id]
    assert first.input_hash in ledger.payloads and second.input_hash not in ledger.payloads


def test_a_tombstone_that_breaks_the_rules_blocks_nothing(ledger: Ledger) -> None:
    victim = ledger.records[1]
    past_retention(ledger, victim)
    forged = forge_tombstone(ledger, victim)
    status, reason, _ = ledger.erase(*case_of(ledger, victim))  # the forged tombstone does not count as authorised
    assert (status, reason) == ("allow", "approved by privacy-officer-02, compliance-officer-01")
    assert victim.input_hash not in ledger.payloads
    assert verify_governance(ledger) == [f"record {forged.seq}: no entitled assessment that 17(1)(a) applies"]
    ledger.complete_erasures()
    assert ledger.incidents == [f"tombstone at record {forged.seq} breaks the rules; nothing deleted"]  # logged once


def test_a_tombstone_must_name_an_earlier_record(ledger: Ledger) -> None:
    past_retention(ledger, ledger.records[0])
    later = AATRecord(**{**ledger.records[0].model_dump(), "seq": len(ledger.records) + 1,
                         "record_id": "aat-0000000000ff", "row_hash": "f" * 64})
    tombstone = write_tombstone(ledger, later)  # names a record that comes after it, on a chain nobody verified
    ledger.records.append(later)
    assert verify_governance(ledger) == [
        f"record {tombstone.seq}: it does not name an erasable earlier record by its row hash"]


def test_the_governance_check_pairs_each_completion_with_its_tombstone(ledger: Ledger) -> None:
    target, other = ledger.records[0], ledger.records[1]
    past_retention(ledger, target)
    ledger.erase(*case_of(ledger, target))
    tombstone, completion = ledger.records[-2], ledger.records[-1]
    fields = completion.model_dump(exclude={"seq", "prev_hash", "row_hash", "signature", "record_id"})
    ledger.records.append(signed(ledger, **{**fields, "record_id": "aat-0000000000c1",
                                            "context_refs": [f"record:{other.record_id}",
                                                             f"tombstone:{tombstone.record_id}"]}))
    ledger.records.append(signed(ledger, **{**fields, "record_id": "aat-0000000000c2"}))
    assert verify_governance(ledger) == ["record 10: a completion without its tombstone",
                                         "record 11: a second completion of its tombstone"]
    held = build_ledger_like(ledger)
    valid = write_tombstone(held, target)  # authorised, then held before any completion
    held.place_hold(target.record_id, COUNSEL, "hold-0001")
    held.records.append(signed(held, **{**fields, "record_id": "aat-0000000000c3", "recorded_at":
                                        held.records[-1].recorded_at,
                                        "context_refs": [f"record:{target.record_id}",
                                                         f"tombstone:{valid.record_id}"]}))
    assert verify_governance(held) == [f"record {len(held.records) - 1}: a completion while its record was held"]


def build_ledger_like(ledger: Ledger) -> Ledger:
    """A fresh ledger of the same decisions, past record 0's retention."""
    fresh = build_ledger(run_experiment())
    past_retention(fresh, fresh.records[0])
    assert fresh.records[0].record_id == ledger.records[0].record_id
    return fresh


# --- under failure: what the example shows, and the limits it states ------------------------------------------


def test_an_anchor_that_fails_to_publish_stops_every_write_until_republished(
        ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    target = ledger.records[0]
    past_retention(ledger, target)
    monkeypatch.setattr(AnchorStore, "publish", lambda self, records: (_ for _ in ()).throw(OSError("unavailable")))
    with pytest.raises(OSError):
        ledger.erase(*case_of(ledger, target))
    monkeypatch.undo()
    assert ledger.records[-1].decision == "tombstone" and target.input_hash in ledger.payloads  # nothing deleted
    records, payloads = list(ledger.records), len(ledger.payloads)
    for write in (ledger.complete_erasures, lambda: ledger.place_hold(records[1].record_id, COUNSEL, "hold-0001")):
        with pytest.raises(IntegrityError, match=r"9 records, anchor 8"):
            write()
    assert written_nothing(ledger, records, payloads) and len(ledger.incidents) == 2
    ledger.publish_anchor()  # the producer publishes again once the store is back
    assert [r.decision for r in ledger.complete_erasures()] == ["erasure_completed"]
    assert target.input_hash not in ledger.payloads and ledger.verify()[0] and verify_governance(ledger) == []


def test_a_second_writer_on_the_same_anchor_store_is_refused(ledger: Ledger) -> None:
    other = copy.deepcopy(ledger)  # one writer at a time: a copy that shares the store falls behind it
    other.anchors = ledger.anchors
    past_retention(ledger, ledger.records[0])
    past_retention(other, other.records[1])
    assert ledger.erase(*case_of(ledger, ledger.records[0]))[0] == "allow"
    records, payloads = list(other.records), len(other.payloads)
    with pytest.raises(IntegrityError, match=r"8 records, anchor 10"):
        other.erase(*case_of(other, other.records[1]))
    with pytest.raises(IntegrityError, match="no longer holds the last published anchor"):
        other.publish_anchor()
    assert written_nothing(other, records, payloads) and ledger.anchors.latest() == ledger.head()


def test_a_hold_stops_what_is_left_to_delete_and_restores_nothing(
        ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    target, later = ledger.records[0], ledger.records[1]
    past_retention(ledger, later)
    fail_the_second_deletion(monkeypatch)
    with pytest.raises(OSError):
        ledger.erase(*case_of(ledger, target))
    monkeypatch.undo()
    ledger.place_hold(target.record_id, COUNSEL, "hold-0001")  # arrives part-way through the deletion
    assert ledger.complete_erasures() == []
    assert target.input_hash not in ledger.payloads and target.output_hash in ledger.payloads
    ledger.release_hold(target.record_id, COUNSEL, "hold-0001")
    assert target.output_hash not in ledger.payloads
    assert ledger.erase(*case_of(ledger, later))[0] == "allow"
    ledger.place_hold(later.record_id, COUNSEL, "hold-0002")  # after the completion: recorded, and holds nothing
    assert later.input_hash not in ledger.payloads and verify_governance(ledger) == []


def test_the_governance_check_judges_the_past_by_the_roles_in_force_now(
        ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    """A stated limit: roles and the retention policy have no history on the chain."""
    past_retention(ledger, ledger.records[0])
    ledger.erase(*case_of(ledger, ledger.records[0]))
    assert verify_governance(ledger) == []
    monkeypatch.setattr(ex08, "APPROVERS", APPROVERS - {"compliance-officer-01"})  # an approver leaves the role
    assert verify_governance(ledger)[0] == "record 8: needs two distinct entitled approvers"


def test_the_export_alone_shows_integrity_not_governance(ledger: Ledger) -> None:
    past_retention(ledger, ledger.records[0])
    ledger.erase(*case_of(ledger, ledger.records[0]))
    exported = Ledger(policy=ledger.policy, anchors=ledger.anchors)
    exported.records = [AATRecord.model_validate_json(line) for line in export_jsonl(ledger.records).splitlines()]
    assert exported.verify() == (True, None, "10 records verified") and exported.payloads == {}
    assert verify_governance(exported)[0] == "record 8: its evidence is missing or altered"


def test_equal_timestamps_are_in_order(ledger: Ledger) -> None:
    newest = datetime.strptime(ledger.records[-1].recorded_at, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    assert ledger.integrity_problem(newest) is None
    ledger.append(at=newest, **ledger.records[-1].model_dump(include={"input_hash", "output_hash", "agent_id"}),
                  agent_version="1", policy_version="p", model_identifier="none", decision="note",
                  human_reviewer=None, tool_call_refs=[], context_refs=[], model_call_refs=[])
    assert ledger.records[-1].recorded_at == ledger.records[-2].recorded_at


def test_the_anchor_store_accepts_a_first_anchor_of_an_empty_ledger(ledger: Ledger) -> None:
    store = AnchorStore()
    assert store.publish([]) == (0, GENESIS)
    assert store.publish(ledger.records) == ledger.head()


def test_a_chain_error_reports_its_kind_only(ledger: Ledger) -> None:
    class Leaky:
        @property
        def seq(self) -> int:
            raise ValueError("subject jane-doe, account 12345")

    assert verify_chain([Leaky()], (1, GENESIS)) == (False, 0, "ValueError")  # type: ignore[list-item]


def test_the_store_keeps_its_own_copy_of_a_payload(result: SpineResult) -> None:
    spent = copy.deepcopy(result)
    ledger = build_ledger(spent)
    spent.audit_rows[0]["status"] = "edited"
    assert verify_payloads(ledger) == {"match": 16}


# --- incidents: what is kept off the chain, and kept free of personal data ---------------------------------------


def test_malformed_requests_raise_and_leave_only_their_kind(ledger: Ledger) -> None:
    target = ledger.records[0]
    request, assessment, given = case_of(ledger, target)
    records, payloads = list(ledger.records), len(ledger.payloads)
    forged = request.model_copy(update={"requested_by": "Jane Doe", "request_ref": "Jane Doe, 12 Main St"})
    for bad in ((forged, assessment, given), (request, assessment, [None]), (request, "Jane Doe", given),
                (request, assessment, 7)):
        with pytest.raises((ValidationError, TypeError)):
            ledger.erase(*bad)  # type: ignore[arg-type]
    with pytest.raises(KeyError):
        ledger.erase(ErasureRequest(**{**request.model_dump(), "record_id": "aat-000000000000"}), assessment, given)
    assert written_nothing(ledger, records, payloads)
    assert ledger.incidents == ["malformed erasure request (ValidationError)"] * 3 + [
        "malformed erasure request (TypeError)", "erasure request for a record this ledger does not hold"]
    assert "Jane" not in export_jsonl(ledger.records) + repr(ledger.payloads) + repr(ledger.incidents)


def test_the_gate_fails_closed_with_the_errors_kind_only(ledger: Ledger) -> None:
    request, assessment, given = case_of(ledger, ledger.records[0])
    late = datetime(2040, 1, 1, tzinfo=UTC)
    stamp = attested_at(ledger, late)
    assert authorize_erasure(ledger, request, assessment, given, late, stamp)[0] == "allow"  # the control case
    assert authorize_erasure(ledger, request, assessment, given, datetime(2040, 1, 1), stamp) == (
        "reject", "the clock has no time zone")
    assert authorize_erasure(ledger, request, assessment, [None], late, stamp) == (  # type: ignore[list-item]
        "reject", "error: ValidationError")
    forged = request.model_copy(update={"ground": "17(3)(b) legal claims", "request_ref": "Jane Doe, 12 Main St"})
    assert authorize_erasure(ledger, forged, assessment, given, late, stamp) == ("reject", "error: ValidationError")
    renamed = given[0].model_copy(update={"approver": "Jane Doe"})
    assert authorize_erasure(ledger, request, assessment, [renamed, given[1]], late, stamp) == (
        "reject", "error: ValidationError")
    assert authorize_erasure(ledger, request, assessment, given, late, "a timestamp") == (  # type: ignore[arg-type]
        "reject", "error: ValidationError")
    assert authorize_erasure(ledger, request, assessment, given, late) == ("reject", "no attested time")
    assert authorize_erasure(ledger, request, assessment, given, late, re_dated(stamp, -timedelta(days=2922))) == (
        "reject", "the clock reads 2922 days ahead of the attested time")  # the gate checks it again
    del ledger.attestations[0]  # the erased record's own time, never attested
    assert authorize_erasure(ledger, request, assessment, given, late, stamp) == (
        "reject", "the record's own time is not established (no time attestation)")


def test_request_contents_are_validated() -> None:
    good = {"record_id": "aat-0123456789ab", "row_hash": "a" * 64, "ground": "17(1)(a)", "request_ref": "dsr-0001",
            "requested_by": "privacy-officer-01"}
    assert ErasureRequest(**good).digest() == sha256_hex(good)
    for bad in ({"ground": "17(3)(b)"}, {"row_hash": "A" * 64}, {"request_ref": "Jane Doe"}, {"request_ref": "jane-doe"},
                {"requested_by": "Jane Doe"}, {"record_id": "Jane Doe"},
                {"extra": "x"}):  # a name would reach the chain, in a record kept as evidence
        with pytest.raises(ValidationError):
            ErasureRequest(**{**good, **bad})
    with pytest.raises(ValidationError):
        Approval(approver="compliance-officer-01", case_hash="not-a-hash")
    for bad_exception, bad_ref in (("17(1)(a)", "assessment-0001"), (None, "jane-doe")):
        with pytest.raises(ValidationError):
            Assessment(request_hash="a" * 64, assessor=COUNSEL, ground_applies=True,
                       exception=bad_exception, assessment_ref=bad_ref)  # type: ignore[arg-type]


# --- replay from the ledger alone -------------------------------------------------------------------------------


def test_replay_needs_only_the_ledger(result: SpineResult) -> None:
    assert replay_b3(build_packet(), result.outcomes["B3"], core_policy(), result.seed, result.n_sims,
                     make_base_portfolio()) == (4, 4)
    spent = copy.deepcopy(result)
    ledger = build_ledger(spent)
    for row in spent.audit_rows:  # the experiment's own rows change after the ledger is written
        row.update(status="allow", reason="edited", VaR_95=0.0, seed=1)
    spent.outcomes.clear()
    assert replay_from_ledger(ledger) == (4, 4, {})  # nothing of the experiment's result goes in


@pytest.mark.parametrize("change", [{"reason": "edited after the fact"}, {"status": "reject"}, {"VaR_95": None}])
def test_replay_compares_each_part_of_the_recorded_decision(result: SpineResult, change: dict) -> None:
    rows = copy.deepcopy(result.audit_rows)
    next(row for row in rows if row["committed"]).update(change)
    ledger = build_ledger(SpineResult(result.run_id, result.seed, result.n_sims, {}, {}, rows))
    reproduced, total, missed = replay_from_ledger(ledger)
    assert (reproduced, total, list(missed.values())) == (3, 4, ["decision differs"])


def test_replay_refuses_a_ledger_that_does_not_match_its_anchor(ledger: Ledger) -> None:
    cut = copy.deepcopy(ledger)
    cut.records = cut.records[:2]  # both committed, internally consistent
    with pytest.raises(IntegrityError, match="2 records, anchor 8"):
        replay_from_ledger(cut)
    hidden = copy.deepcopy(ledger)
    hidden.records[3] = hidden.records[3].model_copy(update={"tool_call_refs": []})  # one committed decision hidden
    with pytest.raises(IntegrityError, match="row_hash does not match"):
        replay_from_ledger(hidden)


def test_replay_compares_with_the_recorded_decision(result: SpineResult) -> None:
    rows = copy.deepcopy(result.audit_rows)
    committed = next(row for row in rows if row["committed"])
    committed["VaR_95"] += 1.0  # the record says something the shield does not reproduce
    ledger = build_ledger(SpineResult(result.run_id, result.seed, result.n_sims, {}, {}, rows))
    reproduced, total, missed = replay_from_ledger(ledger)
    assert (reproduced, total, list(missed.values())) == (3, 4, ["decision differs"])


def test_replay_refuses_changed_dependencies(ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    changed = core_policy().model_copy(update={"name": "Core teaching policy, edited"})
    monkeypatch.setattr(ex08, "core_policy", lambda: changed)
    reproduced, total, missed = replay_from_ledger(ledger)
    assert (reproduced, total) == (0, 4) and set(missed.values()) == {"policy, portfolio or validator changed"}


def test_an_erased_or_altered_decision_is_not_replayed(ledger: Ledger) -> None:
    altered = ledger.records[1]
    salt, raw = ledger.payloads[altered.input_hash]
    ledger.payloads[altered.input_hash] = (salt, {**raw, "notional_value": 900_000.0})
    assert replay_from_ledger(ledger) == (3, 4, {altered.record_id: "payload altered"})
    target = ledger.records[0]
    past_retention(ledger, target)
    ledger.erase(*case_of(ledger, target))
    assert replay_from_ledger(ledger) == (2, 4, {target.record_id: "payload not held",
                                                 altered.record_id: "payload altered"})
    assert ledger.verify()[0]


# --- export and determinism -------------------------------------------------------------------------------------


def test_jsonl_export_round_trips_and_verifies(ledger: Ledger) -> None:
    lines = export_jsonl(ledger.records).splitlines()
    assert len(lines) == 8
    assert verify_chain([AATRecord.model_validate_json(line) for line in lines], ledger.anchors.latest())[0]


def test_ledger_is_deterministic(result: SpineResult, ledger: Ledger) -> None:
    assert export_jsonl(build_ledger(result).records) == export_jsonl(ledger.records)


# --- the notebook's section 08 ----------------------------------------------------------------------------------

FOLDER = Path(__file__).resolve().parents[1]


def test_the_notebooks_section_08_shows_the_erasure_gate_and_the_readmes_output() -> None:
    """The notebook is generated outside the repository; a rebuild from an older spec would bring back a section 08
    without the gate and its stated assumptions, and the other notebook checks would still pass."""
    cells = json.loads((FOLDER / "ch13_model_risk_sr26.ipynb").read_text(encoding="utf-8"))["cells"]
    at = next(i for i, cell in enumerate(cells) if "".join(cell["source"]).startswith("### 08 · "))
    guide, run = "".join(cells[at]["source"]), cells[at + 1]
    assert "".join(run["source"]).endswith("ex08.main()")
    for words in ("Who may erase is this companion's extension", "a simulated store outside the ledger",
                  "the clock against a simulated time authority", "(an illustrative assumption)",
                  "Identities are assumed authenticated", "# in erasure_rules()",
                  'return "needs two distinct entitled approvers"'):
        assert words in guide, words
    printed = "".join("".join(output.get("text", [])) for output in run["outputs"]).splitlines()
    readme = (FOLDER / "README.md").read_text(encoding="utf-8")
    expected = readme.split("\n# ex08_aat_ledger\n", 1)[1].split("\n```", 1)[0].splitlines()
    assert len(expected) == 32 and [line for line in expected if line not in printed] == []


# --- trusted time: temporal validity ------------------------------------------------------------------------------
# After a reader's question on forward clock manipulation: the chain fixes the order of its records and takes
# their times from the ledger's clock, so the time that authorises an erasure has to come from outside the producer.

AHEAD = DemoClock(start=datetime(2034, 6, 2, 9, 8, tzinfo=UTC))  # eight years ahead of the fixture's newest record


def attested_at(ledger: Ledger, when: datetime) -> TimeAttestation:
    """The authority's honest attestation of `when`, with the demo clock moved there first."""
    world_of(ledger).move_to(when)
    return ledger.time_authority.attest("0" * 64, "0" * 32)  # type: ignore[union-attr]


def re_dated(attestation: TimeAttestation, by: timedelta) -> TimeAttestation:
    """The same attestation moved by `by` and signed again by the trusted authority's key."""
    when = (attestation.time() + by).strftime("%Y-%m-%dT%H:%M:%SZ")
    return time_signed(**{**attestation.model_dump(exclude={"signature"}), "attested_at": when})


def time_signed(key: bytes = DEMO_TIME_KEY, **fields: object) -> TimeAttestation:
    """An attestation signed with `key` over exactly these fields."""
    return TimeAttestation(**fields, signature=sign(key, sha256_hex(fields)))  # type: ignore[arg-type]


class Answers:
    """A time authority that answers each request with `answer(bound, nonce)`."""

    def __init__(self, answer: Callable[[str, str], TimeAttestation]) -> None:
        self.answer = answer

    def attest(self, bound: str, nonce: str) -> TimeAttestation:
        return self.answer(bound, nonce)


def test_trusted_time_authorises_an_erasure_once_retention_has_ended_by_attested_time(ledger: Ledger) -> None:
    past_retention(ledger, ledger.records[0])
    assert ledger.erase(*case_of(ledger, ledger.records[0]))[0] == "allow"
    tombstone, completion = ledger.records[-2:]
    for record in (tombstone, completion):
        attestation = ledger.attestations[record.seq]
        assert (attestation.authority, attestation.attested_at) == (TIME_AUTHORITY_ID, record.recorded_at)
        assert attestation.bound == time_binding(record.prev_hash, record.seq, record.input_hash)
    assert sorted(ledger.attestations) == [r.seq for r in ledger.records]
    assert len({a.nonce for a in ledger.attestations.values()}) == len(ledger.records)
    assert (ledger.verify()[0], verify_governance(ledger), verify_temporal_validity(ledger)) == (True, [], [])
    assert replay_from_ledger(ledger)[:2] == (3, 4)  # 4/4 before the erasure


def test_a_clock_eight_years_ahead_authorises_nothing_and_writes_nothing(ledger: Ledger) -> None:
    """The reader's case: on v1.0.3 the gate allowed this erasure inside the retention period."""
    request, assessment, given = case_of(ledger, ledger.records[0])
    world, records, payloads = world_of(ledger), list(ledger.records), len(ledger.payloads)
    ledger.clock = copy.deepcopy(AHEAD)
    with pytest.raises(IntegrityError):
        ledger.erase(request, assessment, given)
    assert written_nothing(ledger, records, payloads) and ledger.verify()[0]
    assert ledger.incidents == ["the clock reads 2922 days ahead of the attested time"]
    assert world.current() == datetime(2026, 6, 2, 9, 7, tzinfo=UTC)  # the authority's reading did not move
    ledger.clock = ClockReading(world)  # set right: the ledger is not locked out; the gate refuses inside retention
    assert refused_without_erasing(ledger, request, assessment, given) == (
        "retention obligation (17(3)(b)) until 2033-06-02")
    assert ledger.place_hold(ledger.records[1].record_id, COUNSEL, "hold-0001").recorded_at == "2026-06-02T09:09:00Z"
    assert verify_temporal_validity(ledger) == []


def test_a_clock_behind_the_attested_time_writes_nothing(ledger: Ledger) -> None:
    world_of(ledger).move_to(datetime(2034, 6, 2, 9, 0, tzinfo=UTC))  # time has passed for the authority
    ledger.clock = DemoClock(start=datetime(2027, 1, 1, tzinfo=UTC))  # after the newest record, behind the world
    records, payloads = list(ledger.records), len(ledger.payloads)
    with pytest.raises(IntegrityError):
        ledger.erase(*case_of(ledger, ledger.records[0]))
    assert written_nothing(ledger, records, payloads)
    assert ledger.incidents == ["the clock reads 2709 days behind the attested time"]


def test_a_future_dated_ordinary_record_is_refused_before_it_is_written(ledger: Ledger) -> None:
    records, payloads = list(ledger.records), len(ledger.payloads)
    ledger.clock = copy.deepcopy(AHEAD)
    with pytest.raises(IntegrityError):
        ledger.place_hold(ledger.records[1].record_id, COUNSEL, "hold-0001")
    with pytest.raises(IntegrityError):
        ledger.append(at=datetime(2026, 6, 2, 9, 30, tzinfo=UTC), **ledger.records[-1].model_dump(
            include={"input_hash", "output_hash", "agent_id", "agent_version", "policy_version", "model_identifier",
                     "decision", "human_reviewer", "tool_call_refs", "context_refs", "model_call_refs"}))
    assert written_nothing(ledger, records, payloads) and ledger.legal_holds == frozenset()
    assert ledger.incidents == ["the clock reads 2922 days ahead of the attested time",
                                "the clock reads 1380 s ahead of the attested time"]


@pytest.mark.parametrize("case, incident", [
    ("replays the newest record's token", "the time attestation is bound to another record"),
    ("binds to another operation", "the time attestation is bound to another record"),
    ("answers another request", "the time attestation answers another request"),
    ("signed with the producer's key", "the time attestation is not signed by a trusted authority"),
    ("time moved after signing", "the time attestation is not signed by a trusted authority"),
    ("an authority not trusted", "the time attestation is not signed by a trusted authority"),
    ("uncertain by an hour", "the time attestation is uncertain by 3600 s, above the policy's limit"),
    ("unreachable", "no time attestation (ConnectionError)"),
    ("answers with nothing", "no time attestation (ValidationError)"),
    ("names another trusted authority", "the time attestation is not signed by a trusted authority"),
])
def test_an_attestation_that_does_not_establish_the_time_erases_nothing(ledger: Ledger, case: str,
                                                                        incident: str) -> None:
    honest = ledger.time_authority
    assert isinstance(honest, DeterministicTimeAuthority)
    newest = ledger.attestations[len(ledger.records) - 1]

    def fields(bound: str, nonce: str, **changes: object) -> dict[str, object]:
        return {**honest.attest(bound, nonce).model_dump(exclude={"signature"}), **changes}

    answers: dict[str, Optional[Callable[[str, str], Any]]] = {
        "replays the newest record's token": lambda bound, nonce: newest,
        "binds to another operation": lambda bound, nonce: honest.attest(
            time_binding(ledger.records[-1].row_hash, len(ledger.records), "0" * 64), nonce),
        "answers another request": lambda bound, nonce: honest.attest(bound, "0" * 32),
        "signed with the producer's key": lambda bound, nonce: time_signed(DEMO_SIGNING_KEY, **fields(bound, nonce)),
        "time moved after signing": lambda bound, nonce: honest.attest(bound, nonce).model_copy(
            update={"attested_at": "2034-06-02T09:08:00Z"}),
        "an authority not trusted": lambda bound, nonce: time_signed(
            b"another-key", **fields(bound, nonce, authority="time-authority-02")),
        "uncertain by an hour": lambda bound, nonce: time_signed(**fields(bound, nonce, uncertainty_s=3600)),
        "unreachable": None,
        "answers with nothing": lambda bound, nonce: None,
        "names another trusted authority": lambda bound, nonce: time_signed(  # with the first one's key
            **fields(bound, nonce, authority="time-authority-02")),
    }
    ledger._trusted["time-authority-02"] = b"another-authoritys-key"  # the gate's own, fixed at construction
    answer = answers[case]
    if answer is None:
        honest.available = False
    else:
        ledger.time_authority = Answers(answer)
    past_retention(ledger, ledger.records[0])
    records, payloads = list(ledger.records), len(ledger.payloads)
    with pytest.raises(IntegrityError):
        ledger.erase(*case_of(ledger, ledger.records[0]))
    assert written_nothing(ledger, records, payloads) and ledger.incidents == [incident]
    assert ledger.opened(ledger.records[0].input_hash) is not None  # the payload is still there


def test_an_authority_lost_between_tombstone_and_completion_deletes_nothing_until_it_returns(ledger: Ledger) -> None:
    honest = ledger.time_authority
    assert isinstance(honest, DeterministicTimeAuthority)
    calls: list[str] = []

    def once(bound: str, nonce: str) -> TimeAttestation:
        calls.append(bound)
        if len(calls) > 1:
            raise TimeoutError("time authority did not answer")
        return honest.attest(bound, nonce)

    past_retention(ledger, ledger.records[0])
    ledger.time_authority = Answers(once)
    with pytest.raises(IntegrityError):
        ledger.erase(*case_of(ledger, ledger.records[0]))
    target = ledger.records[0]
    assert ledger.records[-1].decision == "tombstone" and ledger.opened(target.input_hash) is not None
    assert ledger.incidents == ["no time attestation (TimeoutError)"]
    ledger.time_authority = honest
    assert [r.decision for r in ledger.complete_erasures()] == ["erasure_completed"]
    assert ledger.opened(target.input_hash) is None and verify_temporal_validity(ledger) == []


def test_an_attested_uncertainty_overlapping_the_end_of_retention_refuses(result: SpineResult) -> None:
    clock = DemoClock()
    ledger = build_ledger(result, world=clock, time_authority=DeterministicTimeAuthority(clock, uncertainty_s=45))
    request, assessment, given = case_of(ledger, ledger.records[0])
    reason = "retention obligation (17(3)(b)) until 2033-06-02"
    clock.move_to(datetime(2033, 6, 2, 9, 0, tzinfo=UTC))  # record 0 began 09:00 +- 45 s: retention ends at 09:00:45
    assert refused_without_erasing(ledger, request, assessment, given) == reason  # 09:00 +- 45 s
    assert refused_without_erasing(ledger, request, assessment, given) == reason  # 09:01 +- 45 s, earliest 09:00:15
    assert ledger.erase(request, assessment, given)[0] == "allow"  # 09:02 +- 45 s, earliest 09:01:15


def test_an_authority_whose_time_runs_backwards_between_records_writes_nothing(ledger: Ledger) -> None:
    honest = ledger.time_authority
    assert isinstance(honest, DeterministicTimeAuthority)

    def two_minutes_slow(bound: str, nonce: str) -> TimeAttestation:
        return re_dated(honest.attest(bound, nonce), -timedelta(minutes=2))

    ledger.time_authority = Answers(two_minutes_slow)
    records, payloads = list(ledger.records), len(ledger.payloads)
    with pytest.raises(IntegrityError):  # within the skew of the clock, but before the record it follows
        ledger.erase(*case_of(ledger, ledger.records[0]))
    assert written_nothing(ledger, records, payloads)
    assert ledger.incidents == ["the attested time is earlier than the record before"]


def test_a_ledger_without_a_trusted_time_authority_writes_nothing(ledger: Ledger) -> None:
    records, payloads = list(ledger.records), len(ledger.payloads)
    ledger._trusted = {}  # fixed at construction; set here to test it
    with pytest.raises(IntegrityError):
        ledger.place_hold(ledger.records[1].record_id, COUNSEL, "hold-0001")
    ledger.time_authority = None
    with pytest.raises(IntegrityError):
        ledger.place_hold(ledger.records[1].record_id, COUNSEL, "hold-0001")
    assert written_nothing(ledger, records, payloads)
    assert ledger.incidents == ["the time attestation is not signed by a trusted authority", "no time authority"]
    assert Ledger(policy=ledger.policy, anchors=AnchorStore()).time_authority is None  # nothing is assumed


def test_a_valid_chain_with_invalid_time_evidence_fails_only_temporal_validity(
        ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    """v1.0.3's behaviour, with the time checks switched off: every other property passes."""
    world, target = world_of(ledger), ledger.records[0]
    with monkeypatch.context() as unchecked:
        unchecked.setattr(ex08, "attestation_problem", lambda *args, **kwargs: None)
        unchecked.setattr(ex08, "tombstone_time_problem", lambda *args, **kwargs: None)
        ledger.clock = copy.deepcopy(AHEAD)
        write_tombstone(ledger, target)
        ledger.complete_erasures()
        assert ledger.records[-1].recorded_at[:4] == "2034" and ledger.opened(target.input_hash) is None
        ledger.clock = ClockReading(world)
        with pytest.raises(IntegrityError):  # and the ledger is locked out until 2034
            ledger.place_hold(ledger.records[1].record_id, COUNSEL, "hold-0001")
    assert (ledger.verify()[0], verify_governance(ledger), replay_from_ledger(ledger)[:2]) == (True, [], (3, 4))
    assert verify_temporal_validity(ledger) == ["record 8: the clock reads 2922 days ahead of the attested time",
                                                "record 9: the clock reads 2922 days ahead of the attested time"]


@pytest.mark.parametrize("uncertainty_s, minute", [(1, 0), (45, 1)])
def test_a_tombstone_inside_the_attested_uncertainty_passes_governance_not_temporal_validity(
        result: SpineResult, uncertainty_s: int, minute: int) -> None:
    """Written past the gate at or just after the minute the record's own time names: by the records' own times
    retention has ended, by the earliest and latest attested times it has not."""
    def tombstone_at(at_minute: int) -> list[str]:
        clock = DemoClock()
        ledger = build_ledger(result, world=clock,
                              time_authority=DeterministicTimeAuthority(clock, uncertainty_s=uncertainty_s))
        clock.move_to(datetime(2033, 6, 2, 9, at_minute, tzinfo=UTC))
        write_tombstone(ledger, ledger.records[0])
        assert verify_governance(ledger) == []
        return verify_temporal_validity(ledger)

    assert tombstone_at(minute) == ["record 8: erased before its retention obligation ended on 2033-06-02"]
    assert tombstone_at(minute + 1) == []  # the control: a minute later, past the uncertainty


@pytest.mark.parametrize("change, finding", [
    ("removed", "record 8: no time attestation"),
    ("swapped with the record before", "record 8: the time attestation is bound to another record"),
    ("time moved", "record 8: the time attestation is not signed by a trusted authority"),
    ("a stricter policy", "record 0: the time attestation is uncertain by 1 s, above the policy's limit"),
    ("re-signed two minutes early", "record 9: the attested time is earlier than the record before"),
    ("the erased record's own removed", "record 8: its record's own time is not established (no time attestation)"),
    ("not an attestation", "record 8: the time attestation is unreadable (ValidationError)"),
])
def test_temporal_validity_finds_what_the_chain_does_not(ledger: Ledger, change: str, finding: str) -> None:
    past_retention(ledger, ledger.records[0])
    ledger.erase(*case_of(ledger, ledger.records[0]))
    tombstone, policy = ledger.records[-2], TemporalPolicy()
    if change == "removed":
        del ledger.attestations[tombstone.seq]
    elif change == "swapped with the record before":
        ledger.attestations[tombstone.seq] = ledger.attestations[tombstone.seq - 1]
    elif change == "time moved":
        ledger.attestations[tombstone.seq] = ledger.attestations[tombstone.seq].model_copy(
            update={"attested_at": "2026-06-02T09:08:00Z"})
    elif change == "a stricter policy":
        policy = TemporalPolicy(max_uncertainty_s=0)
    elif change == "the erased record's own removed":
        del ledger.attestations[0]
    elif change == "not an attestation":
        ledger.attestations[tombstone.seq] = "a timestamp"  # type: ignore[assignment]
    else:  # within the skew of the completion's own time, a minute before the tombstone's
        completion = ledger.attestations[tombstone.seq + 1]
        early = (completion.time() - timedelta(minutes=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        ledger.attestations[tombstone.seq + 1] = time_signed(
            **{**completion.model_dump(exclude={"signature"}), "attested_at": early})
    assert ledger.verify()[0] and verify_governance(ledger) == []
    assert finding in verify_temporal_validity(ledger, temporal=policy)


def test_an_attestation_handed_to_append_is_checked_again(ledger: Ledger) -> None:
    records, fields = list(ledger.records), ledger.records[-1].model_dump(
        include={"input_hash", "output_hash", "agent_id", "agent_version", "policy_version", "model_identifier",
                 "decision", "human_reviewer", "tool_call_refs", "context_refs", "model_call_refs"})
    with pytest.raises(IntegrityError):
        ledger.append(attestation=ledger.attestations[0], **fields)  # record 0's token, for record 8
    assert ledger.records == records and ledger.incidents == ["the time attestation is bound to another record"]


def test_the_demo_time_authority_reads_the_world_without_moving_it() -> None:
    world = DemoClock()
    authority = DeterministicTimeAuthority(world)
    assert world.current() == DEMO_START and world() == DEMO_START and world.current() == DEMO_START
    first, again = authority.attest("a" * 64, "b" * 32), authority.attest("a" * 64, "b" * 32)
    assert first == again and world.current() == DEMO_START and world() == DEMO_START + timedelta(minutes=1)
    assert attestation_problem(first, DEMO_START, TemporalPolicy(), {TIME_AUTHORITY_ID: DEMO_TIME_KEY}) is None
    assert attestation_problem(first, DEMO_START, TemporalPolicy(), {}) == (
        "the time attestation is not signed by a trusted authority")
    for bad in ({"max_skew_s": -1}, {"max_uncertainty_s": -1}, {"another": 1}):
        with pytest.raises(ValidationError):
            TemporalPolicy(**bad)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        TimeAttestation(**{**first.model_dump(), "attested_at": "2026-06-02 09:00"})


# --- trusted time: findings of the adversarial review --------------------------------------------------------------


def test_the_ledger_reads_the_world_clock_and_cannot_move_it(ledger: Ledger) -> None:
    """Time passing is the world's clock moving, which the authority sees too; the producer cannot move it."""
    assert isinstance(ledger.clock, ClockReading)
    with pytest.raises(AttributeError):
        ledger.clock.move_to(datetime(2034, 6, 2, 9, 8, tzinfo=UTC))  # type: ignore[attr-defined]
    with pytest.raises(TypeError):
        ledger.trusted_authorities["time-authority-99"] = b"rogue-key"  # type: ignore[index]
    with pytest.raises(AttributeError):
        ledger.temporal = TemporalPolicy(max_skew_s=10**9)  # type: ignore[misc]


def test_the_verifier_keeps_its_own_trusted_authorities_and_policy(result: SpineResult) -> None:
    """A producer that trusts an authority of its own, or allows any skew, satisfies its own gate; the verifier's
    trust roots and temporal policy are its own, never the ledger's."""
    rogue = build_ledger(result)
    ahead = copy.deepcopy(AHEAD)
    rogue._trusted["time-authority-99"] = b"rogue-key"
    rogue.time_authority = DeterministicTimeAuthority(ahead, key=b"rogue-key", authority="time-authority-99")
    rogue.clock = ClockReading(ahead)
    assert rogue.erase(*case_of(rogue, rogue.records[0]))[0] == "allow"  # eight years inside retention
    assert (rogue.verify()[0], verify_governance(rogue), rogue.incidents) == (True, [], [])
    assert verify_temporal_validity(rogue) == ["record 8: the time attestation is not signed by a trusted authority",
                                               "record 9: the time attestation is not signed by a trusted authority"]

    lax = build_ledger(result)
    world = world_of(lax)
    lax._temporal = TemporalPolicy(max_skew_s=10**9)
    lax.clock = copy.deepcopy(AHEAD)
    assert refused_without_erasing(lax, *case_of(lax, lax.records[0])) == (  # the gate decides on the earlier time
        "retention obligation (17(3)(b)) until 2033-06-02")
    assert verify_temporal_validity(lax) == ["record 8: the clock reads 2922 days ahead of the attested time"]
    lax.clock = ClockReading(world)
    with pytest.raises(IntegrityError):  # the refusal is dated 2034, so v1.0.3's lock-out returns
        lax.place_hold(lax.records[1].record_id, COUNSEL, "hold-0001")


@pytest.mark.parametrize("change, problem", [
    ("dated 2019, signed by no one", "the time attestation is not signed by a trusted authority"),
    ("record 1's attestation", "the time attestation is bound to another record"),
])
def test_the_erased_records_own_attestation_is_checked_before_it_counts(ledger: Ledger, change: str,
                                                                        problem: str) -> None:
    target = ledger.records[0]
    if change == "dated 2019, signed by no one":  # would make retention end in 2026
        ledger.attestations[0] = ledger.attestations[0].model_copy(
            update={"attested_at": "2019-06-02T09:00:00Z", "signature": "0" * 64})
    else:
        ledger.attestations[0] = ledger.attestations[1]
    assert refused_without_erasing(ledger, *case_of(ledger, target)) == (
        f"the record's own time is not established ({problem})")
    world_of(ledger).move_to(datetime(2033, 6, 2, 9, 0, tzinfo=UTC))
    write_tombstone(ledger, target)  # past the gate
    assert ledger.complete_erasures() == [] and ledger.opened(target.input_hash) is not None
    assert ledger.incidents == [f"tombstone at record {ledger.records[-1].seq} breaks the rules; nothing deleted"]
    assert f"record 0: {problem}" in verify_temporal_validity(ledger)


def skewed_authority(world: DemoClock, fast: list[timedelta]) -> Answers:
    """An honest authority, with the producer's clock `fast[0]` ahead of it."""
    honest = DeterministicTimeAuthority(world)
    return Answers(lambda bound, nonce: re_dated(honest.attest(bound, nonce), -fast[0]))


@pytest.mark.parametrize("at_record, at_decision, recorded, attested", [
    (60, 0, "2026-06-02T09:00:00Z", "2026-06-02T08:59:00Z"),  # a minute fast when record 0 was written
    (0, -60, "2026-06-02T09:00:00Z", "2026-06-02T09:00:00Z"),  # a minute slow when the gate decides
])
def test_a_producer_clock_off_within_the_skew_never_splits_the_decision_from_the_deletion(
        result: SpineResult, at_record: int, at_decision: int, recorded: str, attested: str) -> None:
    """The gate decides on the stricter of the attested and the recorded times, so it never allows what the deletion
    or the governance check, judged by the recorded times, refuses."""
    world, fast = DemoClock(), [timedelta(seconds=at_record)]
    ledger = build_ledger(result, world=world, time_authority=skewed_authority(world, fast))
    target = ledger.records[0]
    assert (target.recorded_at, ledger.attestations[0].attested_at) == (recorded, attested)
    fast[0] = timedelta(seconds=at_decision)
    request, assessment, given = case_of(ledger, target)
    world.move_to(datetime(2033, 6, 2, 8, 59, 30, tzinfo=UTC))  # over by one of the two times, not by the other
    assert refused_without_erasing(ledger, request, assessment, given) == (
        "retention obligation (17(3)(b)) until 2033-06-02")
    assert ledger.erase(request, assessment, given)[0] == "allow"  # a minute later
    assert ledger.records[-1].decision == "erasure_completed" and ledger.incidents == []
    assert (verify_governance(ledger), verify_temporal_validity(ledger)) == ([], [])


def test_a_tombstone_past_the_gate_with_a_fast_clock_deletes_nothing(result: SpineResult) -> None:
    """Written with the producer's clock two minutes fast, within the skew: recorded 09:00, the end of retention by
    recorded time, attested 08:58. Deletion is decided on attested time too."""
    world, fast = DemoClock(), [timedelta(0)]
    ledger = build_ledger(result, world=world, time_authority=skewed_authority(world, fast))
    fast[0] = timedelta(minutes=2)
    world.move_to(datetime(2033, 6, 2, 9, 0, tzinfo=UTC))
    write_tombstone(ledger, ledger.records[0])
    assert verify_governance(ledger) == []  # by its recorded time it is in order
    assert ledger.complete_erasures() == [] and ledger.opened(ledger.records[0].input_hash) is not None
    assert ledger.incidents == ["tombstone at record 8 breaks the rules; nothing deleted"]
    assert verify_temporal_validity(ledger) == ["record 8: erased before its retention obligation ended on 2033-06-02"]
    ledger.attestations[8] = time_signed(DEMO_SIGNING_KEY, **{  # the producer re-dates it past the end
        **ledger.attestations[8].model_dump(exclude={"signature"}), "attested_at": "2033-06-02T09:05:00Z"})
    assert ledger.complete_erasures() == [] and ledger.opened(ledger.records[0].input_hash) is not None
    assert verify_temporal_validity(ledger) == ["record 8: the time attestation is not signed by a trusted authority"]
    fast[0] = timedelta(0)  # later, a valid request: the stuck tombstone does not count as its erasure
    world.move_to(datetime(2033, 6, 3, 9, 0, tzinfo=UTC))
    assert ledger.erase(*case_of(ledger, ledger.records[0]))[0] == "allow"
    assert ledger.opened(ledger.records[0].input_hash) is None and ledger.records[-1].decision == "erasure_completed"
    assert ledger.incidents == ["tombstone at record 8 breaks the rules; nothing deleted"]  # logged once
    assert verify_governance(ledger) == []  # the valid tombstone is not a second one
    assert verify_temporal_validity(ledger) == ["record 8: the time attestation is not signed by a trusted authority"]


def test_an_unreadable_tombstone_attestation_is_an_incident_and_holds_up_nothing(ledger: Ledger) -> None:
    world_of(ledger).move_to(datetime(2033, 6, 3, 9, 0, tzinfo=UTC))
    write_tombstone(ledger, ledger.records[0])  # past the gate, not yet completed
    ledger.place_hold(ledger.records[2].record_id, COUNSEL, "hold-0001")  # a newer record after it
    ledger.attestations[8] = {"attested_at": "soon"}  # type: ignore[assignment]
    assert ledger.complete_erasures() == [] and ledger.opened(ledger.records[0].input_hash) is not None
    assert ledger.incidents == ["tombstone at record 8 breaks the rules; nothing deleted"]
    assert ledger.erase(*case_of(ledger, ledger.records[1]))[0] == "allow"  # another record's erasure goes ahead
    assert ledger.records[-1].decision == "erasure_completed" and ledger.opened(ledger.records[1].input_hash) is None
    assert ledger.incidents == ["tombstone at record 8 breaks the rules; nothing deleted"]
    assert "record 8: the time attestation is unreadable (ValidationError)" in verify_temporal_validity(ledger)
