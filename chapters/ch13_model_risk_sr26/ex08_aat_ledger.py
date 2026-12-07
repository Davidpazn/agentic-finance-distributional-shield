"""Chapter 13, Immutable audit: Agent Audit Trail as work-in-progress pattern (sec:aat): append-only, cryptographically linked storage.

Writes the execution-spine audit rows to an append-only SHA-256 hash chain of
AAT-style records with timestamps, salted payload commitments and per-record
signatures, verified against an anchor (record count and head hash) kept outside
the ledger. Notice the tamper caught at its index, the truncation caught only by
the anchor, and an erasure that leaves the chain valid while its decision can no
longer be replayed from the ledger. The text does not say who may erase: here a
gate verifies the chain, then refuses a request from an agent identity, one
inside the retention period the ledger takes from the agent control file or under
a legal hold, and one without two approvers other than the requester, each bound
to the request's hash; a refusal is chained like a tombstone. Identities are
opaque ids taken as authenticated, as in Chapter 12's dual control; in production
each approval is the approver's own signature. HMAC-SHA256 stands in for the
draft's ECDSA: a verifier needs the producer's key and could forge with it.
Extensions: the external anchor, the erasure gate and its roles, and the demo
clock, key and seeded salt source.
Run: python -m chapters.ch13_model_risk_sr26.ex08_aat_ledger
"""
from __future__ import annotations

import calendar
import hashlib
import hmac
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Literal, Optional, TypeVar

import numpy as np
from pydantic import BaseModel, Field, model_validator

from agentic_spine import core_policy, make_base_portfolio
from experiments.execution_spine import PacketCase, SpineResult, build_packet, replay_b3, run_experiment

from ._canonical import canonical_json, sha256_hex
from ._table import format_table
from .ex05_three_file_governance import companion_package

GENESIS = "0" * 64
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"  # one fixed UTC format, so the text order of two timestamps is their time order
# Illustrative, not from the text: a demo key, a seeded salt source and a clock that starts on 2 June 2026 and ticks
# a minute per reading, so runs repeat. In production the key lives in an HSM, salts come from os.urandom, so deleting
# a salt makes its payload unrecoverable, and the time comes from a trusted UTC source.
DEMO_SIGNING_KEY = b"ch13-demo-key-not-a-secret"
SALT_SEED = 1308
DEMO_START = datetime(2026, 6, 2, 9, 0, tzinfo=timezone.utc)
# Illustrative erasure roles (opaque ids, an extension). No agent identity holds any of them.
ERASURE_ROLES: dict[str, frozenset[str]] = {
    "privacy-officer-01": frozenset({"request", "approve"}),
    "privacy-officer-02": frozenset({"request", "approve"}),
    "compliance-officer-01": frozenset({"approve"}),
}
REQUESTERS = frozenset(who for who, roles in ERASURE_ROLES.items() if "request" in roles)
APPROVERS = frozenset(who for who, roles in ERASURE_ROLES.items() if "approve" in roles)
Ground = Literal["17(1)(a)", "17(1)(b)", "17(1)(c)", "17(1)(d)", "17(1)(e)", "17(1)(f)"]  # the grounds of GDPR Art. 17(1)
NOT_ERASABLE = ("tombstone", "erasure_refused")  # the record of an erasure decision is evidence, not a payload to erase
OPAQUE_ID = r"^[a-z0-9-]{1,64}$"  # people and references appear by opaque id, never by name
GATE_ID = "erasure-gate"  # the identity that records erasure decisions, so none is attributed to the agent


class AATRecord(BaseModel):
    """AAT-style record of ASCII strings, integers, lists and null, so the spine serialisation is RFC 8785 JSON."""

    model_config = {"extra": "forbid", "frozen": True, "protected_namespaces": ()}

    seq: int
    record_id: str
    recorded_at: str = Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
    agent_id: str
    agent_version: str
    policy_version: str
    model_identifier: str
    input_hash: str
    output_hash: str
    decision: str
    human_reviewer: Optional[str]
    tool_call_refs: list[str]
    context_refs: list[str]
    model_call_refs: list[str]
    tombstone_for: Optional[str]
    prev_hash: str
    row_hash: str
    signature: str

    @model_validator(mode="after")
    def ascii_only(self) -> "AATRecord":
        for value in self.model_dump().values():
            for item in value if isinstance(value, list) else [value]:
                if isinstance(item, str) and not item.isascii():
                    raise ValueError("AAT records hold ASCII text only")
        datetime.strptime(self.recorded_at, TIME_FORMAT)  # a real date and time, not only the right shape
        return self


class ErasureRequest(BaseModel):
    """What a request must show: the record and its row hash, the Article 17(1) ground, an opaque reference, the requester."""

    model_config = {"extra": "forbid", "frozen": True}

    record_id: str
    row_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    ground: Ground
    request_ref: str = Field(pattern=OPAQUE_ID)  # never the data subject's name
    requested_by: str = Field(pattern=OPAQUE_ID)

    def digest(self) -> str:
        """The hash every approval has to name."""
        return sha256_hex(self.model_dump())


class Approval(BaseModel):
    """One approver's approval of one request, bound to the request's hash."""

    model_config = {"extra": "forbid", "frozen": True}

    approver: str = Field(pattern=OPAQUE_ID)
    request_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


def approve(request: ErasureRequest, *approvers: str) -> list[Approval]:
    """The approvals of these approvers, each bound to this request."""
    return [Approval(approver=approver, request_hash=request.digest()) for approver in approvers]


Checked = TypeVar("Checked", ErasureRequest, Approval)


def checked(model: type[Checked], value: Any) -> Checked:
    """Validate again: `model_copy` and assignment skip a model's validation."""
    return model.model_validate(value.model_dump() if isinstance(value, BaseModel) else value)


def sign(key: bytes, row_hash: str) -> str:
    """Per-record signature over the row hash (HMAC stand-in for ECDSA)."""
    return hmac.new(key, row_hash.encode("ascii"), hashlib.sha256).hexdigest()


class DemoClock:
    """Reproducible UTC time: a minute per reading, moved forward only by `move_to`."""

    def __init__(self, start: datetime = DEMO_START, tick: timedelta = timedelta(minutes=1)) -> None:
        self._next, self._tick = start, tick

    def __call__(self) -> datetime:
        now, self._next = self._next, self._next + self._tick
        return now

    def move_to(self, when: datetime) -> None:
        if when < self._next:
            raise ValueError("the clock does not run backwards")
        self._next = when


def retention_ends(recorded_at: str, period: str) -> datetime:
    """When a record's retention ends: its timestamp plus whole years or months ("7y", "6m"); anything else raises."""
    match = re.fullmatch(r"([1-9][0-9]{0,2})([ym])", period)
    if match is None:
        raise ValueError(f"unreadable retention period {period!r}")
    months = int(match.group(1)) * (12 if match.group(2) == "y" else 1)
    start = datetime.strptime(recorded_at, TIME_FORMAT).replace(tzinfo=timezone.utc)
    years, month0 = divmod(start.month - 1 + months, 12)
    year, month = start.year + years, month0 + 1
    return start.replace(year=year, month=month, day=min(start.day, calendar.monthrange(year, month)[1]))


class Ledger:
    """Append-only record chain, an erasable store of salted payloads, the retention period it was built with, and
    the legal holds on its records (placed and lifted outside the ledger)."""

    def __init__(self, *, retention_period: str, key: bytes = DEMO_SIGNING_KEY, salt_seed: int = SALT_SEED,
                 clock: Optional[Callable[[], datetime]] = None) -> None:
        retention_ends(DEMO_START.strftime(TIME_FORMAT), retention_period)  # an unreadable period stops the ledger here
        self.records: list[AATRecord] = []
        self.payloads: dict[str, tuple[str, Any]] = {}
        self.legal_holds: set[str] = set()
        self.clock = clock if clock is not None else DemoClock()
        self._retention, self._key = retention_period, key
        self._rng = np.random.default_rng(salt_seed)

    @property
    def retention_period(self) -> str:
        """From the agent control file when the ledger is built; no caller of `erase` chooses it."""
        return self._retention

    def commit(self, payload: Any) -> str:
        """Store a payload under a salted hash; the chain only ever sees the hash."""
        salt = self._rng.bytes(16).hex()
        digest = sha256_hex({"salt": salt, "payload": payload})
        self.payloads[digest] = (salt, payload)
        return digest

    def append(self, at: Optional[datetime] = None, **fields: Any) -> AATRecord:
        """Link to the previous row, stamp the time in UTC, derive the record id from content, hash and sign."""
        when = at if at is not None else self.clock()
        if not isinstance(when, datetime) or when.tzinfo is None:
            raise ValueError(f"a record's time needs a time zone, got {when!r}")
        stamp = when.astimezone(timezone.utc).strftime(TIME_FORMAT)
        body = {"seq": len(self.records), "tombstone_for": None, **fields, "recorded_at": stamp,
                "prev_hash": self.records[-1].row_hash if self.records else GENESIS}
        body["record_id"] = "aat-" + sha256_hex(body)[:12]
        row_hash = sha256_hex(body)
        record = AATRecord(**body, row_hash=row_hash, signature=sign(self._key, row_hash))
        self.records.append(record)
        return record

    def head(self) -> tuple[int, str]:
        """The anchor to publish outside the ledger: record count and last row hash."""
        return len(self.records), self.records[-1].row_hash if self.records else GENESIS

    def find(self, record_id: str) -> Optional[AATRecord]:
        return next((r for r in self.records if r.record_id == record_id), None)

    def verify(self) -> tuple[bool, Optional[int], str]:
        """The chain against its own head: edits and out-of-order times are found; truncation needs the outside anchor."""
        return verify_chain(self.records, self.head(), self._key)

    def erase(self, request: ErasureRequest, approvals: Iterable[Approval]) -> tuple[str, str, AATRecord]:
        """Validate the request and approvals, let the gate decide at the ledger's time, and chain its decision: a
        refusal, or the tombstone followed by the deletion of both payloads and their salts. A request that is not
        valid, names no record of this ledger, or meets a clock without a time zone raises before anything is written."""
        request, approvals = checked(ErasureRequest, request), tuple(checked(Approval, a) for a in approvals)
        target = self.find(request.record_id)
        if target is None:
            raise KeyError(f"{request.record_id}: no such record")
        now = self.clock()
        if not isinstance(now, datetime) or now.tzinfo is None:
            raise ValueError(f"the ledger's clock needs a time zone, got {now!r}")
        status, reason = authorize_erasure(self, request, approvals, now)
        allowed = status == "allow"
        record = self.append(
            at=now, input_hash=self.commit({"erasure_request": request.model_dump(),
                                            "approvals": [a.model_dump() for a in approvals]}),
            output_hash=self.commit({"status": status, "reason": reason, "retention_period": self.retention_period}),
            agent_id=GATE_ID, agent_version="1", policy_version=f"retention {self.retention_period}",
            model_identifier="none", decision="tombstone" if allowed else "erasure_refused",
            human_reviewer=",".join(a.approver for a in approvals) if allowed else None, tool_call_refs=[],
            context_refs=[f"record:{target.record_id}", f"requested-by:{request.requested_by}"], model_call_refs=[],
            tombstone_for=target.record_id if allowed else None)
        if allowed:
            for digest in (target.input_hash, target.output_hash):
                del self.payloads[digest]
        return status, reason, record


def authorize_erasure(ledger: Ledger, request: ErasureRequest, approvals: Iterable[Approval],
                      now: datetime) -> tuple[str, str]:
    """Who may erase, and what they must show: a chain that verifies, an erasable record named by its row hash, an
    entitled requester, then retention and holds before any approval counts. Any error rejects."""
    try:
        request, approvals = checked(ErasureRequest, request), [checked(Approval, a) for a in approvals]
        intact, at, why = ledger.verify()
        if not intact:
            return "reject", f"the ledger does not verify at record {at}: {why}"
        target = ledger.find(request.record_id)
        if target is None or target.row_hash != request.row_hash or target.decision in NOT_ERASABLE:
            return "reject", "the request does not name an erasable record by its row hash"
        if not all(digest in ledger.payloads for digest in (target.input_hash, target.output_hash)):
            return "reject", "payloads already erased or never stored"
        ends = retention_ends(target.recorded_at, ledger.retention_period)
        digest, approvers = request.digest(), [a.approver for a in approvals]
        if request.requested_by not in REQUESTERS:
            return "reject", f"{request.requested_by} may not request an erasure"
        if now < ends:
            return "reject", f"inside retention until {ends:%Y-%m-%d}"
        if target.record_id in ledger.legal_holds:
            return "reject", "under legal hold"
        if any(a.request_hash != digest for a in approvals):
            return "reject", "an approval names another request"
        if request.requested_by in approvers:
            return "reject", "the requester approved their own request"
        if len(approvers) < 2 or len(set(approvers)) != len(approvers) or not APPROVERS.issuperset(approvers):
            return "reject", "needs two distinct entitled approvers"
        return "allow", f"approved by {', '.join(approvers)}"
    except Exception as error:
        return "reject", f"{type(error).__name__}: {error}"


def verify_chain(records: list[AATRecord], anchor: tuple[int, str],
                 key: bytes = DEMO_SIGNING_KEY) -> tuple[bool, Optional[int], str]:
    """Recompute links, hashes and signatures, then match the external anchor; any error fails closed."""
    prev, prev_time, index = GENESIS, "", 0
    try:
        if not records:
            return False, 0, "empty ledger"
        for index, record in enumerate(records):
            if record.seq != index:
                return False, index, "sequence gap"
            if record.prev_hash != prev:
                return False, index, "prev_hash does not link"
            if sha256_hex(record.model_dump(exclude={"row_hash", "signature"})) != record.row_hash:
                return False, index, "row_hash does not match the record"
            if not hmac.compare_digest(sign(key, record.row_hash), record.signature):
                return False, index, "signature invalid"
            if record.recorded_at < prev_time:
                return False, index, "timestamp earlier than the record before"
            prev, prev_time = record.row_hash, record.recorded_at
        if (len(records), prev) != tuple(anchor):
            return False, None, f"head does not match the anchor ({len(records)} records, anchor {anchor[0]})"
        return True, None, f"{len(records)} records verified"
    except Exception as error:
        return False, index, f"{type(error).__name__}: {error}"


def verify_payloads(ledger: Ledger) -> dict[str, int]:
    """Each committed payload is intact, erased under a tombstone, pending erasure, or a finding."""
    erased = {r.tombstone_for for r in ledger.records if r.tombstone_for}
    counts: dict[str, int] = {}
    for record in ledger.records:
        for digest in (record.input_hash, record.output_hash):
            if digest in ledger.payloads:
                salt, payload = ledger.payloads[digest]
                intact = sha256_hex({"salt": salt, "payload": payload}) == digest
                status = ("erasure pending" if record.record_id in erased else "match") if intact else "altered"
            else:
                status = "erased (tombstoned)" if record.record_id in erased else "missing"
            counts[status] = counts.get(status, 0) + 1
    return counts


def replay_from_ledger(ledger: Ledger, result: SpineResult) -> tuple[int, int, list[str]]:
    """Replay B3's committed decisions from the inputs the ledger still holds, each checked against its commitment.

    Returns the decisions reproduced, the committed decisions on record, and the records that could not be replayed.
    """
    committed = [r for r in ledger.records if r.tool_call_refs]  # an execution reference marks a committed decision
    cases: list[PacketCase] = []
    lost: list[str] = []
    for record in committed:
        held = [(digest, ledger.payloads.get(digest)) for digest in (record.input_hash, record.output_hash)]
        if any(stored is None or sha256_hex({"salt": stored[0], "payload": stored[1]}) != digest
               for digest, stored in held):
            lost.append(record.record_id)
            continue
        raw, row = (stored[1] for _, stored in held if stored is not None)
        cases.append(PacketCase(row["case_id"], raw, row["label"]))
    ids = {case.case_id for case in cases}
    outcomes = [o for o in result.outcomes["B3"] if o.committed and o.case_id in ids]
    reproduced, _ = replay_b3(cases, outcomes, core_policy(), result.seed, result.n_sims, make_base_portfolio())
    return reproduced, len(committed), lost


def export_jsonl(records: list[AATRecord]) -> str:
    """Transport-agnostic export: one canonical JSON record per line."""
    return "\n".join(canonical_json(r.model_dump()) for r in records)


def build_ledger(result: SpineResult, salt_seed: int = SALT_SEED,
                 clock: Optional[Callable[[], datetime]] = None) -> Ledger:
    """One record per B3 audit row; references derive from salted commitments, never from raw payloads."""
    package, raw = companion_package(), {c.case_id: c.raw for c in build_packet()}
    ledger = Ledger(retention_period=package.agent_control_file.audit.retention_period, salt_seed=salt_seed, clock=clock)
    for row in result.audit_rows:
        inp, out = ledger.commit(raw[row["case_id"]]), ledger.commit(row)
        ledger.append(input_hash=inp, output_hash=out, agent_id=package.agent_id, agent_version=package.agent_version,
                      policy_version=row["policy_version"], model_identifier=package.agent_control_file.vendor_model_id,
                      decision=row["status"], human_reviewer=None,
                      tool_call_refs=[f"exec:{inp[:16]}"] if row["committed"] else [],
                      context_refs=[f"state:{row['state_hash']}"], model_call_refs=[f"llm-call:{inp[:16]}"])
    return ledger


def main() -> None:
    result, clock = run_experiment(), DemoClock()
    ledger = build_ledger(result, clock=clock)
    records, anchor = ledger.records, ledger.head()
    print(f"AAT ledger | {records[0].agent_id} v{records[0].agent_version} | signatures: HMAC-SHA256 (text: ECDSA)")
    print(format_table([{"seq": r.seq, "record": r.record_id, "recorded_at": r.recorded_at, "decision": r.decision,
                         "prev_hash": r.prev_hash[:12], "row_hash": r.row_hash[:12]} for r in records]))
    print(f"\nanchor published outside the ledger: {anchor[0]} records, head {anchor[1][:12]}")
    print(f"verify: {verify_chain(records, anchor)}")
    flipped = records[5].model_copy(update={"decision": "allow"})
    print(f"flip record 5 to allow: {verify_chain(records[:5] + [flipped] + records[6:], anchor)}")
    rehashed = flipped.model_copy(update={"row_hash": sha256_hex(flipped.model_dump(exclude={"row_hash", "signature"}))})
    print(f"...and recompute its row_hash: {verify_chain(records[:5] + [rehashed] + records[6:], anchor)}")
    print(f"drop the last two records: {verify_chain(records[:-2], anchor)}")
    backdated = records[0].model_copy(update={"recorded_at": "2019-06-02T09:00:00Z"})
    print(f"backdate record 0 by seven years: {verify_chain([backdated] + records[1:], anchor)}")
    reproduced, committed, _ = replay_from_ledger(ledger, result)
    print(f"replay from the ledger: {reproduced}/{committed} committed decisions")

    retention, target = ledger.retention_period, records[0]
    request = ErasureRequest(record_id=target.record_id, row_hash=target.row_hash, ground="17(1)(a)",
                             request_ref="dsr-0001", requested_by="privacy-officer-01")
    by_agent = ErasureRequest(**{**request.model_dump(), "requested_by": target.agent_id})
    another = ErasureRequest(**{**request.model_dump(), "ground": "17(1)(d)"})
    two = ("privacy-officer-02", "compliance-officer-01")
    rows: list[dict[str, Any]] = []

    def attempt(label: str, asked: ErasureRequest, approvals: list[Approval]) -> None:
        status, reason, record = ledger.erase(asked, approvals)
        rows.append({"request": label, "on": record.recorded_at[:10], "decision": status, "reason": reason,
                     "record": record.seq})

    attempt("from the agent identity", by_agent, approve(by_agent, *two))
    attempt("inside retention", request, approve(request, *two))
    clock.move_to(retention_ends(target.recorded_at, retention) + timedelta(days=1))
    ledger.legal_holds.add(target.record_id)
    attempt("under a legal hold", request, approve(request, *two))
    ledger.legal_holds.discard(target.record_id)
    attempt("approved by the requester", request, approve(request, "privacy-officer-01", "compliance-officer-01"))
    attempt("one approver twice", request, approve(request, "compliance-officer-01", "compliance-officer-01"))
    attempt("approval of another request", request, approve(another, *two))
    attempt("two other approvers", request, approve(request, *two))
    print(f"\nerasure requests for record {target.seq} (recorded {target.recorded_at[:10]}, ground {request.ground}, "
          f"retention {retention}), each chained as a record:")
    print(format_table(rows))
    anchor = ledger.head()  # the producer re-publishes the anchor after every append, refusals and tombstone included
    print(f"\nchain after the requests: {verify_chain(ledger.records, anchor)} | payloads {verify_payloads(ledger)}")
    reproduced, committed, lost = replay_from_ledger(ledger, result)
    print(f"replay from the ledger: {reproduced}/{committed} committed decisions; not replayable: "
          + ", ".join(f"record {r.seq}" for r in ledger.records if r.record_id in lost))
    print("a tombstone proves that an erasure was decided and recorded;\n"
          "that no copy of a payload or its salt survives elsewhere is an operational property no hash can show")
    print("salts are seeded here for reproducible output; in production they are random and deleted with the payload")
    reparsed = [AATRecord.model_validate_json(line) for line in export_jsonl(ledger.records).splitlines()]
    print(f"JSON Lines export re-verified: {verify_chain(reparsed, anchor)[0]}")


if __name__ == "__main__":
    main()
