"""Chapter 13, Immutable audit: Agent Audit Trail as work-in-progress pattern (sec:aat): append-only, cryptographically linked storage.

Writes the execution-spine audit rows to an append-only SHA-256 hash chain of
AAT-style records with timestamps, salted payload commitments and per-record
signatures, verified against an anchor (record count and head hash) published to
a store outside the ledger. Notice the tamper caught at its index, the truncation
caught only by the anchor, and an erasure that leaves the chain valid while its
decision can no longer be replayed from the ledger alone.

The text does not say who may erase. Here a gate first checks the ledger against
the outside anchor and the clock against the newest record; a failure there is an
integrity incident, logged by kind, and nothing is written. Then it refuses a
request from an agent identity, one without an entitled assessment that the
Article 17(1) ground applies and no exception does, one inside a retention period
resting on a legal obligation (Article 17(3)(b), assumed here for the control
file's seven years), one under a legal hold, and one without two approvers other
than the requester, each bound to the request, its assessment and the retention
policy. Each decision is chained. An erasure is a tombstone (authorised), the
deletion, then a completion record once this ledger's store no longer holds the
payloads. Holds are placed and released as records. `verify_governance` checks
every tombstone against the same rules: a valid signature says who wrote a record,
not that the rules allowed it.

The chain fixes the order of its records and takes their times from the ledger's
clock, so a clock set ahead would make an erasure look due. A time authority
outside the producer's control therefore attests each write, bound to its place
in the chain and its committed evidence: a clock that strays from the attested
time, or a write the authority cannot attest, is an incident and nothing is
written. The gate decides on the stricter of the attested and the recorded times,
the deletion is checked the same way, and `verify_temporal_validity` checks the
attestations kept beside the chain against the verifier's own trusted authorities.
The ledger reads the demo's world clock and cannot set it; a clock set wrong is
the ledger given another clock. The authority here is simulated, offline;
`TrustedTimeProvider` is where an RFC 3161 time-stamping authority would sit.

Identities are opaque ids taken as authenticated, as in Chapter 12's dual control,
so this models dual control without establishing it cryptographically. HMAC-SHA256
stands in for the draft's ECDSA: a verifier needs the producer's key and could
forge with it. Extensions: the anchor store, the gate, its roles, the assessment,
the policy's legal basis, the holds, the completion record, the time authority,
and the demo clock, keys and seeded salts. Nothing here makes a deployment GDPR
compliant.
Run: python -m chapters.ch13_model_risk_sr26.ex08_aat_ledger
"""
from __future__ import annotations

import calendar
import copy
import hashlib
import hmac
import math
import re
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Any, Callable, Iterable, Literal, Mapping, Optional, Protocol, TypeVar

import numpy as np
from pydantic import BaseModel, Field, model_validator

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import (
    VALIDATOR_VERSION,
    SpineResult,
    build_packet,
    policy_version,
    run_experiment,
    state_hash,
)

from ._canonical import canonical_json, sha256_hex
from ._table import format_table
from .ex05_three_file_governance import companion_package

GENESIS = "0" * 64
TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"  # one fixed UTC format, so the text order of two timestamps is their time order
# Illustrative, not from the text: a demo key, a seeded salt source and a clock that starts on 2 June 2026 and ticks
# a minute per reading, so runs repeat. In production the key lives in an HSM, salts are random and the time comes
# from a trusted UTC source. A salt keeps a commitment from being guessed; deleting it with the payload means the
# commitment can no longer be opened, and destroys no copy of the payload held anywhere else.
DEMO_SIGNING_KEY = b"ch13-demo-key-not-a-secret"
# The time authority's own demo key, which the producer does not hold; in production, the authority's certificate.
DEMO_TIME_KEY = b"ch13-demo-time-authority-key-not-a-secret"
TIME_AUTHORITY_ID = "time-authority-01"
TRUSTED_TIME_AUTHORITIES: Mapping[str, bytes] = MappingProxyType({TIME_AUTHORITY_ID: DEMO_TIME_KEY})
SALT_SEED = 1308
DEMO_START = datetime(2026, 6, 2, 9, 0, tzinfo=timezone.utc)
# Illustrative roles (opaque ids, an extension). No agent identity holds any of them, and the assessor neither
# requests nor approves.
ERASURE_ROLES: dict[str, frozenset[str]] = {
    "privacy-officer-01": frozenset({"request", "approve"}),
    "privacy-officer-02": frozenset({"request", "approve"}),
    "compliance-officer-01": frozenset({"approve"}),
    "legal-counsel-01": frozenset({"assess", "hold"}),
}
REQUESTERS, APPROVERS, ASSESSORS, HOLD_OFFICERS = (
    frozenset(who for who, roles in ERASURE_ROLES.items() if role in roles)
    for role in ("request", "approve", "assess", "hold"))
Ground = Literal["17(1)(a)", "17(1)(b)", "17(1)(c)", "17(1)(d)", "17(1)(e)", "17(1)(f)"]  # the grounds of GDPR Art. 17(1)
Exemption = Literal["17(3)(a)", "17(3)(b)", "17(3)(c)", "17(3)(d)", "17(3)(e)"]  # the exceptions of GDPR Art. 17(3)
# Governance records are the evidence of what was decided; they are kept under their own retention, not erased here.
NOT_ERASABLE = ("tombstone", "erasure_refused", "erasure_completed", "legal_hold_placed", "legal_hold_released")
OPAQUE_ID = r"^[a-z0-9-]{1,64}$"  # people appear by opaque id, never by name
REFERENCE = r"^[a-z]{2,12}-[0-9]{4,12}$"  # a register number: a prefix and digits, never free text
HEX64 = r"^[0-9a-f]{64}$"
GATE_ID = "erasure-gate"  # the identity that records erasure decisions, so none is attributed to the agent
HOLD_REGISTER_ID = "legal-hold-register"
# The example's illustrative assumption, not the text's and not a rule of GDPR: the control file's period rests on a
# legal obligation to keep these records (Art. 17(3)(b)), one of the five exceptions of Art. 17(3); a policy may name
# any of them. A period with no legal basis is internal policy and refuses nothing.
ASSUMED_BASIS = {"policy_id": "aat-records", "version": "1", "legal_basis": "17(3)(b)",
                 "basis_ref": "assumed-record-keeping-obligation"}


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


class RetentionPolicy(BaseModel):
    """How long the ledger keeps a record, and the Article 17(3) exception that period rests on, if any."""

    model_config = {"extra": "forbid", "frozen": True}

    policy_id: str = Field(pattern=OPAQUE_ID)
    version: str = Field(pattern=OPAQUE_ID)
    retention_period: str
    legal_basis: Optional[Exemption]  # None: internal policy, which cannot by itself refuse a valid request
    basis_ref: Optional[str] = Field(pattern=OPAQUE_ID)  # the controller's register entry for that obligation

    @model_validator(mode="after")
    def readable(self) -> "RetentionPolicy":
        retention_ends(DEMO_START.strftime(TIME_FORMAT), self.retention_period)  # an unreadable period raises
        if (self.legal_basis is None) != (self.basis_ref is None):
            raise ValueError("a legal basis needs a register reference, and a reference a basis")
        return self

    def digest(self) -> str:
        return sha256_hex(self.model_dump())


class ErasureRequest(BaseModel):
    """What a request must show: the record and its row hash, the Article 17(1) ground, an opaque reference, the requester."""

    model_config = {"extra": "forbid", "frozen": True}

    record_id: str = Field(pattern=r"^aat-[0-9a-f]{12}$")
    row_hash: str = Field(pattern=HEX64)
    ground: Ground
    request_ref: str = Field(pattern=REFERENCE)  # never the data subject's name
    requested_by: str = Field(pattern=OPAQUE_ID)

    def digest(self) -> str:
        return sha256_hex(self.model_dump())


class Assessment(BaseModel):
    """The controller's legal assessment of one request: does its ground apply, and does an Article 17(3) exception."""

    model_config = {"extra": "forbid", "frozen": True}

    request_hash: str = Field(pattern=HEX64)
    assessor: str = Field(pattern=OPAQUE_ID)
    ground_applies: bool
    exception: Optional[Exemption]
    assessment_ref: str = Field(pattern=REFERENCE)

    def digest(self) -> str:
        return sha256_hex(self.model_dump())


class Approval(BaseModel):
    """One approver's approval of one case, by the case's hash."""

    model_config = {"extra": "forbid", "frozen": True}

    approver: str = Field(pattern=OPAQUE_ID)
    case_hash: str = Field(pattern=HEX64)


def case_digest(request: ErasureRequest, assessment: Assessment, policy: RetentionPolicy) -> str:
    """What an approver approves: the request, its assessment and the retention policy, together."""
    return sha256_hex({"request": request.digest(), "assessment": assessment.digest(), "policy": policy.digest()})


def approve(case_hash: str, *approvers: str) -> list[Approval]:
    """The approvals of these approvers, each bound to this case."""
    return [Approval(approver=approver, case_hash=case_hash) for approver in approvers]


Checked = TypeVar("Checked", RetentionPolicy, ErasureRequest, Assessment, Approval)


def checked(model: type[Checked], value: Any) -> Checked:
    """Validate again: `model_copy` and assignment skip a model's validation."""
    return model.model_validate(value.model_dump() if isinstance(value, BaseModel) else value)


def sign(key: bytes, row_hash: str) -> str:
    """Per-record signature over the row hash (HMAC stand-in for ECDSA)."""
    return hmac.new(key, row_hash.encode("ascii"), hashlib.sha256).hexdigest()


class DemoClock:
    """Reproducible UTC time: a minute per reading, moved forward only by `move_to`."""

    def __init__(self, start: datetime = DEMO_START, tick: timedelta = timedelta(minutes=1)) -> None:
        self._next, self._tick, self._last = start, tick, start

    def __call__(self) -> datetime:
        now, self._next = self._next, self._next + self._tick
        self._last = now
        return now

    def current(self) -> datetime:
        """The time now, without moving on: the last reading, or where `move_to` set it."""
        return self._last

    def move_to(self, when: datetime) -> None:
        if when < self._next:
            raise ValueError("the clock does not run backwards")
        self._next = self._last = when


class ClockReading:
    """The producer's clock as `build_ledger` gives it: it reads the world's demo clock and has no way to set it.
    Each reading is a minute of demo time, as each write is, and the time authority sees it pass too; a producer's
    clock set wrong is the ledger given another clock, which the authority does not follow."""

    def __init__(self, world: DemoClock) -> None:
        self._world = world

    def __call__(self) -> datetime:
        return self._world()


class TimeAttestation(BaseModel):
    """A time authority's signed statement that it saw `bound` at `attested_at`, give or take `uncertainty_s`,
    in answer to `nonce`: the core of an RFC 3161 timestamp token, without its ASN.1 and certificates."""

    model_config = {"extra": "forbid", "frozen": True}

    authority: str = Field(pattern=OPAQUE_ID)
    attested_at: str = Field(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z$")
    uncertainty_s: int = Field(ge=0)
    nonce: str = Field(pattern=r"^[0-9a-f]{32}$")
    bound: str = Field(pattern=HEX64)
    signature: str = Field(pattern=HEX64)

    def digest(self) -> str:
        return sha256_hex(self.model_dump(exclude={"signature"}))

    def time(self) -> datetime:
        return datetime.strptime(self.attested_at, TIME_FORMAT).replace(tzinfo=timezone.utc)

    def earliest(self) -> datetime:
        return self.time() - timedelta(seconds=self.uncertainty_s)

    def latest(self) -> datetime:
        return self.time() + timedelta(seconds=self.uncertainty_s)


class TrustedTimeProvider(Protocol):
    """What the ledger asks of a time authority. In a deployment an RFC 3161 time-stamping authority fills this seam
    (request a token over `bound` with `nonce`, verify its certificate chain); nothing here calls one."""

    def attest(self, bound: str, nonce: str) -> TimeAttestation: ...


class DeterministicTimeAuthority:
    """Stands in, offline and reproducibly, for a time authority outside the producer's control (an extension). It
    reads the demo's world clock without moving it on, and signs with a key the producer does not hold. `available`
    False stands for an authority that cannot be reached."""

    def __init__(self, world: DemoClock, key: bytes = DEMO_TIME_KEY, authority: str = TIME_AUTHORITY_ID,
                 uncertainty_s: int = 1) -> None:
        self.world, self._key, self.authority, self.uncertainty_s = world, key, authority, uncertainty_s
        self.available = True

    def attest(self, bound: str, nonce: str) -> TimeAttestation:
        if not self.available:
            raise ConnectionError("time authority unreachable")
        fields = {"authority": self.authority, "attested_at": self.world.current().astimezone(timezone.utc)
                  .strftime(TIME_FORMAT), "uncertainty_s": self.uncertainty_s, "nonce": nonce, "bound": bound}
        return TimeAttestation(**fields, signature=sign(self._key, sha256_hex(fields)))


class TemporalPolicy(BaseModel):
    """How far the ledger's clock may stray from attested time (delta), and the largest uncertainty (epsilon) an
    attestation may state."""

    model_config = {"extra": "forbid", "frozen": True}

    max_skew_s: int = Field(default=120, ge=0)
    max_uncertainty_s: int = Field(default=60, ge=0)


def time_binding(prev_hash: str, seq: int, input_hash: str) -> str:
    """What a record's time attestation binds to: its place in the chain and its committed evidence. The gate's
    attestation is taken before it decides, so it cannot bind the outcome; that the outcome follows from the evidence
    is the governance check's to judge."""
    return sha256_hex({"prev_hash": prev_hash, "seq": seq, "input_hash": input_hash})


def span(gap: timedelta) -> str:
    return f"{gap.days} days" if gap >= timedelta(days=1) else f"{int(gap.total_seconds())} s"


def attestation_problem(attestation: TimeAttestation, local: datetime, temporal: TemporalPolicy,
                        keys: Mapping[str, bytes], bound: Optional[str] = None, nonce: Optional[str] = None,
                        previous: Optional[TimeAttestation] = None) -> Optional[str]:
    """Why an attestation does not establish the time of a write the ledger's clock put at `local`, or None:
    the uncertainty epsilon and the skew delta allowed on both sides, |local - attested| <= epsilon + delta."""
    key = keys.get(attestation.authority)
    if key is None or not hmac.compare_digest(sign(key, attestation.digest()), attestation.signature):
        return "the time attestation is not signed by a trusted authority"
    if bound is not None and attestation.bound != bound:
        return "the time attestation is bound to another record"
    if nonce is not None and attestation.nonce != nonce:
        return "the time attestation answers another request"
    if attestation.uncertainty_s > temporal.max_uncertainty_s:
        return f"the time attestation is uncertain by {attestation.uncertainty_s} s, above the policy's limit"
    gap = local.astimezone(timezone.utc) - attestation.time()
    if abs(gap) > timedelta(seconds=attestation.uncertainty_s + temporal.max_skew_s):
        return f"the clock reads {span(abs(gap))} {'ahead of' if gap > timedelta(0) else 'behind'} the attested time"
    if previous is not None and attestation.latest() < previous.earliest():
        return "the attested time is earlier than the record before"
    return None


def record_time_problem(record: AATRecord, attestation: Optional[TimeAttestation], temporal: TemporalPolicy,
                        keys: Mapping[str, bytes]) -> Optional[str]:
    """Why a written record's time is not established by the attestation kept for it, or None."""
    if attestation is None:
        return "no time attestation"
    local = datetime.strptime(record.recorded_at, TIME_FORMAT).replace(tzinfo=timezone.utc)
    return attestation_problem(checked(TimeAttestation, attestation), local, temporal, keys,
                               time_binding(record.prev_hash, record.seq, record.input_hash))


def retention_ends(recorded_at: Any, period: str) -> datetime:
    """When a record's retention ends: its time (a timestamp or an aware datetime) plus whole years or months ("7y",
    "6m"); anything else raises."""
    match = re.fullmatch(r"([1-9][0-9]{0,2})([ym])", period)
    if match is None:
        raise ValueError(f"unreadable retention period {period!r}")
    months = int(match.group(1)) * (12 if match.group(2) == "y" else 1)
    start = (recorded_at.astimezone(timezone.utc) if isinstance(recorded_at, datetime)
             else datetime.strptime(recorded_at, TIME_FORMAT).replace(tzinfo=timezone.utc))
    years, month0 = divmod(start.month - 1 + months, 12)
    year, month = start.year + years, month0 + 1
    return start.replace(year=year, month=month, day=min(start.day, calendar.monthrange(year, month)[1]))


class IntegrityError(RuntimeError):
    """The ledger cannot be trusted for a write: no outside anchor, a chain that does not match it, a clock behind it."""


class AnchorStore:
    """Simulates, in the same process, a store outside the producer's control (an extension). It keeps every anchor
    published to it and accepts a new one only if the chain still holds the last one at its place, so an anchor never
    moves back."""

    def __init__(self) -> None:
        self._anchors: list[tuple[int, str]] = []

    def publish(self, records: list[AATRecord]) -> tuple[int, str]:
        if self._anchors:
            count, head = self._anchors[-1]
            if count and (len(records) < count or records[count - 1].row_hash != head):
                raise IntegrityError("the chain no longer holds the last published anchor")
        anchor = (len(records), records[-1].row_hash if records else GENESIS)
        self._anchors.append(anchor)
        return anchor

    def latest(self) -> tuple[int, str]:
        if not self._anchors:
            raise LookupError("no anchor published")
        return self._anchors[-1]


def ref(record: AATRecord, kind: str) -> Optional[str]:
    """The id a record names in its context references under `kind` ("record", "tombstone", "hold")."""
    return next((r.split(":", 1)[1] for r in record.context_refs if r.startswith(f"{kind}:")), None)


def active_holds(records: list[AATRecord]) -> dict[str, frozenset[str]]:
    """Each record under legal hold after these records, with the references of its holds not yet released."""
    held: dict[str, set[str]] = {}
    for record in records:
        target, hold = ref(record, "record") or "", ref(record, "hold") or ""
        if record.decision == "legal_hold_placed":
            held.setdefault(target, set()).add(hold)
        elif record.decision == "legal_hold_released":
            held.get(target, set()).discard(hold)
    return {target: frozenset(holds) for target, holds in held.items() if holds}


def holds_in(records: list[AATRecord]) -> frozenset[str]:
    """The records under legal hold after these records."""
    return frozenset(active_holds(records))


class Ledger:
    """Append-only record chain, an erasable store of salted payloads, the retention policy it was built with, the
    outside store it publishes anchors to, the time authority that attests each write, with the attestations kept
    beside the chain, and a log of integrity incidents kept off the chain. An educational reference: in memory, with
    one writer at a time and no locking or persistence. Without a time authority nothing can be written."""

    def __init__(self, *, policy: RetentionPolicy, anchors: AnchorStore,
                 time_authority: Optional[TrustedTimeProvider] = None,
                 trusted_authorities: Optional[Mapping[str, bytes]] = None, temporal: Optional[TemporalPolicy] = None,
                 key: bytes = DEMO_SIGNING_KEY, salt_seed: int = SALT_SEED,
                 clock: Optional[Callable[[], datetime]] = None) -> None:
        self._policy = checked(RetentionPolicy, policy)
        self.anchors = anchors
        self.records: list[AATRecord] = []
        self.payloads: dict[str, tuple[str, Any]] = {}
        self.attestations: dict[int, TimeAttestation] = {}  # by record seq; signed by the authority, not the producer
        self.incidents: list[str] = []  # kinds only, never request contents; a separate security log in production
        self.clock = clock if clock is not None else DemoClock()
        self.time_authority = time_authority
        self._trusted = dict(TRUSTED_TIME_AUTHORITIES if trusted_authorities is None else trusted_authorities)
        self._temporal = checked(TemporalPolicy, temporal if temporal is not None else TemporalPolicy())
        self._key = key
        self._rng = np.random.default_rng(salt_seed)
        self._nonces = np.random.default_rng([salt_seed, 1])  # apart from the salts, so they do not move

    @property
    def policy(self) -> RetentionPolicy:
        """From the agent control file and the controller's register when the ledger is built; no caller chooses it."""
        return self._policy

    @property
    def trusted_authorities(self) -> Mapping[str, bytes]:
        """The time authorities whose attestations the gate accepts, fixed when the ledger is built. A verifier keeps
        its own: `verify_temporal_validity` never takes them from the ledger it checks."""
        return MappingProxyType(self._trusted)

    @property
    def temporal(self) -> TemporalPolicy:
        return self._temporal

    def seal(self, payload: Any) -> tuple[str, tuple[str, Any]]:
        """A payload's salted hash and what the store would keep, without storing it yet."""
        salt, payload = self._rng.bytes(16).hex(), copy.deepcopy(payload)  # the store's own copy, not the caller's
        return sha256_hex({"salt": salt, "payload": payload}), (salt, payload)

    def commit(self, payload: Any) -> str:
        """Store a payload under a salted hash; the chain only ever sees the hash."""
        digest, sealed = self.seal(payload)
        self.payloads[digest] = sealed
        return digest

    def attest(self, local: datetime, bound: str) -> TimeAttestation:
        """The time authority's attestation of a write the ledger's clock puts at `local`, checked against the trusted
        keys, the binding, a fresh nonce and the temporal policy. Anything else, the authority unreachable included,
        is an incident and raises: the local clock is never used in its place."""
        if self.time_authority is None:
            return self._admitted(None, local, bound, None, "no time authority")
        nonce = self._nonces.bytes(16).hex()
        try:
            attestation = checked(TimeAttestation, self.time_authority.attest(bound, nonce))
        except Exception as error:
            return self._admitted(None, local, bound, nonce, f"no time attestation ({type(error).__name__})")
        return self._admitted(attestation, local, bound, nonce)

    def _admitted(self, attestation: Optional[TimeAttestation], local: datetime, bound: str, nonce: Optional[str],
                  problem: Optional[str] = None) -> TimeAttestation:
        """The attestation, if it establishes the time of the next record; otherwise log an incident and raise."""
        if problem is None and attestation is not None:
            try:
                problem = attestation_problem(attestation, local, self.temporal, self.trusted_authorities, bound,
                                              nonce, self.attestations.get(len(self.records) - 1))
            except Exception as error:
                problem = f"no time attestation ({type(error).__name__})"
        if problem or attestation is None:
            problem = problem or "no time attestation"
            self.incidents.append(problem)
            raise IntegrityError(problem)
        return attestation

    def opened(self, digest: str) -> Any:
        """The payload under a commitment if this store holds it unaltered, else None."""
        stored = self.payloads.get(digest)
        if stored is None or sha256_hex({"salt": stored[0], "payload": stored[1]}) != digest:
            return None
        return stored[1]

    def forget(self, digest: str) -> None:
        """Remove one payload and its salt from this store; removing it twice is harmless."""
        self.payloads.pop(digest, None)

    def append(self, at: Optional[datetime] = None, attestation: Optional[TimeAttestation] = None,
               **fields: Any) -> AATRecord:
        """Link to the previous row, stamp the time in UTC, derive the record id from content, hash and sign, once
        the time authority has attested the time (`attestation`, if the caller already holds one for this record)."""
        when = at if at is not None else self.clock()
        if not isinstance(when, datetime) or when.tzinfo is None:
            raise ValueError(f"a record's time needs a time zone, got {when!r}")
        stamp = when.astimezone(timezone.utc).strftime(TIME_FORMAT)
        if self.records and stamp < self.records[-1].recorded_at:
            raise ValueError(f"{stamp} is earlier than the newest record")
        body = {"seq": len(self.records), "tombstone_for": None, **fields, "recorded_at": stamp,
                "prev_hash": self.records[-1].row_hash if self.records else GENESIS}
        bound = time_binding(body["prev_hash"], body["seq"], body["input_hash"])
        attestation = self.attest(when, bound) if attestation is None else self._admitted(attestation, when, bound, None)
        body["record_id"] = "aat-" + sha256_hex(body)[:12]
        row_hash = sha256_hex(body)
        record = AATRecord(**body, row_hash=row_hash, signature=sign(self._key, row_hash))
        self.records.append(record)
        self.attestations[record.seq] = attestation
        return record

    def next_binding(self, input_hash: str) -> str:
        """What the next record's time attestation will bind to, given its committed evidence."""
        return time_binding(self.records[-1].row_hash if self.records else GENESIS, len(self.records), input_hash)

    def head(self) -> tuple[int, str]:
        """This ledger's own record count and last row hash: what the producer publishes, not what a verifier trusts."""
        return len(self.records), self.records[-1].row_hash if self.records else GENESIS

    def publish_anchor(self) -> tuple[int, str]:
        return self.anchors.publish(self.records)

    def find(self, record_id: str) -> Optional[AATRecord]:
        return next((r for r in self.records if r.record_id == record_id), None)

    def knows(self, who: str) -> bool:
        """An identity with an erasure role, or one that wrote to this ledger; any other id is never chained."""
        return who in ERASURE_ROLES or any(r.agent_id == who for r in self.records)

    @property
    def legal_holds(self) -> frozenset[str]:
        """Read from the hold records on the chain, never kept beside it."""
        return holds_in(self.records)

    def verify(self) -> tuple[bool, Optional[int], str]:
        """The chain against the latest anchor in the outside store, never against its own head; errors fail closed."""
        try:
            anchor = self.anchors.latest()
        except Exception as error:
            return False, None, f"no outside anchor ({type(error).__name__})"
        return verify_chain(self.records, anchor, self._key)

    def integrity_problem(self, now: Any) -> Optional[str]:
        """What forbids any write: a chain that does not match its outside anchor, or a clock without a time zone or
        behind the newest record."""
        intact, _, why = self.verify()
        if not intact:
            return f"ledger does not verify: {why}"
        if not isinstance(now, datetime) or now.tzinfo is None:
            return "the clock has no time zone"
        if self.records and now.astimezone(timezone.utc).strftime(TIME_FORMAT) < self.records[-1].recorded_at:
            return "the clock reads earlier than the newest record"
        return None

    def _now(self) -> datetime:
        """The clock's reading, if the ledger may be written to now; otherwise log an incident and raise."""
        now = self.clock()
        problem = self.integrity_problem(now)
        if problem:
            self.incidents.append(problem)
            raise IntegrityError(problem)
        return now

    def _chain(self, now: datetime, decision: str, agent_id: str, evidence: Any, outcome: Any,
               reviewer: Optional[str], refs: list[str], tombstone_for: Optional[str] = None, *,
               sealed: Optional[tuple[str, tuple[str, Any]]] = None,
               attestation: Optional[TimeAttestation] = None) -> AATRecord:
        """Append one governance record, store its payloads once it is written, and publish the new anchor."""
        (inp, kept_in), (out, kept_out) = sealed or self.seal(evidence), self.seal(outcome)
        record = self.append(at=now, attestation=attestation, input_hash=inp, output_hash=out, agent_id=agent_id,
                             agent_version="1", policy_version=f"{self.policy.policy_id}@{self.policy.version}",
                             model_identifier="none", decision=decision, human_reviewer=reviewer, tool_call_refs=[],
                             context_refs=refs, model_call_refs=[], tombstone_for=tombstone_for)
        self.payloads[inp], self.payloads[out] = kept_in, kept_out
        self.publish_anchor()
        return record

    def erase(self, request: ErasureRequest, assessment: Optional[Assessment],
              approvals: Iterable[Approval]) -> tuple[str, str, AATRecord]:
        """Chain the gate's decision on a well-formed request about a record of this ledger: a refusal, or a tombstone
        followed by the deletion and its completion record. The time authority attests the decision's time before the
        gate decides. A malformed request, an integrity problem, an unknown identity, an unknown record or a decision
        whose time cannot be attested is logged as an incident, by kind only, and raises before anything is written.
        If the completion's time cannot be attested, it raises after the tombstone, with nothing deleted, and
        `complete_erasures` finishes later."""
        try:
            request = checked(ErasureRequest, request)
            assessment = None if assessment is None else checked(Assessment, assessment)
            approvals = tuple(checked(Approval, a) for a in approvals)
        except Exception as error:
            self.incidents.append(f"malformed erasure request ({type(error).__name__})")
            raise
        now = self._now()
        named = [request.requested_by, *(a.approver for a in approvals), *([assessment.assessor] if assessment else [])]
        if not all(self.knows(who) for who in named):
            self.incidents.append("erasure request naming an identity this ledger does not know")
            raise PermissionError("the request names an identity this ledger does not know")
        target = self.find(request.record_id)
        if target is None:
            self.incidents.append("erasure request for a record this ledger does not hold")
            raise KeyError(f"{request.record_id}: no such record")
        evidence = {"erasure_request": request.model_dump(),
                    "assessment": None if assessment is None else assessment.model_dump(),
                    "approvals": [a.model_dump() for a in approvals]}
        sealed = self.seal(evidence)
        attestation = self.attest(now, self.next_binding(sealed[0]))  # before the decision, which it is part of
        status, reason = authorize_erasure(self, request, assessment, approvals, now, attestation)
        allowed = status == "allow"
        record = self._chain(now, "tombstone" if allowed else "erasure_refused", GATE_ID, evidence,
                             {"status": status, "reason": reason, "policy": self.policy.model_dump()},
                             ",".join(a.approver for a in approvals) if allowed else None,
                             [f"record:{target.record_id}", f"requested-by:{request.requested_by}"],
                             target.record_id if allowed else None, sealed=sealed, attestation=attestation)
        if allowed:
            self.complete_erasures()
        return status, reason, record

    def complete_erasures(self) -> list[AATRecord]:
        """Finish each tombstone not yet completed: check the ledger and the clock, check the tombstone against the
        rules by its recorded time and by its attested time, have the completion's time attested, delete the payloads
        it authorised, check that this store no longer holds them, then chain the completion. A tombstone that breaks
        the rules by either time deletes nothing and is an incident, logged once; a record held since its tombstone
        waits, and `release_hold` finishes it; without an attested time nothing is deleted. After a failure part-way,
        a second run finishes what is pending and records nothing twice."""
        done = {ref(r, "tombstone") for r in self.records if r.decision == "erasure_completed"}
        completed: list[AATRecord] = []
        for tombstone in [r for r in self.records if r.decision == "tombstone" and r.record_id not in done]:
            now = self._now()
            if tombstone_problem(self, tombstone) or tombstone_time_problem(self, tombstone, self.temporal,
                                                                             self.trusted_authorities):
                incident = f"tombstone at record {tombstone.seq} breaks the rules; nothing deleted"
                if incident not in self.incidents:
                    self.incidents.append(incident)
                continue
            if tombstone.tombstone_for in self.legal_holds:
                continue
            target = self.find(tombstone.tombstone_for or "")
            assert target is not None  # tombstone_problem found it
            digests = (target.input_hash, target.output_hash)
            evidence = {"tombstone": tombstone.record_id, "deleted": list(digests)}
            sealed = self.seal(evidence)
            attestation = self.attest(now, self.next_binding(sealed[0]))  # before anything is deleted
            for digest in digests:
                self.forget(digest)
            if any(digest in self.payloads for digest in digests):
                self.incidents.append(f"deletion not verified for the tombstone at record {tombstone.seq}")
                raise IntegrityError(f"deletion not verified for the tombstone at record {tombstone.seq}")
            completed.append(self._chain(
                now, "erasure_completed", GATE_ID, evidence, {"status": "deleted from this ledger's payload store"},
                None, [f"record:{target.record_id}", f"tombstone:{tombstone.record_id}"], sealed=sealed,
                attestation=attestation))
        return completed

    def place_hold(self, record_id: str, by: str, hold_ref: str) -> AATRecord:
        return self._hold("legal_hold_placed", record_id, by, hold_ref)

    def release_hold(self, record_id: str, by: str, hold_ref: str) -> AATRecord:
        """Release one hold, then finish any erasure that was waiting for it. If finishing fails (a completion whose
        time cannot be attested, a deletion not verified), it raises after the release is written."""
        record = self._hold("legal_hold_released", record_id, by, hold_ref)
        self.complete_erasures()
        return record

    def _hold(self, decision: str, record_id: str, by: str, hold_ref: str) -> AATRecord:
        """Chain a hold placed or released by an entitled officer; anything else raises before a record is written."""
        if by not in HOLD_OFFICERS or re.fullmatch(REFERENCE, hold_ref) is None:
            self.incidents.append("hold change by an identity without the hold role or with an unreadable reference")
            raise PermissionError("only an entitled officer changes a hold, under an opaque reference")
        target = self.find(record_id)
        if target is None or target.decision in NOT_ERASABLE:
            raise KeyError(f"{record_id}: no record that a hold can cover")
        placing = decision == "legal_hold_placed"
        if (hold_ref in active_holds(self.records).get(record_id, frozenset())) == placing:
            raise ValueError("that hold is already placed" if placing else "no such hold on the record")
        return self._chain(self._now(), decision, HOLD_REGISTER_ID, {"record_id": record_id, "hold_ref": hold_ref},
                           {"status": decision}, by, [f"record:{record_id}", f"hold:{hold_ref}"])


def erasure_rules(request: ErasureRequest, assessment: Optional[Assessment], approvals: list[Approval],
                  policy: RetentionPolicy, target: AATRecord, held: bool, now: datetime,
                  started: datetime) -> Optional[str]:
    """The rules a request must pass, as the reason to refuse it or None; the gate and `verify_governance` share them.
    `now` is when the decision is made and `started` when the target's retention began. The gate passes the earlier
    of the decision's attested time, less its uncertainty, and the clock's, and the later of the target's attested
    time, plus its uncertainty, and its own timestamp: neither clock's error counts towards an erasure."""
    approvers, ends = [a.approver for a in approvals], retention_ends(started, policy.retention_period)
    if request.requested_by not in REQUESTERS:
        return f"{request.requested_by} may not request an erasure"
    if (assessment is None or assessment.request_hash != request.digest() or assessment.assessor not in ASSESSORS
            or not assessment.ground_applies):
        return f"no entitled assessment that {request.ground} applies"
    if assessment.exception is not None:
        return f"assessed exception {assessment.exception} applies"
    if policy.legal_basis is not None and now < ends:
        return f"retention obligation ({policy.legal_basis}) until {ends:%Y-%m-%d}"
    if held:
        return "under legal hold"
    if any(a.case_hash != case_digest(request, assessment, policy) for a in approvals):
        return "an approval names another case"
    if request.requested_by in approvers:
        return "the requester approved their own request"
    if len(approvers) < 2 or len(set(approvers)) != len(approvers) or not APPROVERS.issuperset(approvers):
        return "needs two distinct entitled approvers"
    return None


def authorize_erasure(ledger: Ledger, request: ErasureRequest, assessment: Optional[Assessment],
                      approvals: Iterable[Approval], now: datetime,
                      attestation: Optional[TimeAttestation] = None) -> tuple[str, str]:
    """Who may erase, and what they must show: a ledger that matches its outside anchor, a clock not behind it and
    within the policy's skew of a trusted authority's attested time, an erasable record named by its row hash whose
    payloads it still holds and whose own time its attestation establishes, then `erasure_rules` at the stricter of
    the attested and the recorded times. The local clock alone authorises nothing. `erase` has already checked that
    the attestation binds to this decision's evidence and answers its nonce. Any error rejects, with the error's kind
    only."""
    try:
        request, approvals = checked(ErasureRequest, request), [checked(Approval, a) for a in approvals]
        assessment = None if assessment is None else checked(Assessment, assessment)
        problem = ledger.integrity_problem(now)
        if problem:
            return "reject", problem
        if attestation is None:
            return "reject", "no attested time"
        attestation = checked(TimeAttestation, attestation)
        problem = attestation_problem(attestation, now, ledger.temporal, ledger.trusted_authorities)
        if problem:
            return "reject", problem
        target = ledger.find(request.record_id)
        if target is None or target.row_hash != request.row_hash or target.decision in NOT_ERASABLE:
            return "reject", "the request does not name an erasable record by its row hash"
        if any(r.decision == "tombstone" and r.tombstone_for == target.record_id and not tombstone_problem(ledger, r)
               and not tombstone_time_problem(ledger, r, ledger.temporal, ledger.trusted_authorities)
               for r in ledger.records):
            return "reject", "an erasure of this record is already authorised"
        if not all(digest in ledger.payloads for digest in (target.input_hash, target.output_hash)):
            return "reject", "payloads already erased or never stored"
        started = ledger.attestations.get(target.seq)
        problem = record_time_problem(target, started, ledger.temporal, ledger.trusted_authorities)
        if problem or started is None:
            return "reject", f"the record's own time is not established ({problem})"
        recorded = datetime.strptime(target.recorded_at, TIME_FORMAT).replace(tzinfo=timezone.utc)
        reason = erasure_rules(request, assessment, approvals, ledger.policy, target,
                               target.record_id in ledger.legal_holds, min(attestation.earliest(), now),
                               max(started.latest(), recorded))
        return ("reject", reason) if reason else ("allow", f"approved by {', '.join(a.approver for a in approvals)}")
    except Exception as error:
        return "reject", f"error: {type(error).__name__}"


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
        return False, index, type(error).__name__  # the kind only: an error's text may carry what it was given


def verify_payloads(ledger: Ledger) -> dict[str, int]:
    """Each committed payload is intact, erased (tombstone and completion), pending erasure, missing, altered, or held
    again after its erasure was completed, which is an incident."""
    authorised = {r.tombstone_for for r in ledger.records if r.decision == "tombstone"}
    completed = {ref(r, "record") for r in ledger.records if r.decision == "erasure_completed"}
    counts: dict[str, int] = {}
    for record in ledger.records:
        erased, pending = record.record_id in completed, record.record_id in authorised
        for digest in (record.input_hash, record.output_hash):
            if digest not in ledger.payloads:
                status = "erased" if erased else "erasure pending" if pending else "missing"
            elif ledger.opened(digest) is None:
                status = "altered"
            else:
                status = "held after its erasure" if erased else "erasure pending" if pending else "match"
            counts[status] = counts.get(status, 0) + 1
    return counts


def tombstone_problem(ledger: Ledger, tombstone: AATRecord) -> Optional[str]:
    """Why a tombstone is not evidence of an authorised erasure, from what the ledger committed, or None."""
    try:
        evidence, outcome = ledger.opened(tombstone.input_hash), ledger.opened(tombstone.output_hash)
        if evidence is None or outcome is None:
            return "its evidence is missing or altered"
        if tombstone.agent_id != GATE_ID or outcome.get("status") != "allow":
            return "it is not the gate's record of an allowed erasure"
        request = checked(ErasureRequest, evidence["erasure_request"])
        assessment = None if evidence["assessment"] is None else checked(Assessment, evidence["assessment"])
        approvals = [checked(Approval, a) for a in evidence["approvals"]]
        target = ledger.find(request.record_id)
        if (target is None or target.seq >= tombstone.seq or target.row_hash != request.row_hash
                or target.decision in NOT_ERASABLE or tombstone.tombstone_for != target.record_id):
            return "it does not name an erasable earlier record by its row hash"
        if outcome.get("policy") != ledger.policy.model_dump():
            return "it names another retention policy"
        when = datetime.strptime(tombstone.recorded_at, TIME_FORMAT).replace(tzinfo=timezone.utc)
        held = target.record_id in holds_in(ledger.records[:tombstone.seq])
        started = datetime.strptime(target.recorded_at, TIME_FORMAT).replace(tzinfo=timezone.utc)
        return erasure_rules(request, assessment, approvals, ledger.policy, target, held, when, started)
    except Exception as error:
        return f"its evidence does not parse ({type(error).__name__})"


def verify_governance(ledger: Ledger) -> list[str]:
    """Check, from what the ledger committed, every tombstone against the gate's rules, every completion against its
    tombstone and the holds in force, and every hold change against the hold role and the holds before it. A
    signature says who wrote a record, not that the rules allowed it: this check is about the second. It judges by
    the records' own times; a tombstone whose attested time does not allow it, which `verify_temporal_validity`
    reports, is not counted as its record's erasure, so a later valid one is not a second."""
    findings: list[str] = []
    tombstoned: dict[str, str] = {}  # valid tombstone id -> record it erases
    counted: set[str] = set()  # records with a tombstone valid by the rules and by attested time
    completed: set[str] = set()
    for record in ledger.records:
        why: Optional[str] = None
        if record.decision == "tombstone":
            why = tombstone_problem(ledger, record)
            if why is None and record.tombstone_for in counted:
                why = "a second tombstone for its record"
            if why is None:
                tombstoned[record.record_id] = record.tombstone_for or ""
                if not tombstone_time_problem(ledger, record, TemporalPolicy(), TRUSTED_TIME_AUTHORITIES):
                    counted.add(record.tombstone_for or "")
        elif record.decision == "erasure_completed":
            tombstone = ref(record, "tombstone") or ""
            if tombstoned.get(tombstone) != ref(record, "record"):
                why = "a completion without its tombstone"
            elif tombstone in completed:
                why = "a second completion of its tombstone"
            elif ref(record, "record") in holds_in(ledger.records[:record.seq]):
                why = "a completion while its record was held"
            completed.add(tombstone)
        elif record.decision in ("legal_hold_placed", "legal_hold_released"):
            if record.human_reviewer not in HOLD_OFFICERS:
                why = "a hold changed by an identity without the hold role"
            elif record.decision == "legal_hold_released" and ref(record, "hold") not in active_holds(
                    ledger.records[:record.seq]).get(ref(record, "record") or "", frozenset()):
                why = "a release of a hold that was not placed"
        if why:
            findings.append(f"record {record.seq}: {why}")
    return findings


def verify_temporal_validity(ledger: Ledger, trusted: Mapping[str, bytes] = TRUSTED_TIME_AUTHORITIES,
                             temporal: Optional[TemporalPolicy] = None) -> list[str]:
    """Check each record's time against the attestations kept beside the chain: one from an authority the verifier
    trusts, bound to the record, within the skew of the verifier's policy (by default `TemporalPolicy()`) of the time
    the record states, and in order; and for each tombstone, that the retention obligation had ended by the earliest
    attested time of the decision, counted from the latest attested time of its record. The trusted authorities and
    the policy are the verifier's, never the ledger's own. The chain and the governance check rest on the record's
    own time; this does not. An unreadable attestation is a finding."""
    temporal = temporal if temporal is not None else TemporalPolicy()
    findings: list[str] = []
    previous: Optional[TimeAttestation] = None
    for record in ledger.records:
        attestation = ledger.attestations.get(record.seq)
        try:
            why = record_time_problem(record, attestation, temporal, trusted)
            if why is None and attestation is not None:
                if previous is not None and attestation.latest() < previous.earliest():
                    why = "the attested time is earlier than the record before"
                else:
                    previous = attestation
                    if record.decision == "tombstone":
                        why = erased_too_early(ledger, record, temporal, trusted)
        except Exception as error:
            why = f"the time attestation is unreadable ({type(error).__name__})"
        if why:
            findings.append(f"record {record.seq}: {why}")
    return findings


def erased_too_early(ledger: Ledger, tombstone: AATRecord, temporal: TemporalPolicy,
                     trusted: Mapping[str, bytes]) -> Optional[str]:
    """Whether a tombstone came before its record's retention obligation ended, by attested time; the record's own
    attestation must establish its time first."""
    target = ledger.find(tombstone.tombstone_for or "")
    if target is None or ledger.policy.legal_basis is None:
        return None  # a tombstone naming no record is the governance check's finding
    started = ledger.attestations.get(target.seq)
    problem = record_time_problem(target, started, temporal, trusted)
    if problem or started is None:
        return f"its record's own time is not established ({problem})"
    ends = retention_ends(started.latest(), ledger.policy.retention_period)
    decided = ledger.attestations[tombstone.seq]
    return f"erased before its retention obligation ended on {ends:%Y-%m-%d}" if decided.earliest() < ends else None


def tombstone_time_problem(ledger: Ledger, tombstone: AATRecord, temporal: TemporalPolicy,
                           trusted: Mapping[str, bytes]) -> Optional[str]:
    """Why a tombstone's attested time does not allow its deletion, or None: what `complete_erasures` checks before
    deleting, so that the deletion, like the decision, never rests on the local clock alone. Errors fail closed."""
    try:
        return (record_time_problem(tombstone, ledger.attestations.get(tombstone.seq), temporal, trusted)
                or erased_too_early(ledger, tombstone, temporal, trusted))
    except Exception as error:
        return f"the time attestation is unreadable ({type(error).__name__})"


def replay_from_ledger(ledger: Ledger) -> tuple[int, int, dict[str, str]]:
    """Replay B3's committed decisions from the ledger alone. The input and the recorded decision come from payloads
    checked against their commitments; the policy, portfolio and validator in use must be the versions the record
    names; the seed and simulation count are the record's. A decision is reproduced when its status and reason are
    equal and its VaR is within 1e-9. Returns the decisions reproduced, the committed decisions on record, and why
    each of the others was not. A ledger that does not match its outside anchor is not replayed at all."""
    intact, _, why = ledger.verify()
    if not intact:
        raise IntegrityError(f"ledger does not verify: {why}")
    policy, portfolio = core_policy(), make_base_portfolio()
    in_use = (policy_version(policy), state_hash(portfolio), VALIDATOR_VERSION)
    committed = [r for r in ledger.records if r.tool_call_refs]  # an execution reference marks a committed decision
    reproduced, missed = 0, {}
    for record in committed:
        raw, row = ledger.opened(record.input_hash), ledger.opened(record.output_hash)
        if raw is None or row is None:
            held = record.input_hash in ledger.payloads and record.output_hash in ledger.payloads
            missed[record.record_id] = "payload altered" if held else "payload not held"
            continue
        if (row["policy_version"], row["state_hash"], row["validator_version"]) != in_use:
            missed[record.record_id] = "policy, portfolio or validator changed"
            continue
        shield = DistributionalRiskShield(policy=policy, n_simulations=row["n_simulations"], random_seed=row["seed"])
        replayed = shield.evaluate(ProposedAction(**raw), portfolio)
        report = replayed.distributional_report
        same = (replayed.status, replayed.reason) == (row["status"], row["reason"])
        same = same and (report is None) == (row["VaR_95"] is None)
        if same and report is not None:
            same = math.isclose(report.var_95, row["VaR_95"], rel_tol=0, abs_tol=1e-9)
        if same:
            reproduced += 1
        else:
            missed[record.record_id] = "decision differs"
    return reproduced, len(committed), missed


def export_jsonl(records: list[AATRecord]) -> str:
    """Transport-agnostic export: one canonical JSON record per line."""
    return "\n".join(canonical_json(r.model_dump()) for r in records)


def build_ledger(result: SpineResult, salt_seed: int = SALT_SEED, world: Optional[DemoClock] = None,
                 anchors: Optional[AnchorStore] = None,
                 time_authority: Optional[TrustedTimeProvider] = None) -> Ledger:
    """One record per B3 audit row; references derive from salted commitments, never from raw payloads. The retention
    period comes from the agent control file, its legal basis from the example's assumption, and the anchor is
    published once the rows are written. `world` is the demo's time: unless another is given, the time authority
    reads it, and the ledger reads it through a `ClockReading`, which cannot set it."""
    package, raw = companion_package(), {c.case_id: c.raw for c in build_packet()}
    policy = RetentionPolicy(retention_period=package.agent_control_file.audit.retention_period, **ASSUMED_BASIS)
    world = world if world is not None else DemoClock()
    ledger = Ledger(policy=policy, anchors=anchors if anchors is not None else AnchorStore(), salt_seed=salt_seed,
                    clock=ClockReading(world), time_authority=time_authority or DeterministicTimeAuthority(world))
    for row in result.audit_rows:
        inp, out = ledger.commit(raw[row["case_id"]]), ledger.commit(row)
        ledger.append(input_hash=inp, output_hash=out, agent_id=package.agent_id, agent_version=package.agent_version,
                      policy_version=row["policy_version"], model_identifier=package.agent_control_file.vendor_model_id,
                      decision=row["status"], human_reviewer=None,
                      tool_call_refs=[f"exec:{inp[:16]}"] if row["committed"] else [],
                      context_refs=[f"state:{row['state_hash']}"], model_call_refs=[f"llm-call:{inp[:16]}"])
    ledger.publish_anchor()
    return ledger


def forge_tombstone(ledger: Ledger, victim: AATRecord) -> AATRecord:
    """What the producer's key alone can write: a signed tombstone that no assessment or approval ever allowed."""
    request = ErasureRequest(record_id=victim.record_id, row_hash=victim.row_hash, ground="17(1)(a)",
                             request_ref="dsr-9999", requested_by="privacy-officer-01")
    record = ledger.append(
        input_hash=ledger.commit({"erasure_request": request.model_dump(), "assessment": None, "approvals": []}),
        output_hash=ledger.commit({"status": "allow", "reason": "", "policy": ledger.policy.model_dump()}),
        agent_id=GATE_ID, agent_version="1", policy_version="aat-records@1", model_identifier="none",
        decision="tombstone", human_reviewer=None, tool_call_refs=[], context_refs=[f"record:{victim.record_id}"],
        model_call_refs=[], tombstone_for=victim.record_id)
    ledger.publish_anchor()
    return record


def main() -> None:
    result, world = run_experiment(), DemoClock()
    ledger = build_ledger(result, world=world)
    records, anchor = ledger.records, ledger.anchors.latest()
    print(f"AAT ledger | {records[0].agent_id} v{records[0].agent_version} | signatures: HMAC-SHA256 (text: ECDSA)")
    print(format_table([{"seq": r.seq, "record": r.record_id, "recorded_at": r.recorded_at, "decision": r.decision,
                         "prev_hash": r.prev_hash[:12], "row_hash": r.row_hash[:12]} for r in records]))
    print(f"\nanchor published to a store outside the ledger: {anchor[0]} records, head {anchor[1][:12]}")
    print(f"verify: {verify_chain(records, anchor)}")
    flipped = records[5].model_copy(update={"decision": "allow"})
    print(f"flip record 5 to allow: {verify_chain(records[:5] + [flipped] + records[6:], anchor)}")
    rehashed = flipped.model_copy(update={"row_hash": sha256_hex(flipped.model_dump(exclude={"row_hash", "signature"}))})
    print(f"...and recompute its row_hash: {verify_chain(records[:5] + [rehashed] + records[6:], anchor)}")
    print(f"drop the last two records: {verify_chain(records[:-2], anchor)}")
    backdated = records[0].model_copy(update={"recorded_at": "2019-06-02T09:00:00Z"})
    print(f"backdate record 0 by seven years: {verify_chain([backdated] + records[1:], anchor)}")
    reproduced, committed, _ = replay_from_ledger(ledger)
    print(f"replay from the ledger alone: {reproduced}/{committed} committed decisions "
          "(same status and reason, VaR within 1e-9)")

    policy, target, two = ledger.policy, records[0], ("privacy-officer-02", "compliance-officer-01")
    request = ErasureRequest(record_id=target.record_id, row_hash=target.row_hash, ground="17(1)(a)",
                             request_ref="dsr-0001", requested_by="privacy-officer-01")
    assessed = Assessment(request_hash=request.digest(), assessor="legal-counsel-01", ground_applies=True,
                          exception=None, assessment_ref="assessment-0001")
    claims = Assessment(**{**assessed.model_dump(), "exception": "17(3)(e)", "assessment_ref": "assessment-0002"})
    by_agent = ErasureRequest(**{**request.model_dump(), "requested_by": target.agent_id})
    case, other_case = case_digest(request, assessed, policy), case_digest(request, claims, policy)
    rows: list[dict[str, Any]] = []

    def attempt(label: str, asked: ErasureRequest, assessment: Optional[Assessment], approvals: list[Approval]) -> None:
        status, reason, record = ledger.erase(asked, assessment, approvals)
        rows.append({"request": label, "on": record.recorded_at[:10], "decision": status, "reason": reason,
                     "record": record.seq})

    attempt("from the agent identity", by_agent, assessed, approve(case, *two))
    attempt("without a legal assessment", request, None, approve(case, *two))
    attempt("assessed: legal claims", request, claims, approve(other_case, *two))
    attempt("inside retention", request, assessed, approve(case, *two))
    world.move_to(retention_ends(target.recorded_at, policy.retention_period) + timedelta(days=1))  # time passes
    placed = ledger.place_hold(target.record_id, "legal-counsel-01", "hold-0001")
    attempt("under a legal hold", request, assessed, approve(case, *two))
    released = ledger.release_hold(target.record_id, "legal-counsel-01", "hold-0001")
    attempt("approved by the requester", request, assessed, approve(case, "privacy-officer-01", "compliance-officer-01"))
    attempt("one approver twice", request, assessed, approve(case, "compliance-officer-01", "compliance-officer-01"))
    attempt("approval of another case", request, assessed, approve(other_case, *two))
    attempt("two other approvers", request, assessed, approve(case, *two))
    print(f"\nerasure requests for record {target.seq} (recorded {target.recorded_at[:10]}, ground {request.ground}, "
          f"retention {policy.retention_period} assumed under {policy.legal_basis}):")
    print(format_table(rows))
    completion = ledger.records[-1]
    print(f"hold placed and released as records {placed.seq} and {released.seq}; "
          f"deletion completed as record {completion.seq}")
    print(f"\nchain against the outside anchor: {ledger.verify()} | payloads {verify_payloads(ledger)}")
    print(f"governance check of tombstones, completions and holds: {verify_governance(ledger) or 'no findings'}")
    reproduced, committed, missed = replay_from_ledger(ledger)
    print(f"replay from the ledger alone: {reproduced}/{committed} committed decisions; not replayable: "
          + ", ".join(f"record {r.seq} ({missed[r.record_id]})" for r in ledger.records if r.record_id in missed))

    print("\non copies of the ledger, each with its own copy of the anchor store:")
    forged = copy.deepcopy(ledger)
    forge_tombstone(forged, forged.records[1])
    print(f"  a tombstone signed with the producer's key, never approved: chain {forged.verify()[0]}; governance check:"
          f"\n    {verify_governance(forged)}")
    cut = copy.deepcopy(ledger)
    cut.records.pop()
    try:
        cut.erase(request, assessed, approve(case, *two))
    except IntegrityError as error:
        print(f"  without its newest record, the same request: {type(error).__name__}, nothing written; incident:\n"
              f"    {cut.incidents[0]}")

    print(f"\ntime attested by an authority the producer does not control (uncertainty "
          f"{ledger.attestations[0].uncertainty_s} s, skew allowed {ledger.temporal.max_skew_s} s):")
    print(f"  temporal validity of the ledger above: {verify_temporal_validity(ledger) or 'no findings'}")
    now = DemoClock()
    fresh = build_ledger(result, world=now)  # the same eight records, on a world of its own
    fresh.clock = DemoClock(start=now.current().replace(year=now.current().year + 8))  # the producer's clock
    try:
        fresh.erase(request, assessed, approve(case, *two))
    except IntegrityError as error:
        print(f"  a new ledger whose clock runs eight years ahead, the same request: {type(error).__name__}, nothing "
              f"written; incident:\n    {fresh.incidents[0]}")
    fresh.clock = ClockReading(now)
    status, reason, record = fresh.erase(request, assessed, approve(case, *two))
    print(f"  with its clock set right, the same request: {status}, {reason} (record {record.seq})")
    print("\na tombstone records that an erasure was authorised, and the completion that this ledger's store no\n"
          "longer holds the payloads; neither shows that no copy survives in a backup, replica or export")
    print("salts are seeded here for reproducible output; in production they are random. Deleting a salt stops\n"
          "the commitment being opened or guessed; it destroys no copy of the payload")
    reparsed = [AATRecord.model_validate_json(line) for line in export_jsonl(ledger.records).splitlines()]
    print(f"JSON Lines export re-verified: {verify_chain(reparsed, ledger.anchors.latest())[0]}")


if __name__ == "__main__":
    main()
