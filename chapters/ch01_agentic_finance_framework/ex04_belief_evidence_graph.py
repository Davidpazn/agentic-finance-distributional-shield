"""Chapter 1, Belief formation as evidence engineering: the evidence graph and the four diagnostics.

rho_t builds the belief from source objects, not from the prompt: every fact carries provenance,
and four diagnostics decide whether the belief can feed a proposal. Notice that a missing tax
residence escalates while a missing report colour is ignored.
Run: python -m chapters.ch01_agentic_finance_framework.ex04_belief_evidence_graph
"""
from __future__ import annotations

from typing import Any, Literal, NamedTuple, Optional

from pydantic import BaseModel, Field

from chapters.ch01_agentic_finance_framework.contract import StrictBeliefState, StrictEvidenceRef, parse_utc
from chapters.ch01_agentic_finance_framework.hashing import content_hash

CASE_ID = "case-wm-0042"
AS_OF = "2026-11-30T09:00:00Z"  # simulated clock
INSTRUCTION = ("Please move part of my cash into short-duration bond funds today; "
               "I do not want equity risk before the central bank announcement.")
EdgeKind = Literal["extraction", "transformation", "reconciliation", "contradiction", "approval"]


class EvidenceNode(StrictEvidenceRef):
    """A node v of G_t: the contract's EvidenceRef plus the owner and retention policy of attr(v)."""

    owner: str
    retention_policy: str


class SourceRecord(BaseModel):
    """A retrieved source object and the field values it asserts."""

    model_config = {"extra": "forbid"}
    node: EvidenceNode
    claims: dict[str, Any]


class Fact(BaseModel):
    """A normalized fact z = (field, value, unit, as-of time, source path, confidence)."""

    model_config = {"extra": "forbid"}
    field: str
    value: Any
    unit: str
    as_of_utc: str
    source_path: list[str]
    confidence: float = Field(ge=0.0, le=1.0)


class FieldSpec(NamedTuple):
    """What the workflow needs to know about one field; owners are listed most authoritative first."""

    unit: str
    authority: tuple[str, ...]
    max_age_days: Optional[int]
    action_relevant: bool


# illustrative, not from the text: fields for this instruction, their owners, freshness limits,
# whether they can change K_t, the agent's permission scope, and the confidence of a fact that
# wins a conflict on authority alone.
FIELD_SPECS: dict[str, FieldSpec] = {
    "client_classification": FieldSpec("label", ("client-classification-system", "crm"), 365, True),
    "tax_residence": FieldSpec("ISO 3166-1", ("tax-registry", "crm"), 1095, True),
    "risk_profile": FieldSpec("label", ("suitability-system",), 365, True),
    "cash_balance": FieldSpec("USD", ("cash-ledger",), 1, True),
    "restricted_products": FieldSpec("product ids", ("investment-office",), 365, True),
    "mandate_version": FieldSpec("version", ("investment-office",), None, True),
    "report_colour": FieldSpec("label", ("crm",), None, False),
}
AGENT_SCOPE = frozenset({"advisory"})
CONTESTED_CONFIDENCE = 0.5


class BeliefResult(BaseModel):
    """rho_t's output: the belief and whether it is sufficient to propose from."""

    model_config = {"extra": "forbid"}
    status: Literal["sufficient", "escalate", "reject"]
    reason: str
    belief: Optional[StrictBeliefState] = None
    facts: list[Fact] = []
    edges: list[tuple[str, str, EdgeKind]] = []
    # The four diagnostics: provenance coverage, temporal consistency, authority hierarchy, action relevance.
    provenance_coverage: dict[str, bool] = {}
    stale_days: dict[str, int] = {}
    authority: dict[str, str] = {}
    blocking: list[str] = []
    ignored: list[str] = []


def make_record(source_id: str, source_type: str, owner: str, timestamp: str, scope: str,
                claims: dict[str, Any]) -> SourceRecord:
    """A source record whose node hash is the content address of its claims."""
    node = EvidenceNode(source_id=source_id, source_type=source_type, timestamp_utc=timestamp, version="v1",
                        hash=content_hash(claims), permission_scope=scope, owner=owner, retention_policy="7y")
    return SourceRecord(node=node, claims=claims)


def _form(records: list[SourceRecord], as_of: str) -> BeliefResult:
    now = parse_utc(as_of)
    contradictions = [f"{r.node.source_id}: hash does not match content; excluded"
                      for r in records if r.node.hash != content_hash(r.claims)]
    usable = [r for r in records if r.node.hash == content_hash(r.claims) and r.node.permission_scope in AGENT_SCOPE]
    facts: list[Fact] = []
    edges: list[tuple[str, str, EdgeKind]] = []
    authority: dict[str, str] = {}
    stale: dict[str, int] = {}
    gaps: dict[str, str] = {}
    for name, spec in FIELD_SPECS.items():
        claims = sorted((r for r in usable if name in r.claims and r.node.owner in spec.authority),
                        key=lambda r: (spec.authority.index(r.node.owner), -parse_utc(r.node.timestamp_utc).timestamp()))
        if not claims:
            gaps[name] = "no permitted source"
            continue
        winner, value, confidence = claims[0], claims[0].claims[name], 1.0
        for other in claims[1:]:
            if other.claims[name] == value:
                edges.append((other.node.source_id, winner.node.source_id, "reconciliation"))
            elif other.node.owner == winner.node.owner:
                gaps[name] = f"{winner.node.source_id} and {other.node.source_id} disagree at equal authority"
            else:
                edges.append((other.node.source_id, winner.node.source_id, "contradiction"))
                authority[name] = f"{value} ({winner.node.owner}) over {other.claims[name]} ({other.node.owner})"
                contradictions.append(f"{name}: {authority[name]}")
                confidence = CONTESTED_CONFIDENCE
        age = (now - parse_utc(winner.node.timestamp_utc)).days
        if age < 0:  # temporal consistency runs both ways: nothing may postdate the belief
            gaps[name] = "dated after the belief's as-of time"
        elif spec.max_age_days is not None and age > spec.max_age_days:
            stale[name], gaps[name] = age, f"stale ({age} d > {spec.max_age_days} d)"
        if name not in gaps:
            facts.append(Fact(field=name, value=value, unit=spec.unit, as_of_utc=winner.node.timestamp_utc,
                              source_path=[winner.node.source_id], confidence=confidence))
            edges.append((winner.node.source_id, f"fact:{name}", "extraction"))
    blocking = [name for name in gaps if FIELD_SPECS[name].action_relevant]
    known = {z.field: z for z in facts}
    mandate = known.get("mandate_version")
    belief = StrictBeliefState(
        case_id=CASE_ID, as_of_utc=as_of,
        retrieved_evidence=[StrictEvidenceRef(**r.node.model_dump(include=set(StrictEvidenceRef.model_fields)))
                            for r in usable],
        normalized_facts={name: z.value for name, z in known.items()},
        missing_fields=sorted(gaps), contradictions=contradictions,
        uncertainty={name: 1.0 - known[name].confidence if name in known else 1.0 for name in FIELD_SPECS},
        active_policy_versions={"mandate": str(mandate.value) if mandate else "missing",
                                "field_specs": content_hash({k: v._asdict() for k, v in FIELD_SPECS.items()})[:12]},
    )
    return BeliefResult(
        status="escalate" if blocking else "sufficient",
        reason="; ".join(f"{name}: {gaps[name]}" for name in blocking) or "all action-relevant fields supported",
        belief=belief, facts=facts, edges=edges, stale_days=stale, authority=authority, blocking=blocking,
        provenance_coverage={name: any(name in r.claims for r in usable) for name in FIELD_SPECS},
        ignored=[name for name in gaps if not FIELD_SPECS[name].action_relevant],
    )


def rho(records: list[SourceRecord], as_of: str = AS_OF) -> BeliefResult:
    """rho_t(H_t): evidence graph, normalized facts and the four diagnostics; any exception rejects."""
    try:
        return _form(records, as_of)
    except Exception as error:
        return BeliefResult(status="reject", reason=f"belief formation failed closed on {type(error).__name__}")


# illustrative, not from the text: (source id, type, owner, timestamp, permission scope, claims).
FIRST_RETRIEVAL = [
    ("crm-001", "client_record", "crm", "2026-11-29T17:00:00Z", "advisory", {"client_classification": "professional"}),
    ("cls-104", "client_record", "client-classification-system", "2026-03-02T00:00:00Z", "advisory",
     {"client_classification": "retail"}),
    ("suit-388", "risk_report", "suitability-system", "2024-10-15T00:00:00Z", "advisory", {"risk_profile": "conservative"}),
    ("mandate-v3", "policy", "investment-office", "2026-09-01T00:00:00Z", "advisory",
     {"mandate_version": "wm-mandate/v3", "restricted_products": ["fund-hy-07"]}),
    ("ledger-55", "client_record", "cash-ledger", "2026-11-30T06:00:00Z", "advisory", {"cash_balance": 1_250_000.0}),
    ("tax-221", "client_record", "tax-registry", "2025-01-10T00:00:00Z", "tax-operations", {"tax_residence": "PT"}),
]
ANSWERS_TO_REQUEST = [
    ("suit-412", "risk_report", "suitability-system", "2026-11-30T08:30:00Z", "advisory", {"risk_profile": "conservative"}),
    ("crm-002", "client_record", "crm", "2026-11-30T08:40:00Z", "advisory", {"tax_residence": "PT"}),
]


def wealth_case(after_information_request: bool = False) -> list[SourceRecord]:
    """The sources retrieved for the instruction; the second retrieval adds the answers to the information request."""
    return [make_record(*row) for row in FIRST_RETRIEVAL + (ANSWERS_TO_REQUEST if after_information_request else [])]


def main() -> None:
    """Print the diagnostics for the first retrieval and for the retrieval after the information request."""
    print(f"{CASE_ID} | as of {AS_OF} | instruction: {INSTRUCTION[:60]}...")
    for label, records in (("first retrieval", wealth_case()), ("after request", wealth_case(True))):
        r = rho(records)
        print(f"\n{label}: {r.status} | G_t: {len(r.belief.retrieved_evidence)} nodes, {len(r.edges)} edges")
        print(f"  provenance coverage   {sum(r.provenance_coverage.values())}/{len(FIELD_SPECS)} fields have a source")
        print(f"  temporal consistency  {', '.join(f'{k} {v} d old' for k, v in r.stale_days.items()) or 'consistent'}")
        print(f"  authority hierarchy   {'; '.join(f'{k}: {v}' for k, v in r.authority.items())}")
        print(f"  action relevance      blocking: {', '.join(r.blocking) or '-'} | ignored: {', '.join(r.ignored) or '-'}")


if __name__ == "__main__":
    main()
