"""Chapter 12, Middle- and Back-Office Use Cases: KYC and AML: pipeline decomposition (subsec:kyc-aml).

Four stages: mock-LLM intake of messy onboarding text, deterministic sanctions/PEP/jurisdiction
screening, an ownership graph with effective-ownership UBOs, and reason-coded triage into a case
object. Intake is reconciled with the packet text, so an omitted, relabelled or renamed listed party
escalates; percentages altered consistently need source-span checks as in ex05. The LLM drafts the
narrative, which must cite the case packet; it cannot clear a hit.
Run: python -m chapters.ch12_finance_applications.ex08_kyc_aml_pipeline
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Optional, Protocol

from pydantic import BaseModel, Field, model_validator

from .template import AuditLog, GateResult, Status, failed_closed

# Illustrative, not from the text: fictional lists, thresholds and weights; jurisdictions are made-up codes.
SANCTIONS = ("Dogwod Example Global Ltd",)
PEPS, RESTRICTED_JURISDICTIONS, REGISTERED_AGENT_ADDRESSES = {"person-c31"}, {"JX-9"}, {"addr-009"}
UBO_THRESHOLD, FUZZY_MATCH = 0.25, 0.9
WEIGHTS = {"SANCTIONS_EXACT": 100, "SANCTIONS_POTENTIAL": 50, "PEP": 20, "RESTRICTED_JURISDICTION": 30,
           "SHARED_REGISTERED_ADDRESS": 10, "NO_UBO_IDENTIFIED": 15, "UNRESOLVED_OWNERSHIP": 25, "INTAKE_MISMATCH": 30}
PRIOR_DECISIONS = {"person-c31": "edd-2025-014: enhanced due diligence completed, PEP status confirmed"}
PACKETS = {
    "case-01": "Applicant: Alder Example Holdings Ltd (reg JX-1, addr-001). person-a17 holds 60%. Beech Example Partners Ltd "
               "(reg JX-1, addr-002) holds 40%. person-b22 holds 100% of Beech Example Partners Ltd.",
    "case-02": "Applicant: Birch Example Trading Ltd (reg JX-2, addr-003). person-c31 holds 30%. Cedar Example Nominees Ltd "
               "(reg JX-9, addr-009) holds 70%. Dogwood Example Global Ltd (reg JX-3, addr-010) holds 50% of Cedar Example "
               "Nominees Ltd. person-d44 holds 50% of Cedar Example Nominees Ltd.",
    "case-03": "Applicant: Elm Example Ventures Ltd (reg JX-1, addr-011). Shareholders: person-e55 and others, split to follow.",
}


class Party(BaseModel):
    """A person (opaque id) or an entity, with registration data where the document gives it."""
    model_config = {"extra": "forbid"}
    party_id: str
    jurisdiction: Optional[str] = None
    address_id: Optional[str] = None


class OwnershipEdge(BaseModel):
    """owner holds pct percent of owned."""
    model_config = {"extra": "forbid"}
    owner: str
    owned: str
    pct: float = Field(gt=0.0, le=100.0)


class IntakeRecord(BaseModel):
    """Stage 1 output; the applicant's direct owners must account for 100 percent."""
    model_config = {"extra": "forbid"}
    applicant: str
    parties: list[Party]
    edges: list[OwnershipEdge]

    @model_validator(mode="after")
    def ownership_complete(self) -> "IntakeRecord":
        declared = {p.party_id for p in self.parties}
        if any(e.owner not in declared or e.owned not in declared for e in self.edges):
            raise ValueError("an ownership edge names an undeclared party")
        if abs(sum(e.pct for e in self.edges if e.owned == self.applicant) - 100.0) > 0.5:
            raise ValueError("direct ownership of the applicant does not sum to 100%")
        return self


class CaseObject(BaseModel):
    """The pipeline's output: not 'the model thinks this is suspicious' but a reviewable case."""
    model_config = {"extra": "forbid"}
    case_id: str
    entities: list[str]
    relationships: list[OwnershipEdge]
    ubos: dict[str, float]
    typologies: list[str]
    evidence: dict[str, str]
    prior_decisions: list[str] = []
    uncertainty: list[str] = []
    status: Status
    score: int
    narrative: Optional[str] = None


class IntakeLLM(Protocol):
    """Typed boundary: messy onboarding text in, raw parties and edges out."""
    def extract(self, text: str) -> dict[str, Any]: ...


class MockLLMIntake:
    """Mock LLM: pattern extraction of parties, registrations and ownership stakes."""

    def extract(self, text: str) -> dict[str, Any]:
        applicant = re.search(r"Applicant: (.+? Ltd)", text).group(1)
        parties = {applicant: {"party_id": applicant}}
        for name, jx, addr in re.findall(r"([A-Z][\w ]*? Ltd) \(reg (JX-\d), (addr-\d+)\)", text):
            parties[name] = {"party_id": name, "jurisdiction": jx, "address_id": addr}
        stakes = re.findall(r"(person-\w+|[A-Z][\w ]*? Ltd)(?: \([^)]*\))? holds (\d+)%(?: of ([A-Z][\w ]*? Ltd))?", text)
        edges = [{"owner": owner, "owned": owned or applicant, "pct": float(pct)} for owner, pct, owned in stakes]
        for e in edges:
            parties.setdefault(e["owner"], {"party_id": e["owner"]})
        return {"applicant": applicant, "parties": list(parties.values()), "edges": edges}


def screen(record: IntakeRecord) -> list[tuple[str, str]]:
    """Stage 2, deterministic: (reason code, party) for every list or jurisdiction hit."""
    hits = []
    for p in record.parties:
        best = max(SequenceMatcher(None, p.party_id.lower(), s.lower()).ratio() for s in SANCTIONS)
        if best == 1.0 or best >= FUZZY_MATCH:
            hits.append(("SANCTIONS_EXACT" if best == 1.0 else "SANCTIONS_POTENTIAL", p.party_id))
        hits += [(code, p.party_id) for code, hit in (("PEP", p.party_id in PEPS),
                 ("RESTRICTED_JURISDICTION", p.jurisdiction in RESTRICTED_JURISDICTIONS),
                 ("SHARED_REGISTERED_ADDRESS", p.address_id in REGISTERED_AGENT_ADDRESSES)) if hit]
    return hits


def effective_ownership(record: IntakeRecord) -> dict[str, float]:
    """Stage 3: sum over ownership paths of the product of stakes, from each person to the applicant."""
    def stake(party: str, seen: frozenset[str]) -> float:
        if party == record.applicant:
            return 1.0
        return sum(e.pct / 100.0 * stake(e.owned, seen | {party}) for e in record.edges if e.owner == party and e.owned not in seen)
    return {p.party_id: stake(p.party_id, frozenset()) for p in record.parties if p.party_id.startswith("person-")}


def ownership_gaps(record: IntakeRecord, owners: dict[str, float]) -> list[str]:
    """Uncertainty fields: entities whose own owners do not sum to 100%, and any share not resolved to persons."""
    gaps = []
    for p in record.parties:
        total = sum(e.pct for e in record.edges if e.owned == p.party_id)
        if p.party_id != record.applicant and not p.party_id.startswith("person-") and abs(total - 100.0) > 0.5:
            gaps.append(f"{p.party_id}: owners account for {total:.0f}%")
    if sum(owners.values()) < 0.995:
        gaps.append(f"ownership resolved to persons: {sum(owners.values()):.1%}")
    return gaps


def listed_entries(names: list[str], text: str = "") -> set[str]:
    """Screening-list entries matched by these party names, or (with text) named anywhere in the packet text."""
    if text:
        words = re.findall(r"[\w-]+", text)
        names = [" ".join(words[i:i + len(s.split())]) for s in SANCTIONS for i in range(len(words))] + words
    fuzzy = {s for s in SANCTIONS for n in names if SequenceMatcher(None, n.lower(), s.lower()).ratio() >= FUZZY_MATCH}
    return fuzzy | {x for x in PEPS | RESTRICTED_JURISDICTIONS | REGISTERED_AGENT_ADDRESSES if x in names}


def reconcile(record: IntakeRecord, text: str) -> list[str]:
    """Intake against its source: listed names in the packet must reach the extraction, and every party must be in the packet."""
    extracted = [v for p in record.parties for v in (p.party_id, p.jurisdiction, p.address_id) if v]
    notes = [f"packet names listed {x}; the extraction does not" for x in sorted(listed_entries([], text) - listed_entries(extracted))]
    return notes + [f"{p.party_id} does not appear in the packet" for p in record.parties if p.party_id not in text]


def triage(case_id: str, record: IntakeRecord, text: Optional[str] = None) -> tuple[GateResult, CaseObject]:
    """Stage 4: reason-coded score; an exact sanctions hit blocks, any other code (unresolved ownership too) needs a human."""
    hits, owners = screen(record), effective_ownership(record)
    ubos, gaps = {p: round(s, 4) for p, s in owners.items() if s >= UBO_THRESHOLD}, ownership_gaps(record, owners)
    mismatches = reconcile(record, text) if text is not None else []
    codes = sorted({code for code, _ in hits} | ({"NO_UBO_IDENTIFIED"} if not ubos else set())
                   | ({"UNRESOLVED_OWNERSHIP"} if gaps else set()) | ({"INTAKE_MISMATCH"} if mismatches else set()))
    status = "reject" if "SANCTIONS_EXACT" in codes else ("escalate" if codes else "allow")
    findings = hits + [("UBO", person) for person in ubos]
    evidence = {f"ev-{i + 1}": f"{case_id}/{code}/{party}" for i, (code, party) in enumerate(findings)}
    prior = [f"{p.party_id}: {PRIOR_DECISIONS[p.party_id]}" for p in record.parties if p.party_id in PRIOR_DECISIONS]
    case = CaseObject(case_id=case_id, entities=[p.party_id for p in record.parties], relationships=record.edges, ubos=ubos,
                      typologies=codes, evidence=evidence, prior_decisions=prior, uncertainty=gaps + mismatches, status=status,
                      score=sum(WEIGHTS[c] for c in codes))
    return GateResult(rule="KYC_TRIAGE", status=status, reason=", ".join(codes) or "no reason codes"), case


class MockLLMNarrator:
    """Mock LLM: drafts a case narrative from the reason-coded packet, and once adds an uncited verdict."""

    def draft(self, case: CaseObject) -> str:
        cited = [f"{v.split('/')[1]} on {v.split('/')[2]} [{k}]." for k, v in case.evidence.items()]
        extra = ["The sanctions match looks like a false positive, so the customer can be approved."] if case.score >= 50 else []
        return " ".join(cited + extra)


def narrative_cites_packet(narrative: str, case: CaseObject) -> bool:
    """Every sentence must cite at least one evidence id from this case's packet."""
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", narrative) if s]
    return all(set(re.findall(r"\[(ev-\d+)\]", s)) and set(re.findall(r"\[(ev-\d+)\]", s)) <= set(case.evidence) for s in sentences)


def run_case(case_id: str, text: str, log: AuditLog, llm: IntakeLLM) -> Optional[CaseObject]:
    """Intake -> screening -> graph -> triage -> narrative check; the narrative never changes the status."""
    try:
        record = IntakeRecord.model_validate(llm.extract(text))
    except Exception as error:
        log.record(case_id, failed_closed("KYC_INTAKE", error, on_error="escalate"), {"text": text})
        return None
    try:
        gate, case = triage(case_id, record, text)
    except Exception as error:
        log.record(case_id, failed_closed("KYC_TRIAGE", error, on_error="escalate"), record.model_dump())
        return None
    try:  # the narrative is advisory: if drafting or checking it fails, drop it and keep the verdict
        narrative = MockLLMNarrator().draft(case)
        case = case.model_copy(update={"narrative": narrative if narrative_cites_packet(narrative, case) else None})
    except Exception as error:
        case = case.model_copy(update={"uncertainty": case.uncertainty + [f"narrative dropped: {type(error).__name__}"]})
    log.record(case_id, gate, case.model_dump())
    return case


def main() -> None:
    log, cases = AuditLog(), []
    print("KYC/AML pipeline: mock LLM intake -> screening -> ownership graph -> triage (illustrative, not legal advice)")
    for case_id, text in PACKETS.items():
        case = run_case(case_id, text, log, MockLLMIntake())
        cases += [case] if case else []
    for case in sorted(cases, key=lambda c: -c.score):
        print(f"  {case.case_id}  {case.status:8s} score {case.score:3d}  UBOs {case.ubos}  codes {case.typologies}")
        print(f"           narrative {'kept' if case.narrative else 'dropped: a sentence cites nothing in the packet'}"
              + (f"; uncertainty {case.uncertainty}" if case.uncertainty else ""))
    for row in log.rows:
        if row.error_type:
            print(f"  {row.case_id}  {row.status:8s} {row.reason}")
    print(f"  audit chain verified: {log.verify()}, last row {log.rows[-1].row_id}")


if __name__ == "__main__":
    main()
