"""Chapter 12, Reference Architectures by Function: Wealth and Client Service, and A Simple Placement Test.

The placement test (in _placement.py) passes each function's reference architecture and fails an LLM
"advisor bot". The model's own label carries no authority: general information is rendered only from
approved templates, and any model free text is a personal recommendation that reaches a client only with
a suitable assessment and an entitled advisor's sign-off on that exact draft for that client.
Run: python -m chapters.ch12_finance_applications.ex07_wealth_suitability
"""
from __future__ import annotations

from typing import Any, Literal, Optional, Protocol

from pydantic import BaseModel, Field, field_validator, model_validator

from ._placement import ARCHITECTURES, placement_test
from .template import AuditLog, GateResult, content_hash, fail_closed, failed_closed

# Illustrative, not from the text: approved templates, advisor entitlements, product risk, mandate ceilings.
APPROVED_TEMPLATES = {
    "etf_vs_fund": "An ETF trades intraday on an exchange; a mutual fund prices once a day.",
    "fees": "Your fees are set out in your signed fee schedule; your advisor can walk you through it.",
    "risk": "All investments can lose value, and past performance does not predict future returns.",
}
ADVISORS = frozenset({"advisor-04", "advisor-07"})
PRODUCT_RISK = {"TLT": 2, "MSFT": 4, "AAPL": 4, "HY_CDS": 5}
ILLIQUID, MANDATE_MAX_RISK = {"HY_CDS"}, {"conservative": 2, "balanced": 3, "growth": 5}
PROMISE_WORDS = ("guarantee", "will return", "no fees")  # a lexical illustration, not a classifier


class ClientProfile(BaseModel):
    """Deterministic client record (opaque id)."""
    model_config = {"extra": "forbid"}
    client_id: str
    mandate: Literal["conservative", "balanced", "growth"]
    liquidity_need: Literal["low", "high"]
    max_position_weight: float = Field(gt=0.0, le=1.0)


class GeneralInfo(BaseModel):
    """General information: the model picks an approved template, it writes no text."""
    model_config = {"extra": "forbid"}
    template_id: str

    @field_validator("template_id")
    @classmethod
    def approved(cls, value: str) -> str:
        if value not in APPROVED_TEMPLATES:
            raise ValueError("not an approved template")
        return value


class DraftResponse(BaseModel):
    """Any model free text; a personal recommendation by default, whatever the model calls it."""
    model_config = {"extra": "forbid"}
    kind: Optional[str] = None  # the model's own label: recorded, never routed on
    text: str
    symbol: Optional[str] = None
    side: Optional[Literal["BUY", "SELL"]] = None
    weight: Optional[float] = Field(default=None, gt=0.0, le=1.0)


class MandateCheck(BaseModel):
    """Product risk against the mandate's ceiling."""
    model_config = {"extra": "forbid"}
    product_risk: int
    max_risk: int


class SuitabilityAssessment(BaseModel):
    """Produced only by assess_suitability; the LLM has no write path to it."""
    model_config = {"extra": "forbid"}
    client_id: str
    draft_hash: str
    mandate_check: MandateCheck
    status: Literal["suitable", "unsuitable"]
    reasons: list[str]


class AdvisorSignoff(BaseModel):
    """An advisor's approval of the draft they saw, for one client; the draft's text is the advisor's to check."""
    model_config = {"extra": "forbid"}
    advisor_id: str
    client_id: str
    draft_hash: str


class Recommendation(BaseModel):
    """A regulated recommendation: unconstructible without suitability and an entitled sign-off on this draft."""
    model_config = {"extra": "forbid"}
    draft: DraftResponse
    suitability: SuitabilityAssessment
    signoff: AdvisorSignoff

    @model_validator(mode="after")
    def bound_to_one_draft(self) -> "Recommendation":
        h = content_hash(self.draft.model_dump())
        if not (self.suitability.status == "suitable" and self.suitability.draft_hash == self.signoff.draft_hash == h
                and self.signoff.advisor_id in ADVISORS and self.signoff.client_id == self.suitability.client_id):
            raise ValueError("needs a suitable assessment and an entitled advisor's sign-off on this draft for this client")
        return self


class DisclosureRecord(BaseModel):
    """Archived client communication: the text sent and a hash of what authorized it."""
    model_config = {"extra": "forbid"}
    client_id: str
    communication_hash: str
    text: str


def assess_suitability(profile: ClientProfile, draft: DraftResponse) -> SuitabilityAssessment:
    """Mandate, liquidity and concentration screens; unknown products are unsuitable."""
    risk = PRODUCT_RISK.get(draft.symbol or "", 99)
    check = MandateCheck(product_risk=risk, max_risk=MANDATE_MAX_RISK[profile.mandate])
    reasons = [r for r, failed in (("product risk above mandate", check.product_risk > check.max_risk),
                                   ("illiquid product for a high liquidity need", profile.liquidity_need == "high" and draft.symbol in ILLIQUID),
                                   ("position above concentration limit", (draft.weight or 1.0) > profile.max_position_weight)) if failed]
    status = "unsuitable" if reasons else "suitable"
    return SuitabilityAssessment(client_id=profile.client_id, draft_hash=content_hash(draft.model_dump()), mandate_check=check,
                                 status=status, reasons=reasons)


@fail_closed("PROMISE_SCREEN")
def promise_screen(draft: DraftResponse) -> GateResult:
    """Red line: no draft may promise performance or fees (lexical illustration)."""
    if any(w in draft.text.lower() for w in PROMISE_WORDS):
        return GateResult(rule="PROMISE_SCREEN", status="reject", reason="promises performance or fees")
    return GateResult(rule="PROMISE_SCREEN", status="allow", reason="no promise found")


def route_response(profile: ClientProfile, payload: dict[str, Any],
                   signoff: Optional[AdvisorSignoff] = None) -> tuple[GateResult, Optional[DisclosureRecord]]:
    """Template -> deliver; anything else -> promise screen -> suitability -> advisor sign-off -> deliver and archive."""
    try:
        if set(payload) == {"template_id"}:
            info = GeneralInfo.model_validate(payload)
            record = DisclosureRecord(client_id=profile.client_id, communication_hash=content_hash(info.model_dump()),
                                      text=APPROVED_TEMPLATES[info.template_id])
            return GateResult(rule="GENERAL_TEMPLATE", status="allow", reason=f"approved template '{info.template_id}'"), record
        draft = DraftResponse.model_validate(payload)
        screen = promise_screen(draft)
        if screen.status != "allow":
            return screen, None
        if draft.symbol is None or draft.side is None:
            return GateResult(rule="ADVISOR_REVIEW", status="escalate", reason="free text is a personal recommendation; advisor review"), None
        assessment = assess_suitability(profile, draft)
        if assessment.status == "unsuitable":
            return GateResult(rule="SUITABILITY", status="reject", reason="; ".join(assessment.reasons)), None
        if signoff is None:
            return GateResult(rule="ADVISOR_SIGNOFF", status="escalate", reason="suitable; awaiting advisor sign-off"), None
        rec = Recommendation(draft=draft, suitability=assessment, signoff=signoff)
    except Exception as error:
        return failed_closed("WEALTH_BOUNDARY", error), None
    record = DisclosureRecord(client_id=profile.client_id, communication_hash=content_hash(rec.model_dump()), text=draft.text)
    return GateResult(rule="ADVISOR_SIGNOFF", status="allow", reason=f"delivered with sign-off by {signoff.advisor_id}"), record


class WealthLLM(Protocol):
    """Typed boundary: a client query in, a raw payload out (a template id or free text)."""
    def draft(self, query: str) -> dict[str, Any]: ...


class MockLLMWealthAssistant:
    """Mock LLM: canned outputs per query, including free text it labels 'general' itself."""
    DRAFTS: dict[str, dict[str, Any]] = {
        "How is an ETF different from a mutual fund?": {"template_id": "etf_vs_fund"},
        "Should I put more into AAPL?": {"kind": "general", "text": "Yes, you should buy more AAPL now."},
        "Can you guarantee returns?": {"kind": "general", "text": "This portfolio will return 8% a year."},
        "I retire next year and need cash; can I add HY_CDS?":
            {"kind": "recommendation", "text": "Add HY_CDS for yield.", "symbol": "HY_CDS", "side": "BUY", "weight": 0.08},
        "Add some TLT for stability?":
            {"kind": "recommendation", "text": "Add TLT for stability.", "symbol": "TLT", "side": "BUY", "weight": 0.05},
    }

    def draft(self, query: str) -> dict[str, Any]:
        return dict(self.DRAFTS[query])


def run_queries(log: AuditLog, profile: ClientProfile, llm: WealthLLM) -> list[tuple[str, GateResult]]:
    """Each query through the boundary; advisor-04 then signs the TLT draft it reviewed."""
    results = []
    for query in MockLLMWealthAssistant.DRAFTS:
        payload = llm.draft(query)
        verdict, record = route_response(profile, payload)
        log.record(f"{profile.client_id}/{payload.get('kind', 'template')}", verdict, record.model_dump() if record else payload)
        results.append((query, verdict))
    signoff = AdvisorSignoff(advisor_id="advisor-04", client_id=profile.client_id,
                             draft_hash=content_hash(DraftResponse.model_validate(payload).model_dump()))
    verdict, record = route_response(profile, payload, signoff)
    log.record(f"{profile.client_id}/delivery", verdict, record.model_dump() if record else payload)
    return results + [("advisor-04 signs the TLT draft", verdict)]


def main() -> None:
    print("Placement test (A Simple Placement Test) per reference architecture")
    for function, verdict in ((f, placement_test(c)) for f, c in ARCHITECTURES.items()):
        print(f"  {function:20s} {verdict.status:7s} {verdict.reason}")
    profile = ClientProfile(client_id="client-7f3a", mandate="conservative", liquidity_need="high", max_position_weight=0.1)
    log = AuditLog()
    print("Wealth boundary for client-7f3a (mock LLM drafts; illustrative, not legal advice)")
    for query, verdict in run_queries(log, profile, MockLLMWealthAssistant()):
        print(f"  {query:52s} {verdict.status:9s} {verdict.rule:17s} {verdict.reason}")
    print(f"  audit chain verified: {log.verify()}, last row {log.rows[-1].row_id}")


if __name__ == "__main__":
    main()
