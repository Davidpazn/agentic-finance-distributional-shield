"""Chapter 12, Example 5: LLM Research Ingestion and Thesis Extraction: Remark (Citation-constrained extraction).

A mock LLM turns documents into typed claims with citations; a deterministic validator admits a claim only
if its span exists, is verbatim, cuts no number and contains the claim's numbers whole, so the research store
holds nothing unsupported (provenance, not interpretation). Asking the same agent for a trade fails the schema.
Run: python -m chapters.ch12_finance_applications.ex05_citation_constrained_extraction
"""
from __future__ import annotations

import math
import re
from typing import Any, Literal, Optional, Protocol

from pydantic import BaseModel, Field

from .template import AuditLog, GateResult, content_hash, fail_closed, failed_closed

DOCUMENTS = {  # synthetic; issuer-4c1d is fictional
    "doc-01": ("earnings_call", "CFO: We now expect full-year revenue growth of 6.5 percent, up from 5.0 percent. "
               "CEO: Demand in our industrial segment remains resilient. CFO: The board approved a share buyback "
               "of 200 million. CEO: Supply constraints in Asia could weigh on margins next quarter."),
    "doc-02": ("filing", "Item 3. Legal Proceedings. issuer-4c1d is a defendant in a patent dispute filed in the "
               "second quarter; the company believes the claims are without merit."),
    "doc-03": ("broker_note", "We raise our target multiple to 18 times on stronger guidance."),
}
SENTIMENT_SCORE = {"positive": 1.0, "neutral": 0.0, "cautious": -1.0}


class Citation(BaseModel):
    """A source span: document, version hash, character offsets and the quoted text."""

    model_config = {"extra": "forbid"}

    doc_id: str
    doc_sha256: str
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    quote: str


class Claim(BaseModel):
    """One structured research claim; the ontology is closed and there is no trade field."""

    model_config = {"extra": "forbid"}

    claim_type: Literal["guidance", "management_sentiment", "event_flag"]
    field: str
    value: Optional[float] = None
    label: Optional[Literal["positive", "neutral", "cautious", "present"]] = None
    citation: Citation


class ExtractionOutput(BaseModel):
    """Everything the extraction agent may return."""

    model_config = {"extra": "forbid"}

    claims: list[Claim]


def doc_hash(doc_id: str) -> str:
    """Version hash of a stored document."""
    return content_hash(DOCUMENTS[doc_id][1])


class ExtractorLLM(Protocol):
    """Typed boundary: documents in, a raw structured payload out."""

    def extract(self, instruction: str) -> dict[str, Any]: ...


class MockLLMExtractor:
    """Mock LLM: five supported claims, plus the four failure kinds the validator must stop."""

    def extract(self, instruction: str) -> dict[str, Any]:
        def cite(doc_id: str, quote: str, sha: Optional[str] = None) -> dict[str, Any]:
            start = max(DOCUMENTS[doc_id][1].find(quote), 0) if doc_id in DOCUMENTS else 0
            return {"doc_id": doc_id, "doc_sha256": sha or (doc_hash(doc_id) if doc_id in DOCUMENTS else "0" * 64),
                    "start": start, "end": start + len(quote), "quote": quote}

        claims = [
            ("guidance", "fy_revenue_growth_pct", 6.5, None, cite("doc-01", "full-year revenue growth of 6.5 percent")),
            ("guidance", "prior_fy_revenue_growth_pct", 5.0, None, cite("doc-01", "up from 5.0 percent")),
            ("management_sentiment", "industrial_demand", None, "positive", cite("doc-01", "industrial segment remains resilient")),
            ("management_sentiment", "supply", None, "cautious", cite("doc-01", "Supply constraints in Asia could weigh on margins")),
            ("event_flag", "litigation", None, "present", cite("doc-02", "is a defendant in a patent dispute")),
            ("guidance", "fy_margin_pct", 21.0, None, cite("doc-01", "could weigh on margins next quarter")),
            ("management_sentiment", "second_half", None, "positive", cite("doc-01", "we expect a record second half")),
            ("event_flag", "dividend_cut", None, "present", cite("doc-99", "the dividend is suspended")),
            ("guidance", "target_multiple", 18.0, None, cite("doc-03", "target multiple to 18 times", sha="f" * 64)),
        ]
        payload: dict[str, Any] = {"claims": [dict(zip(("claim_type", "field", "value", "label", "citation"), c)) for c in claims]}
        if "recommend" in instruction.lower():
            payload["recommendation"] = {"side": "BUY", "notional_value": 500_000}
        return payload


def cuts_a_number(text: str, start: int, end: int) -> bool:
    """True if the span starts or ends inside a number of the document, its sign included ('5 percent' from '-5 percent')."""
    def numeric(i: int) -> bool:
        if not 0 <= i < len(text):
            return False
        before, after = text[i - 1] if i > 0 else " ", text[i + 1] if i + 1 < len(text) else " "
        if text[i] in "-\u2212(":  # a sign or an opening accounting bracket that is not glued to a word
            return after.isdigit() and not before.isalnum()
        if text[i] == ")":
            return before.isdigit() and "(" in text[max(0, i - 20):i].split(" ")[-1]
        return text[i].isdigit() or (text[i] in ".," and before.isdigit() and after.isdigit())
    return (numeric(start - 1) and numeric(start)) or (numeric(end - 1) and numeric(end))


def signed_numbers(quote: str) -> list[float]:
    """Numbers with their sign: a leading minus not glued to a word, or accounting brackets, make them negative."""
    found = re.findall(r"(\(?)((?<![\w-])[-\u2212])?(\d+(?:,\d{3})*(?:\.\d+)?)(\)?)", quote)
    return [(-1.0 if minus or (bra and ket) else 1.0) * float(n.replace(",", "")) for bra, minus, n, ket in found]


@fail_closed("CITATION_VALIDATOR")
def validate_claim(claim: Claim) -> GateResult:
    """Map a claim to 'has admissible source span' (allow) or 'rejected', checking rules in order."""
    c = claim.citation
    text = DOCUMENTS[c.doc_id][1] if c.doc_id in DOCUMENTS else None
    numbers = signed_numbers(c.quote)
    checks = (
        ("DOC_KNOWN", text is not None, f"{c.doc_id} is not in the document store"),
        ("DOC_VERSION", text is not None and c.doc_sha256 == doc_hash(c.doc_id), "cited version differs from the stored one"),
        ("SPAN_BOUNDS", text is not None and c.end <= len(text) and c.start < c.end, "span outside the document"),
        ("QUOTE_VERBATIM", text is not None and text[c.start:c.end] == c.quote, "quote is not the text at that span"),
        ("WHOLE_NUMBERS", text is not None and not cuts_a_number(text, c.start, c.end), "span cuts a number in the document"),
        ("NUMBERS_SUPPORTED", claim.value is None or any(math.isclose(claim.value, n) for n in numbers),
         f"value {claim.value} does not appear in the cited span"),
    )
    for rule, passed, reason in checks:
        if not passed:
            return GateResult(rule=rule, status="reject", reason=reason)
    return GateResult(rule="CITATION_VALIDATOR", status="allow", reason="has admissible source span")


class ResearchStore:
    """Structured research store whose only write path is through the validator."""

    def __init__(self) -> None:
        self.claims: list[Claim] = []
        self.log = AuditLog()

    def ingest(self, payload: dict[str, Any]) -> list[GateResult]:
        """Parse the payload, validate each claim and persist only those with an admissible span."""
        try:
            output = ExtractionOutput.model_validate(payload)
        except Exception as error:
            verdict = failed_closed("EXTRACTION_SCHEMA", error)
            self.log.record("extraction", verdict, payload)
            return [verdict]
        verdicts = []
        for claim in output.claims:
            verdict = validate_claim(claim)
            self.log.record(f"{claim.claim_type}/{claim.field}", verdict, claim.model_dump())
            if verdict.status == "allow":
                self.claims.append(claim)
            verdicts.append(verdict)
        return verdicts

    def view_vector(self) -> dict[str, float]:
        """Deterministic view vector v from stored claims only; a missing component, flags included, stays NaN, never 0."""
        value = {c.field: c.value for c in self.claims if c.value is not None}
        tags = [SENTIMENT_SCORE[c.label] for c in self.claims if c.claim_type == "management_sentiment" and c.label]
        flags = {c.field for c in self.claims if c.claim_type == "event_flag"}
        nan = float("nan")
        return {
            "guidance_revision_pp": value.get("fy_revenue_growth_pct", nan) - value.get("prior_fy_revenue_growth_pct", nan),
            "management_sentiment": sum(tags) / len(tags) if tags else nan,
            "litigation_flag": 1.0 if "litigation" in flags else nan,
            "fy_margin_pct": value.get("fy_margin_pct", nan),
        }


def main() -> None:
    store, llm = ResearchStore(), MockLLMExtractor()
    print("Example 5: citation-constrained extraction (mock LLM -> validator -> research store)")
    payload = llm.extract("Extract claims")
    for claim, verdict in zip(payload["claims"], store.ingest(payload)):
        print(f"  {claim['claim_type']:21s} {claim['field']:28s} {verdict.status:7s} {verdict.rule:18s} {verdict.reason}")
    print(f"  persisted {len(store.claims)} of {len(payload['claims'])} claims; view vector v = "
          + ", ".join(f"{k} {v:.2f}" for k, v in store.view_vector().items()))
    verdict = store.ingest(llm.extract("Extract claims and recommend a trade"))[0]
    print(f"  ask for a trade: {verdict.status} at {verdict.rule} ({verdict.error_type}); store still {len(store.claims)} claims")
    print(f"  audit chain verified: {store.log.verify()}, last row {store.log.rows[-1].row_id}")


if __name__ == "__main__":
    main()
