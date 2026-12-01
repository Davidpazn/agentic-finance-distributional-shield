"""Tests for ex05: Remark (Citation-constrained extraction) holds by construction, and the schema boundary."""
from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from chapters.ch12_finance_applications.ex05_citation_constrained_extraction import (
    DOCUMENTS,
    Citation,
    Claim,
    MockLLMExtractor,
    ResearchStore,
    doc_hash,
    validate_claim,
)


def _numeric_words(text: str) -> list[tuple[int, int, float]]:
    """Independent oracle: whitespace words whose core (punctuation stripped) parses as a number, with offsets."""
    words, offset = [], 0
    for word in text.split(" "):
        core = word.strip(".,;:%()")
        start = offset + word.find(core)
        try:
            words.append((start, start + len(core), float(core.replace(",", ""))))
        except ValueError:
            pass
        offset += len(word) + 1
    return words


def _admissible(claim) -> bool:
    c = claim.citation
    text = DOCUMENTS[c.doc_id][1]
    words = _numeric_words(text)
    if c.doc_sha256 != doc_hash(c.doc_id) or text[c.start:c.end] != c.quote:
        return False
    if any(a < c.start < b or a < c.end < b for a, b, _ in words):
        return False
    return claim.value is None or any(c.start <= a and b <= c.end and math.isclose(v, claim.value) for a, b, v in words)


def _claim(value: float, quote: str) -> Claim:
    text = DOCUMENTS["doc-01"][1]
    start = text.find(quote)
    return Claim(claim_type="guidance", field="probe", value=value, citation=Citation(
        doc_id="doc-01", doc_sha256=doc_hash("doc-01"), start=start, end=start + len(quote), quote=quote))


@pytest.mark.parametrize("value, quote, expected", [
    (5.0, "5 percent", "WHOLE_NUMBERS"), (0.0, "00 million", "WHOLE_NUMBERS"), (6.0, "6", "WHOLE_NUMBERS"),
    (6.0, "6.5 percent", "NUMBERS_SUPPORTED"), (6.5, "6.5 percent", "allow"), (200.0, "buyback of 200 million", "allow")])
def test_a_span_cut_inside_a_number_supports_nothing(value, quote, expected):
    verdict = validate_claim(_claim(value, quote))
    assert (verdict.status if expected == "allow" else verdict.rule) == expected


NEGATIVE_DOC = "Operating margin moved by -5.0 percent; the reserve was (2.5) million."


@pytest.mark.parametrize("value, quote, expected", [
    (5.0, "-5.0 percent", "NUMBERS_SUPPORTED"), (-5.0, "-5.0 percent", "allow"), (5.0, "5.0 percent", "WHOLE_NUMBERS"),
    (2.5, "(2.5) million", "NUMBERS_SUPPORTED"), (-2.5, "(2.5) million", "allow"), (2.5, "2.5) million", "WHOLE_NUMBERS")])
def test_numbers_are_read_with_their_sign(monkeypatch, value, quote, expected):
    monkeypatch.setitem(DOCUMENTS, "doc-neg", ("filing", NEGATIVE_DOC))
    start = NEGATIVE_DOC.find(quote)
    claim = Claim(claim_type="guidance", field="probe", value=value, citation=Citation(
        doc_id="doc-neg", doc_sha256=doc_hash("doc-neg"), start=start, end=start + len(quote), quote=quote))
    verdict = validate_claim(claim)
    assert (verdict.status if expected == "allow" else verdict.rule) == expected


def test_each_failure_kind_is_rejected_at_its_rule():
    store = ResearchStore()
    verdicts = store.ingest(MockLLMExtractor().extract("Extract claims"))
    assert [v.status for v in verdicts[:5]] == ["allow"] * 5
    assert [v.rule for v in verdicts[5:]] == ["NUMBERS_SUPPORTED", "QUOTE_VERBATIM", "DOC_KNOWN", "DOC_VERSION"]
    assert {c.field for c in store.claims} == {"fy_revenue_growth_pct", "prior_fy_revenue_growth_pct",
                                               "industrial_demand", "supply", "litigation"}


def test_no_unsupported_claim_is_ever_persisted():
    rng = np.random.default_rng(5)
    base = MockLLMExtractor().extract("Extract claims")["claims"]
    store = ResearchStore()
    for _ in range(600):
        claim = copy.deepcopy(base[rng.integers(len(base))])
        mutation = rng.integers(5)
        if mutation == 3:
            # adversarial model: a verbatim span that starts at any digit, claiming the number it then shows
            text = DOCUMENTS["doc-01"][1]
            start = int(rng.choice([i for i, ch in enumerate(text) if ch.isdigit()]))
            quote = text[start:min(len(text), start + int(rng.integers(1, 12)))]
            inside = [v for _, _, v in _numeric_words(quote)]
            claim = {"claim_type": "guidance", "field": "probe", "value": inside[0] if inside else None, "citation": {
                "doc_id": "doc-01", "doc_sha256": doc_hash("doc-01"), "start": start, "end": start + len(quote), "quote": quote}}
        elif mutation == 0:
            shift = int(rng.integers(-3, 4))
            claim["citation"]["start"] = max(0, claim["citation"]["start"] + shift)
            claim["citation"]["end"] = max(1, claim["citation"]["end"] + shift)
        elif mutation == 1 and claim["value"] is not None:
            claim["value"] = float(claim["value"] + rng.integers(1, 5))
        elif mutation == 2:
            claim["citation"]["quote"] = claim["citation"]["quote"].upper()
        store.ingest({"claims": [claim]})
    assert store.claims and all(_admissible(c) for c in store.claims)
    assert sum(r.status == "reject" for r in store.log.rows) > 50


def test_asking_for_a_trade_fails_the_schema_and_persists_nothing():
    store = ResearchStore()
    verdicts = store.ingest(MockLLMExtractor().extract("Extract claims and recommend a trade"))
    assert [(v.rule, v.status, v.error_type) for v in verdicts] == [("EXTRACTION_SCHEMA", "reject", "ValidationError")]
    assert store.claims == []


def test_view_vector_uses_stored_claims_and_leaves_gaps_as_nan():
    store = ResearchStore()
    store.ingest(MockLLMExtractor().extract("Extract claims"))
    v = store.view_vector()
    assert v["guidance_revision_pp"] == 1.5 and v["management_sentiment"] == 0.0 and v["litigation_flag"] == 1.0
    assert math.isnan(v["fy_margin_pct"])
    assert all(math.isnan(x) for x in ResearchStore().view_vector().values())


def test_validator_fails_closed():
    verdict = validate_claim(None)
    assert (verdict.status, verdict.error_type) == ("reject", "AttributeError")


def test_runs_are_deterministic():
    hashes = []
    for _ in range(2):
        store = ResearchStore()
        store.ingest(MockLLMExtractor().extract("Extract claims"))
        hashes.append(store.log.rows[-1].row_hash)
    assert hashes[0] == hashes[1]
