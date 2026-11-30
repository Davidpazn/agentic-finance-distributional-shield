"""Tests for ex07: Financial Document Retrieval, the FinRAG pattern and entitlements at the retrieval boundary."""
from __future__ import annotations

import pytest

from chapters.ch09_context_engineering.ex07_filing_retrieval import (
    QUERIES, Chunk, build_corpus, companion_log_symbols, evaluate, ranked, retrieve,
)

PUBLIC = frozenset({"public"})


@pytest.fixture(scope="module")
def metrics() -> dict[str, dict[str, float]]:
    return {mode: evaluate(mode) for mode in ("flat", "filing year", "metadata-bounded")}


def test_table_rows_carry_their_column_header() -> None:
    rows = [c for c in build_corpus() if c.text.startswith("Income statement")]
    assert len(rows) == 12
    assert all(f"| {c.form} {c.period} |" in c.text for c in rows)


def test_flat_similarity_mixes_issuers_and_leaks(metrics: dict) -> None:
    assert metrics["flat"]["other_issuer"] >= 0.4
    assert metrics["flat"]["leaks"] == 1


def test_metadata_bounded_retrieval_removes_contamination(metrics: dict) -> None:
    bounded = metrics["metadata-bounded"]
    assert (bounded["other_issuer"], bounded["wrong_period"], bounded["leaks"]) == (0.0, 0.0, 0)
    assert bounded["precision"] == pytest.approx(8 / 15) and bounded["recall"] == 1.0
    assert bounded["ndcg"] == pytest.approx(0.778, abs=0.001)
    assert all(bounded[k] > metrics["flat"][k] for k in ("precision", "recall", "ndcg"))


def test_filing_year_is_not_reporting_period() -> None:
    hits = retrieve("What was SEMI-B revenue in fiscal 2024?", build_corpus(), "filing year", PUBLIC)
    assert hits and {c.period for c in hits} == {"FY2023"} and {c.filed[:4] for c in hits} == {"2024"}


def test_restricted_memo_never_reaches_a_public_caller() -> None:
    corpus = build_corpus()
    query = "SEMI-B preliminary Q3 2025 revenue"
    assert retrieve(query, corpus, "metadata-bounded", PUBLIC) == []
    assert "SEMI-B-Q3-2025-memo" in [c.doc_id for c in retrieve(query, corpus, "flat", PUBLIC)]


def test_unknown_entitlements_fail_closed() -> None:
    assert retrieve("What was SEMI-A revenue in fiscal 2024?", build_corpus(), "metadata-bounded", None) == []


def test_retrieval_error_fails_closed() -> None:
    broken = build_corpus() + [Chunk("bad", "SEMI-A", "10-K", "FY2024", "2025-02-19", "public", False, None)]  # type: ignore[arg-type]
    assert retrieve("What was SEMI-A revenue in fiscal 2024?", broken, "metadata-bounded", PUBLIC) == []


def test_companion_log_shows_the_same_contamination() -> None:
    symbols = companion_log_symbols("Q001")
    assert len(symbols) == 6 and "TSLA" not in symbols


def test_evaluation_is_deterministic() -> None:
    assert evaluate("metadata-bounded") == evaluate("metadata-bounded")


def test_restricted_text_does_not_move_a_public_score() -> None:
    corpus = build_corpus()
    stuffed = [c._replace(text="revenue gross margin fiscal 2024 Q2 2025 " * 20) if c.entitlement != "public" else c
               for c in corpus]
    for query in QUERIES:
        assert ranked(query, corpus, "metadata-bounded", PUBLIC) == ranked(query, stuffed, "metadata-bounded", PUBLIC)
