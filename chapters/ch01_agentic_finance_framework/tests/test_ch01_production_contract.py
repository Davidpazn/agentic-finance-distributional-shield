"""Pins the five validities: each defect fails exactly its own validity, and every check fails closed."""
from __future__ import annotations

import pytest

from agentic_spine import make_base_portfolio
from chapters.ch01_agentic_finance_framework import ex05_runtime_sequence as ex05
from chapters.ch01_agentic_finance_framework.ex06_production_contract import (
    VALIDITIES,
    Context,
    cases,
    edit,
    printed_vs_strict,
    recorded,
    validate,
)

BOOK = make_base_portfolio()


def _fails(results: dict) -> list[str]:
    return [name for name, reason in results.items() if reason is not None and reason != "not evaluated"]


def test_validities_as_printed():
    assert VALIDITIES == ("syntactic", "semantic", "financial", "authority", "replay")


def test_each_defect_fails_its_own_validity():
    got = {label: _fails(validate(raw, Context(actor=actor, book=BOOK))) for label, raw, actor in cases()}
    assert got == {
        "clean AAPL buy": [],
        "extra field in proposal": ["syntactic"],
        "cites unretrieved evidence": ["semantic"],
        "restricted symbol GME": ["financial"],
        "desk without entitlement": ["authority"],
        "VaR edited after the fact": ["replay"],
        "execution result edited": ["replay"],
    }


def test_malformed_record_stops_the_other_checks():
    label, raw, actor = cases()[1]
    results = validate(raw, Context(actor=actor, book=BOOK))
    assert [r for name, r in results.items() if name != "syntactic"] == ["not evaluated"] * 4


def test_printed_listing_accepts_what_strict_rejects():
    assert printed_vs_strict() == [
        ("extra field in proposal", True, False),
        ("timestamp 'yesterday'", True, False),
        ("evidence hash 'abc'", True, False),
    ]


def test_unknown_desk_fails_closed():
    results = validate(recorded("Buy 100k AAPL on the pullback."), Context(actor="desk-99", book=BOOK))
    assert results["authority"] == "failed closed on KeyError"


def test_replay_against_another_state_fails():
    other = BOOK.model_copy(update={"current_exposure": {**BOOK.current_exposure, "AAPL": 0.0}})
    results = validate(recorded("Buy 100k AAPL on the pullback."), Context(actor="desk-01", book=other))
    assert results["replay"] == "the recorded state cannot be reconstructed"


def test_missing_state_evidence_fails_closed():
    raw = edit(recorded("Buy 100k AAPL on the pullback."),
               lambda r: r["belief"].update(retrieved_evidence=r["belief"]["retrieved_evidence"][1:]))
    results = validate(raw, Context(actor="desk-01", book=BOOK))
    assert results["replay"] == "failed closed on StopIteration"


@pytest.mark.parametrize("index", range(7))
def test_deterministic(index: int):
    label, raw, actor = cases()[index]
    assert validate(raw, Context(actor=actor, book=BOOK)) == validate(raw, Context(actor=actor, book=BOOK))


def test_replay_compares_the_execution_result():
    label, raw, actor = cases()[6]
    assert validate(raw, Context(actor=actor, book=BOOK))["replay"] == (
        "re-running the adapter gives a different execution result")


def test_evidence_under_another_desks_scope_breaks_authority():
    raw = edit(recorded("Buy 100k AAPL on the pullback."),
               lambda r: r["belief"]["retrieved_evidence"][1].update(permission_scope="desk-07"))
    results = validate(raw, Context(actor="desk-01", book=BOOK))
    assert results["authority"] == "evidence held under another desk's scope than desk-01"


def test_a_belief_that_failed_closed_still_replays(monkeypatch):
    real = ex05.rho
    monkeypatch.setattr(ex05, "rho", lambda book, as_of: real(None, as_of))
    raw = ex05.AgenticFinanceSystem(ex05.MockLLMProposer()).step(0, "req-r", "Buy 100k AAPL").model_dump(mode="json")
    results = validate(raw, Context(actor="desk-01", book=BOOK))
    assert results["replay"] is None and results["financial"].startswith("shield says reject: belief incomplete")
