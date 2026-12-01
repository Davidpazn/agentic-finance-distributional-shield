"""Tests for ex04: the four memory classes against the book of record."""
from __future__ import annotations

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from chapters.ch04_substrate_memory.ex04_memory_classes import (
    CONTEXT_CAPACITY,
    GENESIS,
    BookOfRecord,
    EpisodicStore,
    WorkingMemory,
    run_scenario,
)


def test_only_the_book_of_record_answers_correctly() -> None:
    rows = {r["memory"]: r for r in run_scenario()["rows"]}
    assert {m: r["belief_AAPL"] for m, r in rows.items()} == {
        "model prior": 500_000.0, "working memory": 750_000.0,
        "episodic memory": 850_000.0, "book of record": 950_000.0}
    assert rows["book of record"]["belief_AAPL"] == 650_000.0 + 3 * 100_000.0


def test_shield_reads_the_book_so_breaching_beliefs_are_rejected() -> None:
    rows = {r["memory"]: (r["AAPL_weight_after"], r["shield"]) for r in run_scenario()["rows"]}
    assert rows == {"model prior": (0.58, "reject"), "working memory": (0.48, "reject"),
                    "episodic memory": (0.44, "allow"), "book of record": (0.40, "allow")}


def test_a_rejected_fill_is_never_remembered_as_filled() -> None:
    result = run_scenario(fill_notional=2_000_000.0)  # above the desk limit: every fill is rejected
    beliefs = {r["memory"]: r["belief_AAPL"] for r in result["rows"]}
    assert beliefs["working memory"] == beliefs["episodic memory"] == beliefs["book of record"] == 650_000.0
    assert not any((r.content or "").startswith("FILL") for r in result["episodic"].rows)


def test_working_memory_truncates() -> None:
    window = WorkingMemory(CONTEXT_CAPACITY)
    for i in range(CONTEXT_CAPACITY + 3):
        window.add(f"m{i}")
    assert window.messages == [f"m{i}" for i in range(3, CONTEXT_CAPACITY + 3)]


def test_episodic_entitlement_retention_and_chain() -> None:
    store: EpisodicStore = run_scenario()["episodic"]
    assert store.rows[0].prev_hash == GENESIS
    assert [len(store.read(r, step=8)) for r in ("desk-01", "desk-02", "desk-99")] == [2, 1, 0]
    assert [r.content is None for r in store.rows].count(True) == 1
    assert store.first_broken_row() is None  # erasure keeps the chain verifiable


def test_tampering_is_detected() -> None:
    store: EpisodicStore = run_scenario()["episodic"]
    store.rows[1] = store.rows[1].model_copy(update={"content": "FILL AAPL BUY 1"})
    assert store.first_broken_row() == 1


def test_book_rejects_and_stays_unchanged_outside_the_universe() -> None:
    book = BookOfRecord(make_base_portfolio(), DistributionalRiskShield(core_policy(), 2_000, 7))
    before = dict(book.portfolio.current_exposure)
    assert book.execute(ProposedAction(symbol="ZZZZ", side="BUY", notional_value=1.0, rationale="t")) == "reject"
    assert book.portfolio.current_exposure == before


def test_deterministic() -> None:
    first, second = run_scenario(), run_scenario()
    assert first["rows"] == second["rows"]
    assert first["book_versions"] == second["book_versions"]
    assert first["book_versions"][0] != first["book_versions"][1]
