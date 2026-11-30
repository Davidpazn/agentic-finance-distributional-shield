"""Tests for ex03: the Compress Strategy and the Four-Strategy section's worked arithmetic."""
from __future__ import annotations

from chapters.ch09_context_engineering.contracts import estimated_tokens
from chapters.ch09_context_engineering.ex03_compression_pipeline import (
    BUDGET_TOKENS, DEDUP_THRESHOLD, POLICY, Segment, deduplicate, desk_trace, prune, run, similarity,
    worked_numbers,
)


def test_worked_arithmetic_matches_the_text_except_two_rows() -> None:
    rows = {item: (computed, agrees) for item, _, computed, agrees in worked_numbers()}
    assert rows["write: 5 steps x 2K, no scratchpad"] == ("30K", True)
    assert rows["write: reduction at 12-15K"] == ("50%-60%", True)
    assert rows["compress: saving on 20,000 tokens"] == ("$0.40", True)
    assert rows["isolate: shared / isolated per hour"] == ("$720 / $186", True)
    assert rows["namespaces: net savings per month"] == ("$485", True)
    assert rows["compress: saving / $0.10 summarizer"] == ("4x", False)
    assert rows["isolate: savings per 30-day month"] == ("$384.5K", False)


def test_snapshots_one_minute_apart_are_near_duplicates() -> None:
    trace = desk_trace()
    stale, current = (s for s in trace if s.key == "positions")
    assert similarity(stale.text, current.text) >= DEDUP_THRESHOLD


def test_naive_dedup_keeps_the_stale_snapshot() -> None:
    kept = deduplicate(desk_trace(), hard_exact=False)
    assert [s.text[:22] for s in kept if s.key == "positions"] == ["positions as of 14:55:"]


def test_hard_exact_dedup_keeps_the_latest_snapshot_and_one_policy_copy() -> None:
    kept = deduplicate(desk_trace())
    assert [s.text[:22] for s in kept if s.key == "positions"] == ["positions as of 14:56:"]
    assert sum(s.text == POLICY for s in kept) == 1


def test_prune_keeps_hard_fields_order_and_budget() -> None:
    deduped = deduplicate(desk_trace())
    pruned = prune(deduped)
    assert pruned is not None
    assert all(s in pruned for s in deduped if s.hard)
    assert pruned == [s for s in deduped if s in pruned]
    assert sum(estimated_tokens(s.text) for s in pruned) <= BUDGET_TOKENS


def test_budget_below_the_hard_fields_and_task_is_refused() -> None:
    deduped = deduplicate(desk_trace())
    required = sum(estimated_tokens(s.text) for s in deduped if s.hard or s.kind == "user")
    assert prune(deduped, required) is not None
    assert prune(deduped, required - 1) is None


def test_adv_is_a_hard_field_and_the_task_survives_pruning() -> None:
    pruned = prune(deduplicate(desk_trace()))
    assert pruned is not None
    assert any(s.key == "adv:AAPL" for s in pruned) and any(s.kind == "user" for s in pruned)
    hard_only = sum(estimated_tokens(s.text) for s in deduplicate(desk_trace()) if s.hard)
    assert prune(deduplicate(desk_trace()), hard_only) is None


def test_scoring_error_fails_closed() -> None:
    broken = deduplicate(desk_trace()) + [Segment("tool", "", False)]
    assert prune(broken) is None


def test_runs_are_deterministic() -> None:
    assert run() == run()
