"""Tests for ex05: the text's retry schedule, parallel latencies, idempotency, and the retry-cost Proposition."""
from __future__ import annotations

import math

import pytest

from agentic_spine import ProposedAction, make_base_portfolio
from chapters.ch08_tool_use.ex05_retries_idempotency import (
    BACKOFF_S,
    call_with_retry,
    expected_cost_as_printed,
    run_demo,
    scripted,
    simulate_cost,
    submit_with_retry,
)


def test_backoff_schedule_is_the_texts() -> None:
    assert BACKOFF_S == (1.0, 2.0, 4.0)
    out = call_with_retry(scripted(*["timeout"] * 4), latency_s=0.5)
    assert out.status == "exhausted: timeout" and out.attempts == 4 and out.elapsed_s == pytest.approx(4 * 0.5 + 7.0)


def test_three_retries_mean_four_attempts_and_three_waits() -> None:
    queue = ["timeout"] * 5
    out = call_with_retry(lambda: queue.pop(0), latency_s=0.0)
    assert out.attempts == 4 == 1 + len(BACKOFF_S) and len(queue) == 1  # a fifth attempt is never made
    assert out.elapsed_s == sum(BACKOFF_S) == 7.0  # exactly three waits: 1 s, 2 s, 4 s


def test_permanent_and_unclassified_errors_are_not_retried() -> None:
    assert call_with_retry(scripted("401"), 0.5).attempts == 1
    unknown = call_with_retry(lambda: {}["missing"], 0.5)
    assert unknown.status == "permanent: KeyError" and unknown.attempts == 1


def test_parallel_pattern_reproduces_the_texts_latencies() -> None:
    demo = run_demo()
    assert demo["sequential"] == pytest.approx(8.1) and demo["parallel"] == pytest.approx(3.1)
    assert round(1 - demo["parallel"] / demo["sequential"], 2) == 0.62


def test_partial_results_drop_only_the_straggler_and_keep_dispatch_order() -> None:
    partial = run_demo()["partial"]
    assert [(name[0], status) for name, status, _ in partial] == [("A", "ok"), ("B", "ok"), ("C", "ok"),
                                                                  ("D", "timed out")]
    assert partial[1][2] == pytest.approx(1.8 + 1.0 + 1.8)


def test_idempotency_key_prevents_the_duplicate_the_shield_allows() -> None:
    result = run_demo()["idempotency"]
    assert result["no key"]["shield"] == ["allow", "allow"] and result["no key"]["booked"] == 2
    assert result["idempotency key"]["shield"] == ["allow", "allow"] and result["idempotency key"]["booked"] == 1
    assert result["key required, none given"] == {"status": "reject: no idempotency key", "attempts": 0,
                                                  "shield": [], "booked": 0}


def test_shield_reject_is_permanent_and_books_nothing() -> None:
    restricted = ProposedAction(symbol="GME", side="BUY", notional_value=50_000.0, rationale="r")
    result = submit_with_retry(restricted, make_base_portfolio(), key="k-1")
    assert result["status"] == "permanent: shield_reject" and result["attempts"] == 1 and result["booked"] == 0


@pytest.mark.parametrize("p, r, printed, success", [(0.95, 3, 1.0525, 0.999875), (0.70, 5, 1.4251, 0.99757)])
def test_retry_cost_as_printed_matches_the_texts_figures(p: float, r: int, printed: float, success: float) -> None:
    assert expected_cost_as_printed(1.0, p, r) == pytest.approx(printed, abs=1e-4)
    mc_cost, mc_success = simulate_cost(1.0, p, r)  # 2,000,000 draws: cost SE about 0.0005
    assert mc_cost == pytest.approx(printed, abs=0.0016) and mc_success == pytest.approx(success, abs=0.0005)
    assert math.isclose(1 - (1 - p) ** r, success, abs_tol=1e-6)


def test_the_tolerances_separate_r_attempts_from_r_plus_one() -> None:
    cost_r1, success_r1 = simulate_cost(1.0, 0.70, 6)  # a simulator off by one attempt
    assert abs(cost_r1 - expected_cost_as_printed(1.0, 0.70, 5)) > 0.0016
    assert abs(success_r1 - (1 - 0.3 ** 5)) > 0.0005


def test_overheads_match_the_texts_rounded_claims() -> None:
    assert round(expected_cost_as_printed(1.0, 0.95, 3) - 1, 2) == 0.05
    assert 0.40 <= expected_cost_as_printed(1.0, 0.70, 5) - 1 < 0.45 and 1 - 0.3 ** 5 > 0.997


def test_demo_is_deterministic() -> None:
    assert run_demo() == run_demo()
