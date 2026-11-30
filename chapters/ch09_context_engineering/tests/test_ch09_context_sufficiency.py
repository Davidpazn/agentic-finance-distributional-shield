"""Tests for ex02: Definition (Approximate context sufficiency) on Order Book State Compression."""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pytest

from chapters.ch09_context_engineering.contracts import estimated_tokens
from chapters.ch09_context_engineering.ex02_context_sufficiency import (
    CHI, DEPTH_BUCKET, EPSILON_STAR, HARD_FIELDS, TEXT_NUMBERS, TEXT_REDUCTION, Chi, PhiBook, bucketed,
    check_snapshot, phi_book, run, summarize, synthetic_history, tv_distance, view_from_phi,
)


@pytest.fixture(scope="module")
def results() -> dict[str, dict[str, float]]:
    return run()


def test_six_features_and_the_printed_reduction() -> None:
    assert len(PhiBook.model_fields) == 6
    assert 1 - 6 / TEXT_NUMBERS == pytest.approx(TEXT_REDUCTION)


def test_phi_token_cost_does_not_grow_with_book_depth() -> None:
    tokens = {n: estimated_tokens(phi_book(synthetic_history(np.random.default_rng(7), n_levels=n)).model_dump_json())
              for n in (20, 50, 200)}
    assert max(tokens.values()) - min(tokens.values()) <= 3


def test_tv_distance_is_the_supremum_over_events() -> None:
    rng = np.random.default_rng(3)
    p, q = rng.dirichlet(np.ones(4)), rng.dirichlet(np.ones(4))
    events = [list(b) for r in range(5) for b in combinations(range(4), r)]
    assert tv_distance(p, q) == pytest.approx(max(abs(p[b].sum() - q[b].sum()) for b in events))


def test_full_history_is_trivially_sufficient(results: dict[str, dict[str, float]]) -> None:
    row = results["H_t (full book and tape)"]
    assert row["max_eps"] == 0.0 and row["sufficient"] == 1.0


def test_phi_book_keeps_the_hard_field_exact(results: dict[str, dict[str, float]]) -> None:
    row = results["Phi_book (6 features)"]
    assert row["hard_exact"] == 1.0 and row["k_flips"] == 0 and row["failed"] == 0
    assert 0.0 < row["sufficient"] < 1.0


def test_bucketing_is_close_in_law_but_never_sufficient(results: dict[str, dict[str, float]]) -> None:
    exact, lossy = results["Phi_book (6 features)"], results["Phi_book, depth bucketed"]
    assert abs(lossy["mean_eps"] - exact["mean_eps"]) < 0.01
    assert lossy["hard_exact"] == 0.0 and lossy["sufficient"] == 0.0 and lossy["k_flips"] > 0
    rng = np.random.default_rng(11)
    checks = [check_snapshot(CHI["Phi_book, depth bucketed"], synthetic_history(rng)) for _ in range(50)]
    assert any(eps <= EPSILON_STAR and not exact_field for eps, exact_field, _ in checks)


def test_dropping_depth_fails_the_statistical_half(results: dict[str, dict[str, float]]) -> None:
    assert results["mid and spread only"]["max_eps"] > EPSILON_STAR
    assert results["mid and spread only"]["mean_eps"] > 5 * results["Phi_book (6 features)"]["mean_eps"]


def test_empty_top_of_book_fails_closed() -> None:
    h = synthetic_history(np.random.default_rng(5))
    empty = h._replace(bid_sz=np.where(np.arange(len(h.bid_sz)) == 0, 0.0, h.bid_sz),
                       ask_sz=np.where(np.arange(len(h.ask_sz)) == 0, 0.0, h.ask_sz))
    eps, exact, flipped = check_snapshot(CHI["Phi_book (6 features)"], empty)
    assert np.isnan(eps) and not exact and not flipped
    summary = summarize(CHI["Phi_book (6 features)"], [empty])
    assert summary["failed"] == 1 and summary["sufficient"] == 0.0


def test_thin_true_ladder_fails_closed() -> None:
    h = synthetic_history(np.random.default_rng(5), n_levels=3)
    assert np.isnan(check_snapshot(CHI["Phi_book (6 features)"], h)[0])


def test_runs_are_deterministic() -> None:
    assert run(n_snapshots=40) == run(n_snapshots=40)


def test_rounding_map_is_not_exact_even_where_depth_20_survives_rounding() -> None:
    h = synthetic_history(np.random.default_rng(5))
    depth_20 = phi_book(h).depth_20
    top_up = np.ceil(depth_20 / DEPTH_BUCKET) * DEPTH_BUCKET - depth_20 or DEPTH_BUCKET
    crafted = h._replace(bid_sz=h.bid_sz + np.where(np.arange(len(h.bid_sz)) == 19, top_up, 0.0))
    assert phi_book(crafted).depth_20 % DEPTH_BUCKET == 0
    assert bucketed(phi_book(crafted)).depth_20 == phi_book(crafted).depth_20
    assert check_snapshot(CHI["Phi_book, depth bucketed"], crafted)[1] is False
    assert check_snapshot(CHI["Phi_book (6 features)"], crafted)[1] is True


def test_a_map_that_claims_losslessness_but_rounds_is_caught() -> None:
    liar = Chi(lambda h: view_from_phi(bucketed(phi_book(h))), HARD_FIELDS)
    rng = np.random.default_rng(11)
    assert not any(check_snapshot(liar, synthetic_history(rng))[1] for _ in range(20))
