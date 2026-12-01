"""Tests for ex05: Empirical Claim (Position Bias), Corollary (Optimal Critical Information Placement), Prompt Caching."""
from __future__ import annotations

import numpy as np
import pytest

from chapters.ch09_context_engineering.ex01_context_packet import scenario_packets
from chapters.ch09_context_engineering.ex05_render_placement_cache import (
    BETAS, PromptCache, admit_cached_prefix, decay_as_printed, mean_attention, run, segments, stable_prefix, u_shaped,
)


@pytest.fixture(scope="module")
def result() -> dict[str, object]:
    return run()


def test_definition_sums_to_one_over_positions() -> None:
    rng = np.random.default_rng(1)
    weights = mean_attention(rng.normal(size=(4, 8)), rng.normal(size=(4, 50, 8)), np.zeros(50))
    assert weights.sum() == pytest.approx(1.0) and np.all(weights > 0)


def test_definition_matches_a_per_head_softmax() -> None:
    rng = np.random.default_rng(2)
    q, k = rng.normal(size=(3, 4)), rng.normal(size=(3, 20, 4))
    per_head = [np.exp(k[h] @ q[h] / 2.0) / np.exp(k[h] @ q[h] / 2.0).sum() for h in range(3)]
    assert np.allclose(mean_attention(q, k, np.zeros(20)), np.mean(per_head, axis=0))


def test_log_recency_bias_is_an_identity_for_the_printed_law(result: dict[str, object]) -> None:
    assert result["identity_gap"] < 1e-15


@pytest.mark.parametrize("beta", BETAS)
def test_printed_law_gives_position_one_the_least_attention(beta: float) -> None:
    length = 1_000
    profile = decay_as_printed(length, beta)
    assert np.all(np.diff(profile) > 0)
    assert profile[0] / profile[-1] == pytest.approx(length ** -beta)
    assert profile[: length // 10].sum() < 0.10 < profile[-(length // 10):].sum()


@pytest.mark.parametrize("beta", BETAS)
def test_primacy_needs_the_extra_term(beta: float) -> None:
    assert u_shaped(1_000, beta)[: 100].sum() > 0.10


def test_beginning_beats_the_middle_only_with_a_primacy_term(result: dict[str, object]) -> None:
    s = result["system_only"]
    assert s[("planned", "as printed")] < s[("naive", "as printed")]
    assert s[("planned", "U-shaped")] > s[("naive", "U-shaped")]


@pytest.mark.parametrize("profile", ["as printed", "U-shaped"])
@pytest.mark.parametrize("beta", BETAS)
def test_restating_constraints_before_the_task_raises_critical_attention(
        result: dict[str, object], profile: str, beta: float) -> None:
    attention = result["attention"]
    assert attention[("planned", profile, beta)] > attention[("naive", profile, beta)]


def test_stable_prefix_is_cached_and_keyed_by_versions(result: dict[str, object]) -> None:
    assert result["cached_share"]["planned"] > 0.0 and result["cached_share"]["naive"] == 0.0
    assert result["hit_after_change"] is False


def test_prefix_that_outlived_its_policy_is_rejected(result: dict[str, object]) -> None:
    assert result["fresh_reuse"] == "reuse"
    assert result["stale_reuse"].startswith("reject")


def test_prefix_check_fails_closed_on_error() -> None:
    assert admit_cached_prefix("SYSTEM: desk-01", None).startswith("reject: prefix check failed closed on")  # type: ignore[arg-type]


def test_prefix_without_a_policy_version_is_rejected() -> None:
    assert admit_cached_prefix("SYSTEM: desk-01", scenario_packets()["complete"]).startswith("reject")


def test_run_is_deterministic() -> None:
    assert run() == run()


def test_the_cache_key_includes_the_versions() -> None:
    packet = scenario_packets()["complete"]
    prefix, cache = stable_prefix(segments(packet, True, "req-0001")), PromptCache()
    cache.lookup(prefix, packet.versions)
    assert cache.lookup(prefix, packet.versions) is True
    assert cache.lookup(prefix, {**packet.versions, "validator": "distributional-shield/v2"}) is False


def test_only_the_system_line_counts_as_the_prefix_version() -> None:
    packet = scenario_packets()["complete"]
    current = packet.versions["policy"]
    stale = f"SYSTEM: desk-01; policy Core teaching policy@00000000; desk limit 1,000,000\nNOTE: see policy {current};"
    assert admit_cached_prefix(stale, packet).startswith("reject")
