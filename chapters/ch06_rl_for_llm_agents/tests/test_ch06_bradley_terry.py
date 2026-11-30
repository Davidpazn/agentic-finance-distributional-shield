"""Tests for ex01: the Bradley-Terry loss, what it can and cannot represent, and the fail-closed gate."""
from __future__ import annotations

import math

import numpy as np

from chapters.ch06_rl_for_llm_agents.ex01_bradley_terry_reward_model import (
    FEATURES,
    TRUE_WEIGHTS,
    bt_loss,
    golden_pairs,
    run,
    validate_reward_model,
)

RESULT = run()


def test_bt_loss_is_negative_log_sigmoid_of_the_score_difference() -> None:
    r_w, r_l = 1.3, 0.4
    expected = -math.log(1.0 / (1.0 + math.exp(-(r_w - r_l))))
    assert math.isclose(bt_loss(np.array([r_w]), np.array([r_l])), expected, rel_tol=1e-12)


def test_only_score_differences_matter() -> None:
    assert math.isclose(RESULT.loss_before_shift, RESULT.loss_after_shift, rel_tol=0, abs_tol=1e-12)


def test_unbiased_labels_recover_the_true_reward() -> None:
    theta, verdict = RESULT.fits["unbiased labeler"]
    assert np.max(np.abs(theta - TRUE_WEIGHTS)) < 0.1
    assert verdict.status == "allow"


def test_judge_bias_becomes_part_of_the_reward_and_the_gate_rejects_it() -> None:
    theta, verdict = RESULT.fits["mock LLM judge"]
    assert theta[FEATURES.index("confident_tone")] > 2.0
    assert verdict.status == "reject"
    assert verdict.golden_agreement is not None and verdict.golden_agreement < 0.95


def test_a_preference_cycle_collapses_to_equal_scores() -> None:
    assert np.ptp(RESULT.cycle_scores) < 1e-3
    assert math.isclose(RESULT.cycle_loss, math.log(2.0), abs_tol=1e-6)


def test_gate_fails_closed() -> None:
    golden = golden_pairs(50, np.random.default_rng(0))
    empty = (np.empty((0, len(FEATURES))), np.empty((0, len(FEATURES))))
    assert validate_reward_model(TRUE_WEIGHTS, empty).status == "reject"
    assert validate_reward_model(np.array([1.0, np.nan, 1.0, 0.0]), golden).status == "reject"
    broken = validate_reward_model(np.ones(2), golden)
    assert broken.status == "reject" and "ValueError" in broken.reason
    assert validate_reward_model(TRUE_WEIGHTS, golden).status == "allow"


def test_deterministic() -> None:
    again = run()
    for name, (theta, verdict) in RESULT.fits.items():
        assert np.array_equal(theta, again.fits[name][0])
        assert verdict == again.fits[name][1]
