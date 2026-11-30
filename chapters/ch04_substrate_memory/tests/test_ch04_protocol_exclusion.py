"""Tests for ex11: cheap talk, removal-based protocol exclusion, and the read_tape example."""
from __future__ import annotations

import math

import pytest

from chapters.ch04_substrate_memory.ex11_protocol_exclusion import (
    BIASES,
    FREE_MESSAGES,
    TYPED_MESSAGES,
    cheap_talk_row,
    equilibria,
    grim_trigger_sustainable,
    u_sender,
)


def test_babbling_embeds_every_object_level_equilibrium() -> None:
    assert all(cheap_talk_row(b)["embeds"] for b in BIASES)


def test_strict_in_outcomes_only_when_interests_are_aligned_enough() -> None:
    # Truth-telling needs b^2 <= (1 - |b|)^2 in the state the bias pulls away from, i.e. |b| <= 1/2.
    assert cheap_talk_row(0.5)["strict_in_outcomes"] and not cheap_talk_row(0.51)["strict_in_outcomes"]
    assert cheap_talk_row(-0.3)["strict_in_outcomes"] and not cheap_talk_row(-0.6)["strict_in_outcomes"]
    assert cheap_talk_row(0.1)["outcomes_O_x_C"] == [(0.0, 1.0), (0.5, 0.5)]
    assert cheap_talk_row(0.9)["outcomes_O_x_C"] == cheap_talk_row(0.9)["outcomes_O"] == [(0.5, 0.5)]


def test_the_sender_ideal_skew_is_theta_plus_b() -> None:
    # Crawford-Sobel convention; the game is symmetric in b, so only this pins the sign.
    assert u_sender(0.25, 0, 0.25) == 0.0 and u_sender(0.75, 1, -0.25) == 0.0


def test_as_profiles_the_inclusion_is_strict_even_without_new_outcomes() -> None:
    assert len(equilibria(FREE_MESSAGES, 0.9)) > len(equilibria(TYPED_MESSAGES, 0.9))


@pytest.mark.parametrize("b", BIASES)
def test_removal_conditions_hold_and_the_leak_is_excluded(b: float) -> None:
    row = cheap_talk_row(b)
    assert row["cond_i"] and row["cond_ii"]
    leaked_before = any(len(set(outcome)) > 1 for outcome in row["outcomes_O_x_C"])
    assert leaked_before == (abs(b) <= 0.5)  # removal has something to remove exactly when |b| <= 1/2
    assert not row["leak_after_removal"]


def test_read_tape_collusion_threshold_is_one_half() -> None:
    assert grim_trigger_sustainable(0.5, read_tape=True)
    assert not grim_trigger_sustainable(0.4999, read_tape=True)
    assert not any(grim_trigger_sustainable(d / 100, read_tape=False) for d in range(1, 100))


def test_invalid_inputs_are_refused() -> None:
    for delta in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            grim_trigger_sustainable(delta, read_tape=True)
    with pytest.raises(ValueError):
        equilibria(FREE_MESSAGES, math.nan)


def test_deterministic() -> None:
    assert [cheap_talk_row(b) for b in BIASES] == [cheap_talk_row(b) for b in BIASES]
