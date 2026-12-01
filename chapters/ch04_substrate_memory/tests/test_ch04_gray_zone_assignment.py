"""Tests for ex03: the gray-zone diagnostic against the chapter's worked table."""
from __future__ import annotations

import math

import pytest

from chapters.ch04_substrate_memory.ex03_gray_zone_assignment import (
    BOUNDARY,
    DETERMINISTIC,
    DRAFT,
    STOP,
    GrayZoneScores,
    Thresholds,
    assign,
    autonomy_permitted,
    band_reading_rows,
    coverage,
    rules_matched,
    scores,
    threshold_search,
    worked_table_rows,
)

DEFAULT = Thresholds(d0=0.5, v0=0.5, u0=0.5, r0=0.5)
HIGH_CUT = Thresholds(d0=0.65, v0=0.65, u0=0.65, r0=0.65)
BANDS = {"L": (0.0, 1 / 3), "M": (1 / 3, 2 / 3), "H": (2 / 3, 1.0)}
COVENANTS, CLIENT = "Extract covenants from a loan agreement", "Draft client explanation from approved numbers"
SETTLEMENT, ANALYST = "Close settlement exception", '"Act like a senior analyst"'


def test_band_reading_reproduces_every_row_with_in_band_scores() -> None:
    rows = band_reading_rows(DEFAULT)
    assert all(r["reproduced"] for r in rows)
    for r in rows:
        assert assign(scores(r["witness"]), DEFAULT)[0] == r["line"]
        for level, score in zip(r["DVUR"].split("/"), r["witness"]):
            low, high = BANDS[level]
            assert low <= score < high or (level == "H" and score == high)


def test_single_score_reading_reproduces_four_rows() -> None:
    missed = [r["task"] for r in worked_table_rows(HIGH_CUT) if not r["reproduced"]]
    assert missed == [CLIENT, SETTLEMENT]


def test_no_threshold_choice_reproduces_more_than_four_rows() -> None:
    best, misses = threshold_search()
    assert best == 4
    # Same R = Medium, different printed lines; same U = Medium, different printed lines.
    for missed in misses:
        assert len(set(missed) & {COVENANTS, CLIENT}) == 1
        assert len(set(missed) & {SETTLEMENT, ANALYST}) == 1


def test_diagnostic_as_printed_has_gaps_and_overlaps() -> None:
    # No line: D >= d0, V < v0, U < u0 (2 x 2 x 2 x 4 grid points); two lines: D, V, U all >= threshold.
    assert coverage(DEFAULT) == {"profiles": 256, "match_no_line": 32, "match_two_lines": 32}


def test_printed_operators_at_the_thresholds() -> None:
    def lines(d: float, v: float, u: float, r: float) -> list[str]:
        return rules_matched(GrayZoneScores(**scores((d, v, u, r))), HIGH_CUT)
    assert lines(0.65, 0.65, 0.65, 0.65) == [DETERMINISTIC, DRAFT]  # ">=" on D, V, U and R
    assert lines(0.2, 0.2, 0.65, 0.65) == [DRAFT]                   # R = r0 is not "< r0"
    assert lines(0.2, 0.2, 0.65, 0.2) == [BOUNDARY]                 # U = u0 is not "< u0"
    assert lines(0.2, 0.2, 0.64, 0.2) == [STOP]
    assert lines(0.65, 0.2, 0.2, 0.2) == []                         # D = d0 is not "< d0"


def test_lines_two_to_four_never_read_v() -> None:
    assert assign(scores((0.2, 0.0, 0.8, 0.2)), DEFAULT) == (BOUNDARY, "")
    assert assign(scores((0.2, 1.0, 0.8, 0.2)), DEFAULT) == (BOUNDARY, "")


def test_rule_one_wins_and_unmatched_profiles_stop() -> None:
    overlap = {"deterministic_coverage": 0.8, "verifiability": 0.8, "ambiguity": 0.8, "irreversibility": 0.2}
    gap = {"deterministic_coverage": 0.8, "verifiability": 0.2, "ambiguity": 0.2, "irreversibility": 0.8}
    assert assign(overlap, DEFAULT) == (DETERMINISTIC, "")
    assert assign(gap, DEFAULT) == (STOP, "")


@pytest.mark.parametrize("bad", [
    {"deterministic_coverage": math.nan, "verifiability": 0.9, "ambiguity": 0.1, "irreversibility": 0.1},
    {"deterministic_coverage": 1.4, "verifiability": 0.9, "ambiguity": 0.1, "irreversibility": 0.1},
    {"deterministic_coverage": 0.9, "verifiability": 0.9, "ambiguity": 0.1},
])
def test_invalid_scores_fail_closed(bad: dict) -> None:
    assert assign(bad, DEFAULT) == (STOP, "ValidationError")


def test_autonomy_caps() -> None:
    assert autonomy_permitted(BOUNDARY, "L3") and not autonomy_permitted(BOUNDARY, "L4")
    assert autonomy_permitted(DRAFT, "L2") and not autonomy_permitted(DRAFT, "L3")
    assert not any(autonomy_permitted(a, "L6+") for a in (DETERMINISTIC, BOUNDARY, DRAFT, STOP))
    assert not autonomy_permitted(BOUNDARY, "L9") and not autonomy_permitted("unknown", "L0")


def test_deterministic() -> None:
    assert threshold_search() == threshold_search()
