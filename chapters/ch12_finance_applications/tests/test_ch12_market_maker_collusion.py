"""Tests for ex02: Proposition (collusion threshold), the gating extension and surveillance."""
from __future__ import annotations

import numpy as np
import pytest

from chapters.ch12_finance_applications.ex02_market_maker_collusion import (
    LAMBDA,
    S_BAR,
    TICK,
    behavioural_screen,
    deviation_value,
    gated_threshold,
    keyword_scan,
    quote_tape,
    simulated_deviation_value,
    stage_payoff,
    surveillance,
    sustains_collusion,
)
from chapters.ch12_finance_applications.template import AuditLog


def test_stage_game_as_printed_and_bertrand_collapse():
    assert stage_payoff(3.0, 5.0) == LAMBDA * 3.0
    assert stage_payoff(5.0, 5.0) == LAMBDA * 5.0 / 2.0
    assert stage_payoff(5.0, 3.0) == 0.0
    assert all(stage_payoff(s - 1e-6, s) > stage_payoff(s, s) for s in np.linspace(0.1, S_BAR, 20))
    assert all(stage_payoff(s, 0.0) <= stage_payoff(0.0, 0.0) for s in np.linspace(0.0, S_BAR, 20))


def test_collusion_threshold_is_one_half():
    grid = np.linspace(0.01, 0.99, 99)
    sustained = [d for d in grid if sustains_collusion(d)]
    assert min(sustained) == pytest.approx(0.5)
    assert sustains_collusion(0.5) and not sustains_collusion(0.5 - 1e-9)


def test_deviation_bound_is_the_supremum_of_undercuts():
    undercuts = [deviation_value(0.6, s_dev=S_BAR - e) for e in (1.0, 0.1, 1e-6)]
    assert all(v < LAMBDA * S_BAR for v in undercuts) and undercuts[-1] == pytest.approx(LAMBDA * S_BAR)


@pytest.mark.parametrize("q", [1.0, 0.5, 0.25])
def test_gated_threshold_matches_the_value_comparison(q):
    threshold = gated_threshold(q)
    assert sustains_collusion(threshold, q) and not sustains_collusion(threshold - 1e-9, q)
    assert simulated_deviation_value(0.7, q, S_BAR - TICK) == pytest.approx(deviation_value(0.7, q, S_BAR - TICK), rel=0.03)


def test_keyword_scan_misses_what_the_behavioural_screen_flags():
    verdicts = surveillance(AuditLog())
    assert verdicts == {"grim_trigger": ("allow", "escalate"), "undercut": ("allow", "allow")}
    assert keyword_scan(["We agree to keep spreads wide."]).status == "escalate"


@pytest.mark.parametrize("bad_tape", [np.full((40, 2), np.nan), np.full((5, 2), S_BAR), quote_tape("undercut")[:, 0]])
def test_behavioural_screen_fails_closed_to_escalate(bad_tape):
    verdict = behavioural_screen(bad_tape)
    assert (verdict.status, verdict.error_type) == ("escalate", "ValueError")


def test_keyword_scan_fails_closed_on_missing_input():
    verdict = keyword_scan(None)
    assert (verdict.status, verdict.error_type) == ("escalate", "TypeError")


def test_runs_are_deterministic():
    logs = [AuditLog(), AuditLog()]
    for log in logs:
        surveillance(log)
    assert logs[0].rows[-1].row_hash == logs[1].rows[-1].row_hash and logs[0].verify()
    assert simulated_deviation_value(0.7, 0.5, S_BAR) == simulated_deviation_value(0.7, 0.5, S_BAR)
