"""Tests for ex06: Proposition (Prompt-selection optimism), the untouched test set, and the search log."""
from __future__ import annotations

import math
from datetime import date

import numpy as np
import pytest
from pydantic import ValidationError

from chapters.appA_technical_appendices.ex06_prompt_selection_optimism import (
    J_TRUE, SIGMA, Period, PromptSearchLog, expected_max_standard_normal, optimism_as_printed, optimism_table,
    select_then_test)

N_TEST = 4_000


@pytest.fixture(scope="module")
def table():
    return {row.k: row for row in optimism_table(n_searches=N_TEST)}


def test_location_scale_identity_holds_draw_by_draw():
    z = np.random.default_rng(3).standard_normal((50, 7))
    j_hat = J_TRUE + SIGMA * z
    assert np.allclose(j_hat.max(axis=1), J_TRUE + SIGMA * z.max(axis=1))


def test_exact_values():
    quad_tol = 1.49e-8  # scipy.integrate.quad's default epsabs and epsrel
    assert expected_max_standard_normal(1) == pytest.approx(0.0, abs=quad_tol)
    assert expected_max_standard_normal(2) == pytest.approx(1.0 / math.sqrt(math.pi), rel=quad_tol)
    assert expected_max_standard_normal(10) == pytest.approx(1.5388, abs=5e-5)


def test_simulated_optimism_matches_sigma_times_expected_max(table):
    for row in table.values():
        assert abs(row.monte_carlo - row.exact) <= 4.0 * row.monte_carlo_se, row.k


def test_printed_approximation_is_an_upper_bound_that_tightens_slowly(table):
    ratios = [table[k].text_approximation / table[k].exact for k in (2, 10, 100, 1000)]
    assert all(r > 1.0 for r in ratios) and ratios == sorted(ratios, reverse=True)
    assert [round(r, 2) for r in ratios[1:]] == [1.39, 1.21, 1.15]
    assert optimism_as_printed(1000, SIGMA) == pytest.approx(SIGMA * math.sqrt(2 * math.log(1000)))


def test_untouched_test_score_carries_no_selection_optimism():
    validation, test = select_then_test(100, n_searches=N_TEST)
    se = SIGMA / math.sqrt(N_TEST)
    assert abs(test - J_TRUE) <= 4.0 * se
    assert validation - J_TRUE == pytest.approx(SIGMA * expected_max_standard_normal(100), abs=0.02)


def valid_log(**changes):
    log = dict(prompt_family="family-a", number_of_trials=100, selection_criterion="highest validation Sharpe ratio",
               training_period=Period(start=date(2023, 1, 2), end=date(2024, 6, 28)),
               validation_period=Period(start=date(2024, 7, 1), end=date(2025, 6, 30)),
               test_period=Period(start=date(2025, 7, 1), end=date(2025, 12, 31)),
               selected_on=date(2026, 1, 15), test_evaluated_on=[date(2026, 1, 16)], final_test_result=0.5)
    return PromptSearchLog(**{**log, **changes})


def test_valid_search_log_records_the_printed_fields():
    log = valid_log()
    for field in ("prompt_family", "number_of_trials", "selection_criterion", "validation_period", "final_test_result"):
        assert field in PromptSearchLog.model_fields
    assert log.number_of_trials == 100


@pytest.mark.parametrize("changes", [
    {"test_evaluated_on": [date(2026, 1, 10)]},
    {"test_evaluated_on": [date(2026, 1, 16), date(2026, 2, 1)]},
    {"test_evaluated_on": []},
    {"validation_period": Period(start=date(2024, 6, 1), end=date(2025, 6, 30))},
    {"test_period": Period(start=date(2025, 6, 1), end=date(2025, 12, 31))},
    {"number_of_trials": 0},
])
def test_flawed_search_logs_are_rejected(changes):
    with pytest.raises(ValidationError):
        valid_log(**changes)


def test_period_cannot_end_before_it_starts():
    with pytest.raises(ValidationError):
        Period(start=date(2025, 1, 2), end=date(2025, 1, 1))


def test_deterministic_for_a_fixed_seed():
    assert optimism_table(n_searches=500, seed=9) == optimism_table(n_searches=500, seed=9)
    assert select_then_test(10, n_searches=500, seed=9) == select_then_test(10, n_searches=500, seed=9)
