"""Tests for ex04: the three propositions, the T* table, the correlated-errors extension and the budget gate."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import binom

from chapters.ch12_finance_applications import ex04_horizon_budget as ex04

P, T, RHO = ex04.P, ex04.T_YEAR, ex04.RHO


def test_independence_numbers_match_the_text():
    m = ex04.independent_moments(P, T)
    assert (round(m["mean"], 2), round(m["sd"], 2), round(m["clean"], 3)) == (1.26, 1.12, 0.283)


def test_correlated_sd_matches_the_text_and_is_about_five_times_larger():
    sd = ex04.correlated_sd(P, T, RHO)
    assert round(sd, 1) == ex04.TEXT["sd_correlated"]
    assert 4.5 < sd / ex04.independent_moments(P, T)["sd"] < 5.5


def test_horizon_budget_table_matches_the_text_and_the_definition():
    for p, row in ex04.TEXT_TABLE.items():
        for printed, eps in zip(row, ex04.EPSILONS):
            computed = ex04.horizon_budget(p, eps)
            longest = max(t for t in range(0, 2_000) if p**t >= 1 - eps - 1e-15)
            assert computed == printed == longest


def test_kl_bound_dominates_the_exact_tail():
    for k in range(2, 40):
        assert binom.sf(k - 1, T, 1 - P) <= ex04.kl_tail_bound(P, T, k)


def test_monte_carlo_agrees_with_the_propositions():
    years = ex04.simulate_years(P, T, RHO, n=100_000)
    m = ex04.independent_moments(P, T)
    assert years["independent"].mean() == pytest.approx(m["mean"], rel=0.02)
    assert years["independent"].std() == pytest.approx(m["sd"], rel=0.02)
    assert years["correlated"].std() == pytest.approx(ex04.correlated_sd(P, T, RHO), rel=0.05)


def test_beta_binomial_extension_has_the_propositions_variance_and_a_heavier_tail():
    pmf = np.array([ex04.beta_binomial_pmf(k, P, T, RHO) for k in range(T + 1)])
    mean = (np.arange(T + 1) * pmf).sum()
    variance = ((np.arange(T + 1) - mean) ** 2 * pmf).sum()
    assert pmf.sum() == pytest.approx(1.0) and mean == pytest.approx(T * (1 - P))
    assert math.sqrt(variance) == pytest.approx(ex04.correlated_sd(P, T, RHO), rel=1e-6)
    assert pmf[0] > 3 * ex04.independent_moments(P, T)["clean"]
    assert pmf[10:].sum() > 1e4 * binom.sf(9, T, 1 - P)


def test_gate_escalates_after_t_star_and_renews_on_review():
    log = ex04.run_gate()
    by_day = {}
    for row in log.rows:
        by_day.setdefault(row.case_id, []).append((row.rule, row.status))
    assert all(by_day[f"day-{d:02d}"] == [("DISTRIBUTIONAL_SHIELD", "allow")] for d in range(1, 11))
    assert by_day["day-11"] == [("AUTONOMY_BUDGET", "escalate")]
    assert by_day["day-12"] == [("SUPERVISOR_REVIEW", "allow"), ("DISTRIBUTIONAL_SHIELD", "allow")]
    assert log.verify()


def test_zero_budget_escalates_the_first_decision():
    assert ex04.AutonomyBudget(0.99, 0.001).check().status == "escalate"


@pytest.mark.parametrize("p, error", [(1.0, "ZeroDivisionError"), (float("nan"), "ValueError")])
def test_budget_gate_fails_closed_to_escalate(p, error):
    verdict = ex04.AutonomyBudget(p, 0.05).check()
    assert (verdict.status, verdict.error_type) == ("escalate", error)


def test_runs_are_deterministic():
    assert ex04.run_gate().rows[-1].row_hash == ex04.run_gate().rows[-1].row_hash
    a, b = ex04.simulate_years(P, T, RHO, n=1_000), ex04.simulate_years(P, T, RHO, n=1_000)
    assert all(np.array_equal(a[k], b[k]) for k in a)
