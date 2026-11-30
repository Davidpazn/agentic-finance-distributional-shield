"""Tests for ex11: sample size, Welch's test, the promotion gate, multiple testing and the block bootstrap."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from chapters.ch11_benchmarks_deployment import ex11_promotion_statistics as ex


def test_sample_size_rounds_up_from_the_formula():
    two, one = ex.required_n(), ex.required_n(two_sided=False)
    assert two == pytest.approx(392.44, abs=0.01) and math.ceil(two) == 393
    assert one == pytest.approx(309.13, abs=0.01) and math.ceil(one) == 310
    assert ex.required_n(rounded_z=True) == pytest.approx(ex.TEXT_N_TWO_SIDED), "the text used z = 1.96 and 0.84"
    assert round(ex.required_n(two_sided=False, rounded_z=True)) == ex.TEXT_N_ONE_SIDED


def test_powered_comparison_takes_far_longer_than_two_months_at_one_trajectory_a_day():
    n = math.ceil(ex.required_n())
    assert n / ex.TRADING_DAYS_PER_YEAR > 1.5
    assert n / ex.TWO_MONTHS_DAYS > 9


def test_bonferroni_threshold_matches_the_text():
    assert ex.ALPHA / ex.K_CANDIDATES == pytest.approx(ex.TEXT_BONFERRONI)


def test_welch_statistic_matches_scipy_and_degrees_of_freedom_bracket_n_minus_one():
    rng = np.random.default_rng(0)
    j1, j2 = rng.normal(0, 10, 200), rng.normal(2, 14, 200)
    test = ex.welch_test(j1, j2)
    reference = stats.ttest_ind(j2, j1, equal_var=False)
    assert test["t"] == pytest.approx(reference.statistic) and test["p_welch"] == pytest.approx(reference.pvalue)
    assert test["nu_text"] == 199 <= test["nu_welch"] <= 2 * 199


def test_gate_keeps_short_shadow_runs_in_shadow_and_never_promotes_an_unfavorable_candidate():
    rng = np.random.default_rng(1)
    n = math.ceil(ex.required_n())
    assert ex.promotion_gate(rng.normal(0, 10, 42), rng.normal(5, 10, 42))[0] == "escalate"
    assert ex.promotion_gate(rng.normal(0, 10, n), rng.normal(5, 10, n + 1))[0] == "escalate"
    status, reason = ex.promotion_gate(rng.normal(0, 10, n), rng.normal(-5, 10, n))
    assert status == "reject" and "diff -" in reason


def test_gate_fails_closed_on_non_finite_or_malformed_data():
    n = math.ceil(ex.required_n())
    j = np.zeros(n)
    j[3] = np.nan
    assert ex.promotion_gate(np.zeros(n), j)[0] == "reject"
    status, reason = ex.promotion_gate([object()] * n, [object()] * n)
    assert status == "reject" and reason.startswith("failed closed on")


def _exact(n: int, mean: float, sd: float, seed: int) -> np.ndarray:
    z = np.random.default_rng(seed).standard_normal(n)
    return mean + sd * (z - z.mean()) / z.std(ddof=1)


@pytest.mark.parametrize("shift,k,expected", [
    (3.0, 1, "allow"), (3.0, ex.K_CANDIDATES, "allow"), (1.6, 1, "allow"), (1.6, ex.K_CANDIDATES, "reject"),
    (-3.0, 1, "reject")])
def test_gate_rule_on_constructed_data(shift, k, expected):
    n = math.ceil(ex.required_n())
    assert ex.promotion_gate(_exact(n, 0.0, 10.0, 1), _exact(n, shift, 10.0, 2), k)[0] == expected


def test_powered_case_promotes_a_single_candidate_and_bonferroni_blocks_the_same_evidence():
    cases = ex.promotion_cases().set_index("case")
    assert cases.iloc[0]["status"] == "escalate"
    alone, crowded = cases.iloc[1], cases.iloc[2]
    assert alone["p_welch"] == crowded["p_welch"]
    assert (alone["status"] == "allow") == (alone["p_welch"] < ex.ALPHA)
    assert (crowded["status"] == "allow") == (crowded["p_welch"] < ex.ALPHA / ex.K_CANDIDATES)


@pytest.mark.parametrize("p,expected", [
    ([0.001, 0.004, 0.006, 0.012, 0.03, 0.2, 0.4, 0.5, 0.7, 0.9], 4), ([0.2, 0.5, 0.9], 0), ([0.01, 0.02], 2)])
def test_benjamini_hochberg_step_up(p, expected):
    rejected = ex.benjamini_hochberg(np.array(p))
    assert rejected.sum() == expected
    assert rejected.sum() >= np.sum(np.array(p) < ex.ALPHA / len(p)), "BH is never stricter than Bonferroni"


def test_block_bootstrap_covers_where_the_iid_bootstrap_does_not():
    coverage = ex.bootstrap_coverage(n_datasets=80).set_index("method")["coverage"]
    iid, block = coverage.iloc[0], coverage.iloc[1]
    assert block > iid + 0.08 and block > 0.85


def test_block_bootstrap_handles_a_partial_last_block_and_fails_closed_on_tiny_b():
    rng = np.random.default_rng(2)
    j = ex.ar1_shortfall(103, rng)
    lo, hi = ex.block_bootstrap_ci(j, 10, 200, 0.05, rng)
    assert lo < j.mean() < hi
    with pytest.raises(ValueError):
        ex.block_bootstrap_ci(j, 10, 30, 0.05, rng)


def test_outputs_are_deterministic():
    pd.testing.assert_frame_equal(ex.promotion_cases(), ex.promotion_cases())
    pd.testing.assert_frame_equal(ex.bootstrap_coverage(n_datasets=20), ex.bootstrap_coverage(n_datasets=20))
