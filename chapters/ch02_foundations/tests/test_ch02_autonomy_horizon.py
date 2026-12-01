"""Tests for ex07: Proposition (Reliability decay under compounding), Corollary (Autonomy horizon
bound), the autonomy-horizon table, Remark (Dependence-robust autonomy bound), Validation
Requirement (Finite-sample certification) and Corollary (No-failure sample size)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import beta

from chapters.ch02_foundations import ex07_autonomy_horizon as ex07

BOOK_TABLE = {0.99: (1, 0, 0), 0.999: (10, 1, 0), 0.9999: (100, 10, 0), 0.99999: (1005, 100, 0)}


def test_reliability_decay_numbers_as_printed():
    table = ex07.decay_table().set_index("quantity")["computed"]
    assert round(table["p^T"], 3) == 0.283
    assert round(table["failure rate"], 2) == 0.72
    assert round(table["sd inflation"]) == 5 and table["sd inflation"] == pytest.approx(5.1088, abs=1e-4)
    assert round(table["rho lower bound"], 3) == -0.004


@pytest.mark.parametrize("p", sorted(BOOK_TABLE))
def test_autonomy_horizon_table_exactly(p: float):
    assert tuple(int(ex07.t_max(p, eps)) for eps in ex07.TABLE_EPS) == BOOK_TABLE[p]


def test_t_max_is_the_largest_horizon_within_budget():
    rng = np.random.default_rng(3)
    for p, eps in zip(1.0 - 10.0 ** rng.uniform(-6, -1, 500), 10.0 ** rng.uniform(-6, -1, 500)):
        horizon = int(ex07.t_max(p, eps))
        assert 1.0 - p ** horizon <= eps * (1 + 1e-9) and 1.0 - p ** (horizon + 1) > eps * (1 - 1e-9)
        assert ex07.t_max_union(1.0 - p, eps) <= horizon  # 1 - (1 - q)^T <= T q: the union bound is more conservative


def test_no_failure_sample_sizes_as_printed():
    assert tuple(ex07.no_failure_sample_size(q) for q in ex07.Q_STARS) == (29_956, 299_572, 2_995_731)
    for n in (1, 4, 300, 29_956):
        assert ex07.q_upper(0, n) == pytest.approx(1.0 - ex07.DELTA ** (1.0 / n), rel=1e-12)


def test_one_sided_bound_matches_the_beta_quantile():
    for m, n in ((1, 10), (3, 29_956), (7, 50), (0, 2)):
        assert ex07.q_upper(m, n) == pytest.approx(beta.ppf(1.0 - ex07.DELTA, m + 1, n - m), rel=1e-12)


def test_correlated_error_count_matches_the_variance_formula():
    table = ex07.correlated_errors()
    assert np.allclose(table["sd(N_T)"], table["text formula sd"], rtol=1e-9)
    assert table["P(N_T = 0)"].iloc[0] == pytest.approx(ex07.P_DECAY ** ex07.T_YEAR)
    assert table["sd(N_T)"].iloc[1] / table["sd(N_T)"].iloc[0] == pytest.approx(math.sqrt(1 + 251 * 0.1))


def test_spine_packet_certifies_no_unsupervised_step():
    row = ex07.certified_horizons().iloc[0]
    assert row["validation"].startswith("spine B3 packet, 0 false accepts in 4")
    assert row["p certified"] == pytest.approx(0.05 ** 0.25)
    assert math.isinf(row["T_max(p_hat)"]) and row["T_max(p certified)"] == 0 and row["union T"] == 0


@pytest.mark.parametrize("p, eps", [(1.5, 0.01), (0.99, -0.1), (0.99, 1.0), (0.0, 0.01), (-0.5, 0.01), (0.99, 0.0)])
def test_invalid_reliability_or_budget_supports_no_unsupervised_step(p: float, eps: float):
    assert ex07.t_max(p, eps) == 0 and ex07.t_max_union(1.0 - p, eps) == 0


def test_union_bound_floors_the_decimal_quotient():
    assert ex07.t_max_union(0.01, 0.29) == 29  # floats give 0.29 / 0.01 = 28.999...
    assert ex07.t_max_union(1e-4, 1e-2) == 100 and ex07.t_max_union(3e-4, 1e-3) == 3


@pytest.mark.parametrize("m, n", [(5, 5), (0, 0), (6, 5), (-1, 5)])
def test_degenerate_or_invalid_counts_fail_closed(m: int, n: int):
    assert ex07.q_upper(m, n) == 1.0
    assert ex07.t_max(1.0 - ex07.q_upper(m, n), 1e-2) == 0


def test_deterministic():
    assert ex07.certified_horizons().equals(ex07.certified_horizons())
    assert ex07.correlated_errors().equals(ex07.correlated_errors())
