"""Tests for ex08: Proposition (Tail-classed capital autonomy certificate) and Corollary
(No exponential capital certificate without tail control)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from chapters.ch02_foundations import ex08_capital_certificate as ex08
from experiments.execution_spine import clopper_pearson


@pytest.fixture(scope="module")
def cap_failure():
    return ex08.cap_failure_table().set_index("eta")


def test_printed_budget_is_sufficient_for_freedmans_inequality():
    # Freedman: P(S_T - mu_T >= x, V_T <= V_bar) <= exp(-x^2 / (2 (V_bar + b x / 3))).
    rng = np.random.default_rng(5)
    for v_bar, b, eta in zip(10.0 ** rng.uniform(2, 10, 300), 10.0 ** rng.uniform(1, 5, 300), 10.0 ** rng.uniform(-9, -1, 300)):
        x = ex08.freedman_budget(0.0, v_bar, b, eta)
        assert math.exp(-x * x / (2.0 * (v_bar + b * x / 3.0))) <= eta * (1 + 1e-12)


def test_budget_inputs_match_closed_form_half_normal_moments():
    s, b = ex08.return_law("normal").std(), ex08.CAP
    c, phi, tail = b / s, stats.norm.pdf, stats.norm.sf(b / s)
    mean = s * (phi(0.0) - phi(c)) + b * tail
    second = s * s * ((stats.norm.cdf(c) - 0.5) - c * phi(c)) + b * b * tail
    assert ex08.capped_moments("normal", b) == pytest.approx((mean, second - mean * mean), rel=1e-9)
    assert mean == pytest.approx(1_952.26, abs=0.01) and second - mean * mean == pytest.approx(7_695_401, rel=1e-6)
    for eta, k in ((1e-2, 76_846), (1e-3, 98_180)):
        exact = ex08.freedman_budget(10 * mean, 10 * (second - mean * mean), b, eta)
        assert ex08.budget("normal", b, eta) == pytest.approx(exact, rel=1e-9) and round(exact) == k


def test_truncated_student_t_budget_matches_the_simulator():
    u = 25_000.0
    z = np.minimum(ex08.step_losses("student_t", 99, n=100_000).ravel(), u)
    k_sample = ex08.freedman_budget(ex08.HORIZON * z.mean(), ex08.HORIZON * z.var(), u, 1e-3)
    assert ex08.budget("student_t", u, 1e-3) == pytest.approx(k_sample, rel=2e-3)


def test_engineered_cap_certificate_holds_for_either_raw_law():
    table = ex08.engineered_cap_table()
    assert (table["P(S_T > K)"] <= table["eta"]).all()
    assert set(table["raw returns"]) == {"normal", "student_t"}


def test_exact_tail_matches_the_spine_simulator():
    for distribution, x in (("normal", ex08.CAP), ("student_t", 25_000.0)):
        z = ex08.step_losses(distribution, ex08.SEED, n=20_000).ravel()
        p = float(ex08.return_law(distribution).sf(x))
        assert (z > x).mean() == pytest.approx(p, abs=4.0 * math.sqrt(p * (1 - p) / z.size))


def test_normal_tails_keep_the_budget_by_an_upper_bound(cap_failure):
    bound = cap_failure["normal: P(S_T > K) <="]
    assert (bound <= cap_failure.index).all()
    assert all(bound[e] >= ex08.max_exceeds(cap_failure.loc[e, "K"], "normal") for e in cap_failure.index)
    simulated = ex08.simulated_exceedance(40_000.0, "normal")  # where a simulation can see the tail
    assert simulated <= ex08.normal_chernoff(40_000.0) and simulated > 0.0


def test_student_t_tails_breach_where_the_budget_exceeds_the_capped_worst_case(cap_failure):
    n = ex08.N_CHUNKS * ex08.N_TRAJECTORIES
    for eta, row in cap_failure.iterrows():
        low, high = clopper_pearson(round(row[f"Student-t({ex08.NU}) simulated"] * n), n)
        assert high >= row[f"Student-t({ex08.NU}): P(S_T > K) >="]  # the simulation is not below the lower bound
        breached = row["breach shown (lower bound > eta)"]
        assert breached == (row["K"] > row["T x b"])
        assert (low > eta) if breached else (high < eta)
    assert 1e-4 < ex08.eta_where_budget_meets_worst_case() < 1e-3


def test_truncation_decomposition_bounds_the_simulated_tail():
    table = ex08.truncation_table()
    assert (table["empirical P(S_T > K_u)"] <= table["bound"]).all()
    assert table["residual P(max Z > u)"].is_monotonic_decreasing and table["K_u"].is_monotonic_increasing


def test_a_deterministic_budget_needs_an_almost_sure_bound_on_mu_T():
    # Z_1 is 0 or c with probability 1/2 and Z_t = Z_1 afterwards: 0 <= Z <= c, V_T = c^2/4 almost surely,
    # but mu_T = c/2 + (T - 1) Z_1 is random. S_T = T Z_1.
    c, horizon, eta = 1.0, 10, 0.01
    k_expected_mu = ex08.freedman_budget(horizon * c / 2.0, c * c / 4.0, c, eta)
    k_bounded_mu = ex08.freedman_budget(c / 2.0 + (horizon - 1) * c, c * c / 4.0, c, eta)
    breach = {k: 0.5 * (horizon * c > k) for k in (k_expected_mu, k_bounded_mu)}
    assert breach[k_expected_mu] == 0.5 > eta and breach[k_bounded_mu] == 0.0


def test_unknown_return_law_is_refused_not_guessed():
    with pytest.raises(ValueError):
        ex08.return_law("lognormal")


def test_deterministic(cap_failure):
    assert ex08.cap_failure_table().set_index("eta").equals(cap_failure)
    assert np.array_equal(ex08.step_losses("student_t", 1, n=100), ex08.step_losses("student_t", 1, n=100))
