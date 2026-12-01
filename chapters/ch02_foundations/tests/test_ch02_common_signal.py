"""Tests for ex05: Proposition (Common signal as a correlating device)."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy import integrate, stats

from chapters.ch02_foundations import ex05_common_signal as ex05


def _exact_covariances(coin_corr: float) -> tuple[float, float]:
    """Z = +-1; given Z, A_k = m_k(Z) + d_k * C_k with fair +-1 coins of correlation coin_corr."""
    m_i, m_j, d_i, d_j = {-1: -2.0, 1: 3.0}, {-1: 1.0, 1: 4.0}, 1.5, 0.5
    outcomes = []
    for z, c_i, c_j in itertools.product((-1, 1), repeat=3):
        p = 0.5 * 0.25 * (1.0 + coin_corr * c_i * c_j)
        outcomes.append((p, m_i[z] + d_i * c_i, m_j[z] + d_j * c_j, m_i[z], m_j[z]))
    p, a_i, a_j, e_i, e_j = map(np.array, zip(*outcomes))

    def cov(x: np.ndarray, y: np.ndarray) -> float:
        return float(p @ (x * y) - (p @ x) * (p @ y))

    return cov(a_i, a_j), cov(e_i, e_j)


def test_identity_holds_exactly_under_conditional_independence():
    cov_a, cov_means = _exact_covariances(coin_corr=0.0)
    assert cov_a == pytest.approx(cov_means, abs=1e-12)
    cov_a, cov_means = _exact_covariances(coin_corr=0.5)  # chat: residuals dependent given Z
    assert cov_a - cov_means == pytest.approx(0.5 * 1.5 * 0.5)  # E[Cov(A_i, A_j | Z)]


def test_var_m_quadrature_matches_adaptive_integration():
    second_moment, _ = integrate.quad(lambda z: np.tanh(z) ** 2 * stats.norm.pdf(z), -np.inf, np.inf)
    assert ex05.var_under_normal(ex05.m) == pytest.approx(ex05.SCALE ** 2 * second_moment, rel=1e-9)
    assert ex05.var_under_normal(lambda z: 3.0 * z) == pytest.approx(9.0, rel=1e-12)


def test_monte_carlo_matches_the_proposition_within_four_standard_errors():
    table = ex05.covariance_table(n=200_000).set_index("scenario")
    for scenario, row in table.iterrows():
        assert abs(row["Cov(A_i,A_j)"] - row["population Cov"]) <= 4.0 * row["s.e."], scenario
    removed, chat = table.loc["same prior, chat removed"], table.loc["same prior, chat on"]
    assert removed["population Cov"] == pytest.approx(ex05.var_under_normal(ex05.m) / ex05.UNIT)
    assert removed["Cov(A_i,A_j)"] > 0.0  # Var(m(Z)) >= 0, and strictly here
    gap = chat["Cov(A_i,A_j)"] - chat["Cov(E[A_i|Z],E[A_j|Z])"]
    assert gap == pytest.approx(ex05.CHAT_WEIGHT * ex05.SIGMA ** 2 / ex05.UNIT, abs=4.0 * chat["s.e."])


def test_population_of_copies_is_floored_by_var_m():
    table = ex05.population_table()
    assert np.allclose(table["Var(mean action)"], table["Var(m(Z)) + sigma^2/N"], rtol=0.05)
    floor = ex05.var_under_normal(ex05.m) / ex05.UNIT
    assert (table["Var(m(Z)) + sigma^2/N"] >= floor).all()
    assert table["Var(m(Z)) + sigma^2/N"].iloc[-1] == pytest.approx(floor, rel=0.01)


def test_untypable_proposals_fail_closed():
    assert ex05.per_proposal_allow_rate(np.array([np.nan, np.inf, 100_000.0, -50_000.0])) == pytest.approx(0.5)
    assert ex05.per_proposal_allow_rate(np.array([2_000_000.0])) == 0.0  # desk notional limit


def test_deterministic():
    assert ex05.covariance_table(n=10_000).equals(ex05.covariance_table(n=10_000))
    first, second = ex05.simulate_pair("same prior, chat on", n=100), ex05.simulate_pair("same prior, chat on", n=100)
    assert all(np.array_equal(first[k], second[k]) for k in first)
