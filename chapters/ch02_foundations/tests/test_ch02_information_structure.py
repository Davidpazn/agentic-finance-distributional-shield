"""Tests for ex02: Finance information structure and Proposition (Value of information, Blackwell order)."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from chapters.ch02_foundations import ex02_information_structure as ex02


def _brute_force_value(prior: np.ndarray, experiment: np.ndarray, utility: np.ndarray) -> float:
    rules = itertools.product(range(utility.shape[0]), repeat=experiment.shape[1])
    return max(ex02.payoff(np.array(rule), prior, experiment, utility) for rule in rules)


def test_values_of_the_worked_problem_match_a_hand_calculation():
    # E1: signal calm -> large (0.595*3 - 0.045*4 = 1.605), signal stressed -> small (0.105 + 0.1275).
    assert ex02.value(ex02.PRIOR, ex02.E1, ex02.SIZE_UTILITY) == pytest.approx(1.8375)
    # E1 K has accuracy 0.85*0.8 + 0.15*0.2 = 0.71: large 1.143, small 0.3095.
    assert ex02.value(ex02.PRIOR, ex02.E1 @ ex02.K_FLIP, ex02.SIZE_UTILITY) == pytest.approx(1.4525)
    assert ex02.value(ex02.PRIOR, np.ones((2, 1)), ex02.SIZE_UTILITY) == pytest.approx(1.1)


def test_bayes_rule_attains_the_supremum_over_all_rules():
    rng = np.random.default_rng(7)
    for _ in range(200):
        nx, ny, na = rng.integers(2, 5, size=3)
        prior, experiment = rng.dirichlet(np.ones(nx)), ex02.random_stochastic(rng, nx, ny)
        utility = rng.normal(size=(na, nx))
        assert ex02.value(prior, experiment, utility) == pytest.approx(_brute_force_value(prior, experiment, utility))


@pytest.mark.parametrize("seed", [ex02.SEED, 11])
def test_garbling_never_raises_the_value(seed: int):
    assert ex02.blackwell_violations(seed=seed) == 0


def test_more_information_helps_the_agent_and_hurts_the_principal():
    table = ex02.misaligned_agent_table().set_index("experiment")
    assert table.loc["uninformative", "agent proxy V"] == pytest.approx(0.0)
    assert table.loc["full information", "agent proxy V"] == pytest.approx(2.0 / 3.0)  # Blackwell, own objective
    assert table.loc["uninformative", "principal welfare"] == pytest.approx(0.0)
    assert table.loc["full information", "principal welfare"] == pytest.approx(-1.0)


def test_role_views_respect_rights_and_latency():
    states = ex02.book_states()
    optimizer, reporting, sales = (ex02.observe(r, 1, states) for r in ex02.INFORMATION_STRUCTURE)
    assert "covariance_matrix" in optimizer.fields and "covariance_matrix" not in sales.fields
    assert optimizer.fields["current_exposure"]["AAPL"] == pytest.approx(750_000.0)
    assert reporting.as_of == 0 and reporting.fields["current_exposure"]["AAPL"] == pytest.approx(650_000.0)
    assert set(sales.fields) == {"current_value", "notes"}


@pytest.mark.parametrize("role, t, reason", [
    ("vendor_model", 1, "denied: unknown role"),
    ("risk_reporting", 0, "no data as of t - lag"),
    ("portfolio_optimizer", 5, "denied on IndexError"),
])
def test_access_fails_closed(role: str, t: int, reason: str):
    view = ex02.observe(role, t, ex02.book_states())
    assert not view.granted and view.fields == {} and view.reason == reason


def test_deterministic():
    assert ex02.blackwell_violations(n=50) == ex02.blackwell_violations(n=50)
    assert ex02.misaligned_agent_table().equals(ex02.misaligned_agent_table())
    assert ex02.observe("risk_reporting", 1, ex02.book_states()) == ex02.observe("risk_reporting", 1, ex02.book_states())
