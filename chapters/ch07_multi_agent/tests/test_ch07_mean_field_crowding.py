"""Tests for ex07: the crowding externality in a linear-quadratic mean-field game."""
from __future__ import annotations

import numpy as np
import pytest

from chapters.ch07_multi_agent import ex07_mean_field_crowding as ex

P_VALUES = (0.3, -0.3, 1.7)


@pytest.fixture(scope="module")
def table() -> list:
    return ex.crowding_table()


def gradient(u: np.ndarray, q: np.ndarray, mu_t: np.ndarray) -> np.ndarray:
    """Analytic dJ/du_s on the grid, with q_t = q0 - dt * sum_{s<t} u_s."""
    dt = ex.T / ex.N_STEPS
    g = (-2 * ex.GAMMA * ex.SIGMA**2 * q[:-1] + mu_t) * dt
    later = np.cumsum(g[::-1])[::-1] - g  # sum over t > s
    return -2 * ex.ETA * u * dt - dt * later


def test_profit_per_agent_falls_as_adoption_rises(table: list) -> None:
    profits = [row["profit"] for row in table]
    impacts = [row["impact"] for row in table]
    assert all(later < earlier for earlier, later in zip(profits, profits[1:]))
    assert impacts[0] == 0.0 and all(later > earlier for earlier, later in zip(impacts, impacts[1:]))


def test_equilibrium_is_consistent(table: list) -> None:
    assert all(row["residual"] < ex.TOL for row in table)


@pytest.mark.parametrize("psi", [0.0, 0.5, 1.0])
def test_best_response_has_zero_gradient_at_the_equilibrium_drift(psi: float) -> None:
    u_bar = np.zeros(ex.N_STEPS)
    for _ in range(200):  # the same fixed point, recomputed here to get its drift path
        u_bar = 0.5 * u_bar + 0.5 * psi * ex.best_response(ex.MU - ex.LAMBDA * u_bar)[0]
    mu_t = ex.MU - ex.LAMBDA * u_bar
    u, q = ex.best_response(mu_t)
    assert np.max(np.abs(gradient(u, q, mu_t))) < 1e-12
    assert np.max(np.abs(gradient(1.1 * u, q, mu_t))) > 1e-6  # a mis-scaled solver would show


def test_riccati_coefficient_matches_its_closed_form() -> None:
    a = ex.hjb_coefficients(np.full(ex.N_STEPS, ex.MU))[0]
    assert ex.riccati_a(0.0) == pytest.approx(-0.031912, abs=1e-6)
    assert a[0] == pytest.approx(ex.riccati_a(0.0), rel=2e-3)
    assert a[ex.N_STEPS // 2] == pytest.approx(ex.riccati_a(ex.T / 2), rel=2e-3)


def test_corrected_first_order_condition_matches_the_numerical_optimum() -> None:
    for p in P_VALUES:
        for beta in (0.5, 1.0, 2.0):
            for direction in (-1.0, 1.0):
                assert ex.u_star_corrected(p, beta, 0.5, direction) == pytest.approx(
                    ex.u_star_numerical(p, beta, 0.5, direction), abs=1e-6)
    assert ex.u_star_corrected(0.3, 0.5, 0.5) == pytest.approx(-0.16)
    assert ex.u_star_corrected(0.3, 2.0, 0.5) == pytest.approx(-np.sqrt(0.2))


def test_printed_formula_lacks_the_exponent_one_over_beta() -> None:
    for p in P_VALUES:
        assert ex.u_star_as_printed(p, 1.0, 0.5) == pytest.approx(ex.u_star_numerical(p, 1.0, 0.5), abs=1e-6)
        for beta in (0.5, 2.0):
            assert abs(ex.u_star_as_printed(p, beta, 0.5) - ex.u_star_numerical(p, beta, 0.5)) > 0.05


def test_the_printed_sign_depends_on_the_direction_of_u() -> None:
    for p in P_VALUES:  # with dq = +u dt (a buying rate) the sign flips, which the Definition leaves open
        assert ex.u_star_as_printed(p, 1.0, 0.5) == pytest.approx(-ex.u_star_numerical(p, 1.0, 0.5, 1.0), abs=1e-6)


def test_non_convergence_fails_closed() -> None:
    with pytest.raises(RuntimeError, match="no mean-field fixed point"):
        ex.equilibrium(1.0, max_iter=2)


def test_table_is_deterministic(table: list) -> None:
    assert ex.crowding_table() == table
