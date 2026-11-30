"""Tests for ex05: Proposition (Lipschitz constants in LQG) and the value-loss bounds of Chapter 5."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from chapters.ch05_stochastic_control import ex05_lqg_value_loss as ex

A, B, H, Q, R, G = ex.A_dyn, ex.B_dyn, ex.H_obs, ex.Q_cost, ex.R_cost, ex.GAMMA


@pytest.fixture(scope="module")
def table() -> dict[str, Any]:
    return ex.value_loss_table()


def value_iteration() -> tuple[np.ndarray, np.ndarray]:
    """Discounted LQR by value iteration, written without the DARE solver."""
    P = Q.copy()
    for _ in range(5_000):
        K = G * np.linalg.solve(R + G * B.T @ P @ B, B.T @ P @ A)
        P = Q + K.T @ R @ K + G * (A - B @ K).T @ P @ (A - B @ K)
    return P, K


def cost_matrix(K: np.ndarray) -> np.ndarray:
    """Discounted cost-to-go matrix of the full-state policy u = -K x."""
    P = np.zeros((2, 2))
    for _ in range(5_000):
        P = Q + K.T @ R @ K + G * (A - B @ K).T @ P @ (A - B @ K)
    return P


def steady_filter(signal_sd: float) -> tuple[np.ndarray, np.ndarray]:
    """Steady Kalman gain and posterior covariance by iterating the filter recursion."""
    S_v, P_post = np.diag([ex.Sigma_v[0, 0], signal_sd**2]), np.eye(2)
    for _ in range(2_000):
        P_pred = A @ P_post @ A.T + ex.Sigma_w
        L = P_pred @ H.T @ np.linalg.inv(H @ P_pred @ H.T + S_v)
        P_post = (np.eye(2) - L @ H) @ P_pred
    return L, P_post


def moments(K_c: np.ndarray, L_agent: np.ndarray) -> list[np.ndarray]:
    """Covariance of z = (x, m_hat, m_star) at each step for u = -K_c m_hat (all means are zero)."""
    L_true, P_post = steady_filter(np.sqrt(ex.Sigma_v[1, 1]))
    I, Z, BK = np.eye(2), np.zeros((2, 2)), B @ K_c
    M = np.block([[A, -BK, Z], [L_agent @ H @ A, (I - L_agent @ H) @ A - BK, Z],
                  [L_true @ H @ A, -BK, (I - L_true @ H) @ A]])
    N = np.block([[I, Z], [L_agent @ H, L_agent], [L_true @ H, L_true]])
    noise = N @ np.block([[ex.Sigma_w, Z], [Z, ex.Sigma_v]]) @ N.T
    C = ex.X0_COV - P_post
    S, out = np.block([[ex.X0_COV, C, C], [C, C, C], [C, C, C]]), []
    for _ in range(ex.HORIZON):
        out.append(S)
        S = M @ S @ M.T + noise
    return out


def exact_value(K_c: np.ndarray, L_agent: np.ndarray) -> float:
    """E sum_t gamma^t r_t, propagated exactly through the covariance of z."""
    return sum(G**t * -(np.trace(Q @ S[:2, :2]) + (K_c @ S[2:4, 2:4] @ K_c.T)[0, 0] * R[0, 0])
               for t, S in enumerate(moments(K_c, L_agent)))


def exact_identity(K_c: np.ndarray, L_agent: np.ndarray, K: np.ndarray, P: np.ndarray) -> float:
    """E sum_t gamma^t (R + gamma B'PB)(u_t - kappa*(b*_t))^2 with u_t - kappa*(b*_t) = -K_c m_hat + K m_star."""
    c, v = (R + G * B.T @ P @ B)[0, 0], np.hstack([-K_c, K])
    return sum(G**t * c * (v @ S[2:, 2:] @ v.T)[0, 0] for t, S in enumerate(moments(K_c, L_agent)))


def test_discounted_gain_is_optimal_and_differs_from_the_printed_one() -> None:
    P_vi, K_vi = value_iteration()
    P, K = ex.lqr_gain_discounted()
    np.testing.assert_allclose(K, K_vi, atol=1e-9)
    np.testing.assert_allclose(P, P_vi, atol=1e-9)
    K_printed = ex.lqr_gain_as_printed()[1]
    np.testing.assert_allclose(K_printed, [[0.73205, 0.18636]], atol=5e-6)
    excess = np.linalg.eigvalsh(cost_matrix(K_printed) - cost_matrix(K))
    assert excess.min() > -1e-12 and excess.max() > 1e-4  # the printed gain costs more under gamma < 1
    rng = np.random.default_rng(0)
    for _ in range(20):
        assert np.linalg.eigvalsh(cost_matrix(K + 0.01 * rng.standard_normal((1, 2))) - cost_matrix(K)).min() > -1e-12


def test_lipschitz_constants_and_the_printed_bound(table: dict[str, Any]) -> None:
    X, U = table["X_max"], table["U_max"]
    assert table["L_r"] == pytest.approx(2 * ex.op(Q) * X)
    assert table["L_r_a"] == pytest.approx(2 * ex.op(R) * U)
    assert table["alpha_printed"] == pytest.approx(ex.op(A) + ex.op(B) * ex.op(ex.lqr_gain_as_printed()[1]))
    assert G * table["alpha_printed"] >= 1
    for r in table["rows"]:
        tail = table["L_r_a"] * (r["eps_Pi"] + r["eps_kappa"])
        L_printed = ex.op(ex.lqr_gain_as_printed()[1])
        assert r["exo_bound_as_printed"] == pytest.approx(((table["L_r"] + table["L_r_a"] * L_printed) * r["eps_b"] + tail) / (1 - G))
        assert r["exo_bound"] == pytest.approx(((table["L_r"] + table["L_r_a"] * r["L_kappa"]) * r["eps_b"] + tail) / (1 - G))
        assert r["endo_printed"] == np.inf


def test_endogenous_bound_against_an_independent_formula(table: dict[str, Any]) -> None:
    P_vi, K = value_iteration()
    L_V = 2 * ex.op(P_vi) * table["X_max"]
    expected_g_alpha = {"belief only": 0.760, "controller only": 0.760, "projection only": 0.995, "all three": 0.995}
    for r, d in zip(table["rows"], (0.0, ex.DELTA_GAIN, 0.0, ex.DELTA_GAIN)):
        alpha = max(ex.op(A - B @ K), ex.op(A - (1 + d) * B @ K), ex.op(A) if r["eps_Pi"] > 0 else 0.0)
        assert G * alpha == pytest.approx(expected_g_alpha[r["channel"]], abs=5e-4)
        assert r["alpha_loop"] == pytest.approx(alpha)
        drift = ex.op(B) * (r["eps_Pi"] + r["eps_kappa"] + r["L_kappa"] * r["eps_b"])
        assert r["endo_loop"] == pytest.approx(r["exo_bound"] + G * L_V * drift / ((1 - G) * (1 - G * alpha)))


def test_linear_channel_losses_match_an_exact_covariance_recursion(table: dict[str, Any]) -> None:
    _, K = value_iteration()
    L_true, L_agent = steady_filter(np.sqrt(ex.Sigma_v[1, 1]))[0], steady_filter(ex.AGENT_SIGNAL_SD)[0]
    optimal = exact_value(K, L_true)
    rows = {r["channel"]: r for r in table["rows"]}
    for name, K_c, L in (("belief only", K, L_agent), ("controller only", (1 + ex.DELTA_GAIN) * K, L_true)):
        exact = optimal - exact_value(K_c, L)
        assert rows[name]["loss"] == pytest.approx(exact, abs=4 * rows[name]["loss_se"] + 1e-4)
    assert table["V_star"] == pytest.approx(optimal, rel=0.03)


def test_reference_policy_is_the_discounted_optimum(table: dict[str, Any]) -> None:
    true_gain = ex.steady_kalman_gain(np.sqrt(ex.Sigma_v[1, 1]))
    optimal = ex.rollout(table["K"], true_gain, None)["value"]
    assert table["V_star"] == optimal.mean()
    _, K = value_iteration()
    L_true = steady_filter(np.sqrt(ex.Sigma_v[1, 1]))[0]
    exact_gap = exact_value(K, L_true) - exact_value(table["K_printed"], L_true)
    paired = optimal - ex.rollout(table["K_printed"], true_gain, None)["value"]
    assert exact_gap > 0  # the printed (undiscounted) gain loses value under gamma < 1
    assert paired.mean() == pytest.approx(exact_gap, abs=4 * paired.std(ddof=1) / np.sqrt(ex.N_PATHS) + 1e-6)


def test_loss_equals_the_lq_identity_in_every_channel(table: dict[str, Any]) -> None:
    for r in table["rows"]:
        assert r["identity"] == pytest.approx(r["loss"], abs=4 * r["loss_se"] + 1e-4)


def test_identity_constant_and_exactness_in_the_linear_channels(table: dict[str, Any]) -> None:
    P, K = value_iteration()
    L_true, L_agent = steady_filter(np.sqrt(ex.Sigma_v[1, 1]))[0], steady_filter(ex.AGENT_SIGNAL_SD)[0]
    rows = {r["channel"]: r for r in table["rows"]}
    for name, K_c, L in (("belief only", K, L_agent), ("controller only", (1 + ex.DELTA_GAIN) * K, L_true)):
        loss = exact_value(K, L_true) - exact_value(K_c, L)
        assert exact_identity(K_c, L, K, P) == pytest.approx(loss, rel=1e-3)  # the identity is exact in LQ
    assert exact_identity((1 + ex.DELTA_GAIN) * K, L_true, K, P) == pytest.approx(0.01889, abs=5e-6)
    run = ex.rollout((1 + ex.DELTA_GAIN) * K, ex.steady_kalman_gain(np.sqrt(ex.Sigma_v[1, 1])), None)
    gap = run["u"] + np.einsum("tni,i->tn", run["m_star"], K[0])
    squared = np.mean(np.sum(G ** np.arange(ex.HORIZON)[:, None] * gap**2, axis=0))
    assert rows["controller only"]["identity"] == pytest.approx((R + G * B.T @ P @ B)[0, 0] * squared, rel=1e-9)


def test_vacuity_sentence_follows_the_ratios(table: dict[str, Any]) -> None:
    assert "is vacuous in all four channels" in ex.vacuity_sentence(table)
    small = {"idle_loss": 19.3, "rows": [{"endo_loop": 1.92}] * 4}
    assert "vacuous in 0 of 4 channels" in ex.vacuity_sentence(small)
    mixed = {"idle_loss": 19.3, "rows": [{"endo_loop": 1.92}, {"endo_loop": 30.0}, {"endo_loop": np.inf},
                                         {"endo_loop": 2.0}]}
    assert "vacuous in 2 of 4 channels" in ex.vacuity_sentence(mixed) and "1 infinite" in ex.vacuity_sentence(mixed)


def test_separation_bound_holds_at_every_step_inside_the_ball(table: dict[str, Any]) -> None:
    for r in table["rows"]:
        assert r["separation_violations"] == 0
        assert r["separation_checked"] > 0.99 * ex.N_PATHS * ex.HORIZON


def test_the_licensed_bound_is_vacuous(table: dict[str, Any]) -> None:
    c = ex.coverage(table)
    assert len(c["exo_bound_as_printed_covers"]) == len(c["endo_loop_covers"]) == 4
    assert c["endo_loop_below_idle_loss"] == []
    assert c["endo_printed_covers"] == []  # no certificate with the printed L_Q
    assert all(r["loss"] > 3 * r["loss_se"] for r in table["rows"])
    assert table["idle_loss"] > 10 * abs(table["V_star"])


def test_deterministic(table: dict[str, Any]) -> None:
    again = ex.value_loss_table()
    assert [r["loss"] for r in again["rows"]] == [r["loss"] for r in table["rows"]]
    assert again["X_max"] == table["X_max"]
