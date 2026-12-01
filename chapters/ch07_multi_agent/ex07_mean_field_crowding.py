"""Chapter 7, Mean-Field Game Formulation for Market Agents: Proposition (Crowding externality).

A linear-quadratic instance (beta = 1) of the financial mean-field game, solved by iterating best
response and consistency to a fixed point: as the share psi of agents liquidating with the same
strategy rises, aggregate impact Lambda*u_bar grows and equilibrium profit per agent falls.
Convention (the Definition states none): u is a selling rate, dq = -u dt, so selling lowers the
drift mu - Lambda u_bar; V is the maximised value. Then the first-order condition of
max_u [-eta|u|^(1+beta) - u dV/dq] is u* = -sign(dV/dq) (|dV/dq| / ((1+beta) eta))^(1/beta): the
printed sign holds, the exponent 1/beta is missing. Extension: the adoption share psi.
Run: python -m chapters.ch07_multi_agent.ex07_mean_field_crowding
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar

# Illustrative, not from the text: horizon, grid, initial inventory, drift mu, volatility sigma,
# inventory risk aversion gamma, temporary impact eta, aggregate impact Lambda, fixed-point controls.
T, N_STEPS, Q0 = 1.0, 250, 1.0
MU, SIGMA, GAMMA, ETA, LAMBDA = 0.02, 0.20, 1.0, 0.05, 0.10
DAMPING, TOL, MAX_ITER = 0.5, 1e-10, 2_000
ADOPTION = (0.0, 0.25, 0.5, 0.75, 1.0)


def hjb_coefficients(mu_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Optimality on the grid: V_t(q) = a_t q^2 + b_t q + c_t, backward from V_T = 0 (no terminal term in J)."""
    dt = T / N_STEPS
    a, b = np.zeros(N_STEPS + 1), np.zeros(N_STEPS + 1)
    for t in range(N_STEPS - 1, -1, -1):
        d = ETA - a[t + 1] * dt
        a[t] = a[t + 1] + a[t + 1] ** 2 * dt / d - GAMMA * SIGMA**2 * dt
        b[t] = b[t + 1] + a[t + 1] * b[t + 1] * dt / d + mu_t[t] * dt
    return a, b


def riccati_a(t: float) -> float:
    """Closed form of a(t) in continuous time, a' = gamma sigma^2 - a^2 / eta with a(T) = 0."""
    k = np.sqrt(GAMMA * SIGMA**2 / ETA)
    return float(-ETA * k * np.tanh(k * (T - t)))


def best_response(mu_t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Selling rates and inventory: u* = -dV_{t+1}/dq / (2 (eta - a dt)), the beta = 1 condition on the grid."""
    a, b = hjb_coefficients(mu_t)
    dt = T / N_STEPS
    q, u = np.full(N_STEPS + 1, Q0), np.zeros(N_STEPS)
    for t in range(N_STEPS):
        u[t] = -(2 * a[t + 1] * q[t] + b[t + 1]) / (2 * (ETA - a[t + 1] * dt))
        q[t + 1] = q[t] - u[t] * dt
    return u, q


def expected_reward(u: np.ndarray, q: np.ndarray, mu_t: np.ndarray) -> float:
    """J^i = E int (-eta u^2 - gamma q^2 sigma^2 + mu_t q) dt, reading mu_t as mu - Lambda u_bar_t."""
    dt = T / N_STEPS
    return float(np.sum((-ETA * u**2 - GAMMA * q[:-1] ** 2 * SIGMA**2 + mu_t * q[:-1]) * dt))


def equilibrium(psi: float, max_iter: int = MAX_ITER) -> dict[str, Any]:
    """Consistency: iterate u_bar = psi * u*(mu - Lambda u_bar) until it reproduces itself."""
    u_bar = np.zeros(N_STEPS)
    for iteration in range(1, max_iter + 1):
        mu_t = MU - LAMBDA * u_bar
        u, q = best_response(mu_t)
        residual = float(np.max(np.abs(psi * u - u_bar)))
        if residual < TOL:
            return {"psi": psi, "profit": expected_reward(u, q, mu_t), "impact": float(np.max(LAMBDA * u_bar)),
                    "final_q": float(q[-1]), "iterations": iteration, "residual": residual}
        u_bar = (1 - DAMPING) * u_bar + DAMPING * psi * u
    raise RuntimeError(f"no mean-field fixed point within {max_iter} iterations (residual {residual:.1e})")


def crowding_table(adoption: tuple[float, ...] = ADOPTION) -> list[dict[str, Any]]:
    """Equilibrium profit per agent and aggregate impact for each adoption share psi."""
    return [equilibrium(psi) for psi in adoption]


def u_star_corrected(dv_dq: float, beta: float, eta: float, direction: float = -1.0) -> float:
    """Maximiser of -eta|u|^(1+beta) + direction * u * dV/dq, where dq = direction * u dt."""
    return float(direction * np.sign(dv_dq) * (abs(dv_dq) / ((1 + beta) * eta)) ** (1 / beta))


def u_star_as_printed(dv_dq: float, beta: float, eta: float) -> float:
    """The Proposition's formula, u* = -dV/dq / ((1+beta) eta)."""
    return -dv_dq / ((1 + beta) * eta)


def u_star_numerical(dv_dq: float, beta: float, eta: float, direction: float = -1.0) -> float:
    """Brute-force maximiser of the Hamiltonian term, the reference for both formulas."""
    result = minimize_scalar(lambda u: eta * abs(u) ** (1 + beta) - direction * u * dv_dq, bounds=(-50.0, 50.0),
                             method="bounded", options={"xatol": 1e-12})
    return float(result.x)


def first_order_check(dv_dq: float = 0.3, eta: float = 0.5, betas: tuple[float, ...] = (0.5, 1.0, 2.0)) -> list[dict]:
    """The printed formula against the numerical optimum and the corrected one, selling-rate convention."""
    return [{"beta": beta, "numerical": u_star_numerical(dv_dq, beta, eta),
             "corrected": u_star_corrected(dv_dq, beta, eta), "printed": u_star_as_printed(dv_dq, beta, eta)}
            for beta in betas]


def main() -> None:
    print(f"{'adoption psi':>12}{'max Lambda u_bar':>18}{'J per agent':>13}{'q_T':>8}{'iters':>7}")
    for row in crowding_table():
        print(f"{row['psi']:>12.2f}{row['impact']:>18.5f}{row['profit']:>13.6f}"
              f"{row['final_q']:>8.3f}{row['iterations']:>7}")
    a0 = hjb_coefficients(np.full(N_STEPS, MU))[0][0]
    print(f"\nRiccati a(0): grid {a0:.5f}, closed form {riccati_a(0.0):.5f}")
    print("\nu* for dV/dq = 0.3, eta = 0.5 (u a selling rate, V the maximised value)")
    print(f"{'beta':>6}{'numerical':>11}{'corrected':>11}{'printed':>10}")
    for row in first_order_check():
        print(f"{row['beta']:>6.1f}{row['numerical']:>11.4f}{row['corrected']:>11.4f}{row['printed']:>10.4f}")


if __name__ == "__main__":
    main()
