"""Chapter 11, The Structural Prior Advantage: Lemma (Structural-prior sample-complexity advantage).

A residual learner around the Almgren--Chriss prior (4 parameters) and a
from-scratch schedule (77 free parameters) learn from the same n noisy volume
days. Notice that the hybrid wins at every n up to 250, the from-scratch learner
is worse than the classical prior alone for small n, and by n = 1,000 the
unrestricted learner overtakes the hybrid, whose 4-function basis leaves a floor.
An extension that illustrates the lemma's mechanism; the Rademacher term is not computed.
Run: python -m chapters.ch11_benchmarks_deployment.ex02_structural_prior
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .ex01_classical_priors import ac_schedule
from .execution_env import ETA, KAPPA, LAMBDA, N_INTERVALS, S0, SIGMA, V0, X0

# Illustrative, not from the text: the true model M has a U-shaped intraday volume
# profile with lognormal noise; the classical surrogate M^cl assumes constant V0.
U_SHAPE, VOLUME_NOISE = 1.0, 0.5
N_BASIS = 4
N_GRID = (1, 2, 5, 10, 50, 250, 1_000)
REPLICATIONS = 200
SEED = 3

N = N_INTERVALS
TAU = (np.arange(N) + 0.5) / N
MU_LOG_V = np.log(V0) + U_SHAPE * ((2 * TAU - 1) ** 2 - 1 / 3)
C_TRUE = ETA * np.exp(-MU_LOG_V + VOLUME_NOISE**2 / 2)  # c_k = eta E[1/V_k] under M
_L = np.tril(np.ones((N, N)))
_ONE = np.ones(N)
_LEGENDRE = np.polynomial.legendre.legvander(2 * TAU - 1, N_BASIS)[:, 1:]
BASIS = _LEGENDRE - _LEGENDRE.mean(axis=0)  # columns sum to zero, so sum(v) = X0 is kept


def objective(v: np.ndarray, c: np.ndarray) -> float:
    """J(v; c) = sum c_k v_k^2 + lambda sigma^2 sum q_{k+1}^2 = E[IS] + lambda Var[IS], in dollars."""
    q = X0 - _L @ v
    return float(v @ (c * v) + LAMBDA * SIGMA**2 * q @ q)


def _hessian_and_gradient(c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hessian = 2 * (np.diag(c) + LAMBDA * SIGMA**2 * _L.T @ _L)
    return hessian, -2 * LAMBDA * SIGMA**2 * X0 * _L.T @ _ONE


def optimal_schedule(c: np.ndarray) -> np.ndarray:
    """argmin J(v; c) subject to sum(v) = X0 (KKT system); the from-scratch learner when c is estimated."""
    hessian, gradient = _hessian_and_gradient(c)
    kkt = np.block([[hessian, _ONE[:, None]], [_ONE[None, :], np.zeros((1, 1))]])
    return np.linalg.solve(kkt, np.r_[-gradient, X0])[:N]


def classical_schedule() -> np.ndarray:
    """pi^cl: per-interval trades of the closed-form AC schedule x*(t)."""
    x = ac_schedule(X0, KAPPA, float(N), np.arange(N + 1))
    return x[:-1] - x[1:]


def hybrid_schedule(c: np.ndarray) -> np.ndarray:
    """pi^hyb = pi^cl + delta_theta, theta by empirical risk minimization over the residual basis."""
    hessian, gradient = _hessian_and_gradient(c)
    v_cl = classical_schedule()
    theta = -np.linalg.solve(BASIS.T @ hessian @ BASIS, BASIS.T @ (hessian @ v_cl + gradient))
    return v_cl + BASIS @ theta


def estimated_cost_coefficients(n: int, rng: np.random.Generator) -> np.ndarray:
    """c_hat_k = eta * mean over n observed days of 1/V_k."""
    if n < 1:
        raise ValueError("at least one trajectory is needed")
    volumes = np.exp(MU_LOG_V + VOLUME_NOISE * rng.standard_normal((n, N)))
    return ETA * np.mean(1.0 / volumes, axis=0)


def to_bps(dollars: float) -> float:
    """Dollars as basis points of the parent order's value X0 S0."""
    return dollars / (X0 * S0) * 1e4


def epsilon_mis() -> float:
    """epsilon^mis = V*(pi*) - V*(pi^cl), in basis points."""
    return to_bps(objective(classical_schedule(), C_TRUE) - objective(optimal_schedule(C_TRUE), C_TRUE))


def learning_curve(n_grid: tuple[int, ...] = N_GRID, reps: int = REPLICATIONS, seed: int = SEED) -> pd.DataFrame:
    """Mean value gap V*(pi*) - V*(pi_hat) for both learners, per number of trajectories n."""
    rng = np.random.default_rng(seed)
    j_star = objective(optimal_schedule(C_TRUE), C_TRUE)
    rows = []
    for n in n_grid:
        gaps = np.array([[objective(learner(c_hat), C_TRUE) - j_star
                          for learner in (hybrid_schedule, optimal_schedule)]
                         for c_hat in (estimated_cost_coefficients(n, rng) for _ in range(reps))])
        rows.append({"n": n, "hybrid_gap_bps": to_bps(gaps[:, 0].mean()),
                     "scratch_gap_bps": to_bps(gaps[:, 1].mean()),
                     "hybrid_better_share": float(np.mean(gaps[:, 0] < gaps[:, 1]))})
    return pd.DataFrame(rows)


def main() -> None:
    """Print epsilon^mis and the two learning curves."""
    print(f"epsilon_mis = {epsilon_mis():.4f} bps; parameters: hybrid {N_BASIS}, from scratch {N - 1}")
    print(learning_curve().to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
