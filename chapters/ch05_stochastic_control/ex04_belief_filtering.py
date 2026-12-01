"""Chapter 5, Belief State and Filtering: Proposition (Belief-state Markov property), Kalman and particle filters.

The book's Kalman equations and a bootstrap particle filter track a latent fair-value gap that the
agent's own trades move. Notice that the recursive belief equals the batch posterior on the whole
history, that the particle filter wins once prints are heavy-tailed, and that an innovation test
turns an unreliable belief into an escalation instead of a trade (the NIS gate is an extension).
Run: python -m chapters.ch05_stochastic_control.ex04_belief_filtering
"""
from __future__ import annotations

from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel
from scipy.stats import chi2

SEED = 20260131

# State x = (fair-value gap p, drift m); our trades u move p through G. Heavy-tailed prints: with
# probability OUTLIER_PROB the observation noise sd is OUTLIER_SCALE times larger. Illustrative, not from the text.
PHI, G_IMPACT = 0.9, 0.05
F = np.array([[1.0, 1.0], [0.0, PHI]])
G = np.array([G_IMPACT, 0.0])
H = np.array([[1.0, 0.0]])
Q_w = np.diag([0.05**2, 0.02**2])  # Q in the book's Kalman equations (process noise)
R_v = np.array([[0.20**2]])  # R in the book's Kalman equations (observation noise)
P0 = np.diag([0.5**2, 0.1**2])
OUTLIER_PROB, OUTLIER_SCALE = 0.05, 10.0
STEPS, N_PARTICLES, BREAK_AT, BREAK_SCALE = 300, 2_000, 150, 25.0
NIS_WINDOW, NIS_ALPHA = 20, 0.01
CONTROLS = np.where((np.arange(STEPS) >= 50) & (np.arange(STEPS) < 80), -1.0, 0.0)  # a sell program


def simulate(heavy_tails: bool = False, break_at: Optional[int] = None, seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """True states x_0..x_T and observations o_1..o_T (o_0 is NaN); optional unannounced noise break."""
    rng = np.random.default_rng(seed)
    x, o = np.zeros((STEPS + 1, 2)), np.full(STEPS + 1, np.nan)
    x[0] = rng.multivariate_normal(np.zeros(2), P0, method="cholesky")
    for t in range(1, STEPS + 1):
        scale = BREAK_SCALE if break_at is not None and t >= break_at else 1.0
        x[t] = F @ x[t - 1] + G * CONTROLS[t - 1] + rng.multivariate_normal(np.zeros(2), scale * Q_w, method="cholesky")
        sd = np.sqrt(R_v[0, 0]) * (OUTLIER_SCALE if heavy_tails and rng.random() < OUTLIER_PROB else 1.0)
        o[t] = (H @ x[t])[0] + sd * rng.standard_normal()
    return x, o


def kalman_filter(o: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The book's five Kalman equations; returns filtered means, covariances and NIS per step."""
    means, covs, nis = np.zeros((STEPS + 1, 2)), np.zeros((STEPS + 1, 2, 2)), np.full(STEPS + 1, np.nan)
    x_filt, P_filt = np.zeros(2), P0.copy()
    covs[0] = P0
    for t in range(1, STEPS + 1):
        x_pred = F @ x_filt + G * CONTROLS[t - 1]
        P_pred = F @ P_filt @ F.T + Q_w
        S = H @ P_pred @ H.T + R_v
        K_kalman = P_pred @ H.T @ np.linalg.inv(S)
        innovation = np.array([o[t]]) - H @ x_pred
        x_filt = x_pred + K_kalman @ innovation
        P_filt = (np.eye(2) - K_kalman @ H) @ P_pred
        means[t], covs[t], nis[t] = x_filt, P_filt, float(innovation @ np.linalg.solve(S, innovation))
    return means, covs, nis


def particle_filter(o: np.ndarray, heavy_tails: bool, seed: int = SEED) -> np.ndarray:
    """Bootstrap filter: b_{t+1}(x') proportional to Psi(o'|x',a) * integral P(x'|x,a) b_t(x) dx."""
    rng = np.random.default_rng(seed + 1)
    particles = rng.multivariate_normal(np.zeros(2), P0, N_PARTICLES, method="cholesky")
    weights, means, sd = np.full(N_PARTICLES, 1.0 / N_PARTICLES), np.zeros((STEPS + 1, 2)), np.sqrt(R_v[0, 0])
    for t in range(1, STEPS + 1):
        particles = particles @ F.T + G * CONTROLS[t - 1] + rng.multivariate_normal(np.zeros(2), Q_w, N_PARTICLES, method="cholesky")
        z = (o[t] - particles[:, 0]) / sd
        lik = np.exp(-0.5 * z**2)
        if heavy_tails:  # the particle filter can carry the true mixture likelihood; the Kalman filter cannot
            lik = (1 - OUTLIER_PROB) * lik + OUTLIER_PROB / OUTLIER_SCALE * np.exp(-0.5 * (z / OUTLIER_SCALE) ** 2)
        weights = weights * lik
        weights /= weights.sum()
        means[t] = weights @ particles
        if 1.0 / np.sum(weights**2) < N_PARTICLES / 2:  # systematic resampling when the ESS halves
            positions = (rng.random() + np.arange(N_PARTICLES)) / N_PARTICLES
            particles = particles[np.minimum(np.searchsorted(np.cumsum(weights), positions), N_PARTICLES - 1)]
            weights = np.full(N_PARTICLES, 1.0 / N_PARTICLES)
    return means


def batch_posterior(o: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray]:
    """Law of X_t given the whole history O_1..O_t, by conditioning one joint Gaussian (no recursion)."""
    n = 2 + 3 * t  # zeta = (x_0, w_1..w_t, v_1..v_t)
    cov = np.zeros((n, n))
    cov[:2, :2] = P0
    for k in range(t):
        cov[2 + 2 * k:4 + 2 * k, 2 + 2 * k:4 + 2 * k] = Q_w
        cov[2 + 2 * t + k, 2 + 2 * t + k] = R_v[0, 0]
    A, c = np.zeros((2, n)), np.zeros(2)
    A[:, :2] = np.eye(2)
    M_o, c_o = np.zeros((t, n)), np.zeros(t)
    for k in range(1, t + 1):  # X_k = A_k zeta + c_k and O_k = H X_k + v_k
        A, c = F @ A, F @ c + G * CONTROLS[k - 1]
        A[:, 2 + 2 * (k - 1):2 + 2 * k] += np.eye(2)
        M_o[k - 1], c_o[k - 1] = (H @ A)[0], (H @ c)[0]
        M_o[k - 1, 2 + 2 * t + k - 1] = 1.0
    C_xo, C_oo = A @ cov @ M_o.T, M_o @ cov @ M_o.T
    gain = np.linalg.solve(C_oo, C_xo.T).T
    return c + gain @ (o[1:t + 1] - c_o), A @ cov @ A.T - gain @ C_xo.T


class BeliefHealth(BaseModel):
    """Gate on the belief: usable, unreliable (escalate), or not checkable (reject)."""

    model_config = {"extra": "forbid"}

    status: Literal["allow", "escalate", "reject"]
    reason: str
    nis_mean: Optional[float] = None


def belief_health(nis_window: np.ndarray, alpha: float = NIS_ALPHA) -> BeliefHealth:
    """Window mean of NIS against its chi-square band (1 dof per scalar innovation); fails closed."""
    try:
        w = np.asarray(nis_window, dtype=float)
        if len(w) < NIS_WINDOW or not np.all(np.isfinite(w)):
            raise ValueError(f"need {NIS_WINDOW} finite innovations, got {np.sum(np.isfinite(w))}")
        lo, hi = chi2.ppf(alpha / 2, len(w)) / len(w), chi2.ppf(1 - alpha / 2, len(w)) / len(w)
        mean = float(w.mean())
        if lo <= mean <= hi:
            return BeliefHealth(status="allow", reason="innovations consistent with the model", nis_mean=mean)
        return BeliefHealth(status="escalate", reason=f"mean NIS {mean:.2f} outside [{lo:.2f}, {hi:.2f}]", nis_mean=mean)
    except Exception as err:
        return BeliefHealth(status="reject", reason=f"failed closed on {type(err).__name__}: {err}")


def filter_accuracy() -> list[dict[str, float]]:
    """RMSE of the fair-value gap p for each filter, Gaussian and heavy-tailed prints."""
    rows = []
    for heavy in (False, True):
        x, o = simulate(heavy_tails=heavy)
        kf, pf = kalman_filter(o)[0], particle_filter(o, heavy_tails=heavy)

        def rmse(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.sqrt(np.mean((a[1:, 0] - b[1:, 0]) ** 2)))

        rows.append({"heavy_tails": heavy, "kf_rmse": rmse(kf, x), "pf_rmse": rmse(pf, x), "pf_vs_kf": rmse(pf, kf)})
    return rows


def gate_timeline(heavy_tails: bool = False, break_at: Optional[int] = BREAK_AT) -> list[str]:
    """Gate status at each step t >= 1, from the Kalman filter's last NIS_WINDOW innovations."""
    nis = kalman_filter(simulate(heavy_tails=heavy_tails, break_at=break_at)[1])[2]
    return [belief_health(nis[max(1, t - NIS_WINDOW + 1):t + 1]).status for t in range(1, STEPS + 1)]


def main() -> None:
    """Print filter accuracy, the Markov-property check and the gate summary."""
    print(f"{'prints':12s} {'Kalman RMSE':>12s} {'particle RMSE':>14s} {'rms(PF-KF)':>11s}")
    for r in filter_accuracy():
        print(f"{'heavy-tailed' if r['heavy_tails'] else 'Gaussian':12s} {r['kf_rmse']:12.4f} {r['pf_rmse']:14.4f}"
              f" {r['pf_vs_kf']:11.4f}")
    o, t = simulate()[1], 30
    kf_mean, kf_cov, _ = kalman_filter(o)
    mean, cov = batch_posterior(o, t)
    print(f"Belief-state Markov property at t={t}: |recursive - batch| mean {np.max(np.abs(kf_mean[t] - mean)):.1e},"
          f" covariance {np.max(np.abs(kf_cov[t] - cov)):.1e}")
    status = gate_timeline()
    before, after = status[NIS_WINDOW - 1:BREAK_AT - 1], status[BREAK_AT - 1:]
    first = next(t for t in range(BREAK_AT, STEPS + 1) if status[t - 1] == "escalate")
    print(f"Belief-health gate, state noise x{BREAK_SCALE:.0f} from t={BREAK_AT} (unannounced): escalate"
          f" {before.count('escalate')}/{len(before)} windows before, {after.count('escalate')}/{len(after)} after,"
          f" first at t={first}")
    print(f"  steps 1-{NIS_WINDOW - 1}: {status[0]} (fewer than {NIS_WINDOW} innovations, so the belief cannot be checked)")
    heavy = gate_timeline(heavy_tails=True, break_at=None)[NIS_WINDOW - 1:]
    print(f"Heavy-tailed prints, no break: Kalman belief escalated in {heavy.count('escalate')}/{len(heavy)} windows")


if __name__ == "__main__":
    main()
