"""Chapter 11, State Estimation via Extended Kalman Filter: Algorithm (Extended Kalman Filter for Execution Agent).

An EKF on (alpha, log V), its three diagnostics (innovation whiteness, NEES,
posterior predictive KS), NIS as the live analogue, the F3 health gate, and the
uncertainty-gated fallback to Almgren--Chriss. Notice that each misspecification
is caught by a different diagnostic: posterior-variance drift only by NEES, which
needs the true state, and understated observation noise only by NIS and KS. The live
gate uses NIS (an extension); Ljung--Box and the PIT/KS check could also run live but
are computed here only after the run.
Run: python -m chapters.ch11_benchmarks_deployment.ex06_ekf_health_gate
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .execution_env import (ETA, RHO, SIGMA, SIGMA_ALPHA, V0, VOL_OBS_SIGMA, VOL_PHI, VOL_SIGMA, REGIME_3,
                            ACPolicy, Belief, Episodes, ExecutionPolicy, TiltedACPolicy, simulate)

STATE_DIM = OBS_DIM = 2
LB_LAGS = (1, 5, 10)

# Illustrative, not from the text: autonomy threshold, warm-up before diagnostics count, run size.
U_BAR, WARMUP = 0.9, 10
M_EPISODES, SEED = 2_000, 3
VARIANTS = {
    "correct": {},
    "F3: posterior-variance drift": {"variance_drift": 0.5},
    "R understated x0.2": {"r_scale": 0.2},
    "rho +20% (invalid)": {"rho": 1.2 * RHO},
}


def inv2(a: np.ndarray) -> np.ndarray:
    """Closed-form inverse of a stack of 2 x 2 matrices; a singular one yields non-finite entries, caught downstream."""
    det = a[..., 0, 0] * a[..., 1, 1] - a[..., 0, 1] * a[..., 1, 0]
    adj = np.stack([np.stack([a[..., 1, 1], -a[..., 0, 1]], -1), np.stack([-a[..., 1, 0], a[..., 0, 0]], -1)], -2)
    with np.errstate(divide="ignore", invalid="ignore"):
        return adj / det[..., None, None]


class ExtendedKalmanFilter:
    """Vectorized EKF; the action enters through H(x, v). Fails closed by suspending every episode."""

    def __init__(self, rho: float = RHO, sigma_alpha: float = SIGMA_ALPHA, r_scale: float = 1.0,
                 variance_drift: float = 1.0):
        self.rho, self.sigma_alpha, self.r_scale, self.variance_drift = rho, sigma_alpha, r_scale, variance_drift

    def prior(self, m: int) -> Belief:
        """Reset to b_0 and validate the configuration; an invalid one suspends the controller."""
        self.error, self.n_obs, self.history = "", 0, []
        self.nis_sum, self.suspended = np.zeros(m), np.zeros(m, dtype=bool)
        self.x = np.tile([0.0, math.log(V0)], (m, 1))
        self.P = np.tile(np.diag([self.sigma_alpha**2, VOL_SIGMA**2]), (m, 1, 1))
        q_alpha = self.sigma_alpha**2 * (1 - self.rho**2)  # Var(eps_t) = sigma_alpha^2 (1 - rho^2)
        if not q_alpha > 0:
            self.error = f"ValueError: process variance {q_alpha:.2e} <= 0 at rho = {self.rho:.3f}"
            self.suspended[:] = True
        self.F = np.diag([self.rho, VOL_PHI])
        self.Q = np.diag([q_alpha, VOL_SIGMA**2 * (1 - VOL_PHI**2)])
        self.R = np.diag([self.r_scale * SIGMA**2, VOL_OBS_SIGMA**2])
        return self._belief()

    def _belief(self) -> Belief:
        return Belief(self.x[:, 0].copy(), self.x[:, 1].copy(), np.sqrt(self.P[:, 0, 0]))

    def step(self, belief: Belief, v: np.ndarray, d_price: np.ndarray, log_v_obs: np.ndarray) -> Belief:
        """Update with o_t = (Delta S_t, log V_obs), then predict b_{t+1}; any error suspends and keeps b_t."""
        if self.error:
            return belief
        try:
            impact = ETA * v * np.exp(-self.x[:, 1])
            jac = np.zeros_like(self.P)
            jac[:, 0, 0], jac[:, 0, 1], jac[:, 1, 1] = 1.0, impact, 1.0
            innovation = np.stack([d_price - (self.x[:, 0] - impact), log_v_obs - self.x[:, 1]], axis=1)
            s_cov = jac @ self.P @ jac.transpose(0, 2, 1) + self.R
            s_inv = inv2(s_cov)
            gain = self.P @ jac.transpose(0, 2, 1) @ s_inv
            x_post = self.x + np.einsum("mij,mj->mi", gain, innovation)
            p_post = (np.eye(2) - gain @ jac) @ self.P * self.variance_drift
            nis = np.einsum("mi,mij,mj->m", innovation, s_inv, innovation)
            self.history.append((innovation, s_cov, self.P[:, 0, 0].copy(), x_post, p_post))
            self.x = np.stack([self.rho * x_post[:, 0], math.log(V0) + VOL_PHI * (x_post[:, 1] - math.log(V0))], 1)
            self.P = self.F @ p_post @ self.F.T + self.Q
            self.n_obs += 1
            self.nis_sum += nis
            running = self.nis_sum / self.n_obs
            self.suspended |= ~np.isfinite(running) | ((self.n_obs >= WARMUP) & (running > 2 * OBS_DIM))
        except Exception as err:
            self.error, self.suspended[:] = f"{type(err).__name__}: {err}", True
            return belief
        return self._belief()

    def diagnostics_green(self) -> np.ndarray:
        """Live health per episode: no error, past warm-up, running NIS <= 2 x obs dim (latched once tripped)."""
        return ~self.suspended & (self.n_obs >= WARMUP)


@dataclass
class GatedPolicy:
    """a_t = Pi pi_theta(b_t) if u_t <= u_bar and diagnostics green, else Pi beta(b_t) with beta = AC."""

    agent: ExecutionPolicy
    ekf: ExtendedKalmanFilter
    fallback: ExecutionPolicy = field(default_factory=ACPolicy)
    u_bar: float = U_BAR
    on_agent: list = field(default_factory=list)
    agent_error: str = ""

    def propose(self, k: int, q: np.ndarray, belief: Belief) -> np.ndarray:
        """Route to the agent or the fallback; non-finite u_t, an agent error or a non-finite proposal fall back."""
        u = belief.alpha_sd / self.ekf.sigma_alpha
        use_agent = self.ekf.diagnostics_green() & np.isfinite(u) & (u <= self.u_bar)
        fallback = self.fallback.propose(k, q, belief)
        try:
            proposal = np.asarray(self.agent.propose(k, q, belief), dtype=float)
            if proposal.shape != q.shape:
                raise ValueError(f"agent returned shape {proposal.shape}, expected {q.shape}")
        except Exception as err:
            self.agent_error = f"{type(err).__name__}: {err}"
            proposal = np.full_like(fallback, np.nan)
        use_agent = use_agent & np.isfinite(proposal)
        self.on_agent.append(use_agent)
        return np.where(use_agent, proposal, fallback)


def ljung_box_reject_rate(z: np.ndarray, lags: int, alpha: float = 0.05) -> float:
    """Share of episodes whose standardized innovations fail Ljung--Box at `lags`."""
    x = z - z.mean(axis=1, keepdims=True)
    n = x.shape[1]
    acf = np.stack([(x[:, k:] * x[:, :-k]).sum(1) / (x * x).sum(1) for k in range(1, lags + 1)], axis=1)
    q_stat = n * (n + 2) * np.sum(acf**2 / (n - np.arange(1, lags + 1)), axis=1)
    return float(np.mean(stats.chi2.sf(q_stat, lags) < alpha))


def filter_diagnostics(ekf: ExtendedKalmanFilter, ep: Episodes) -> dict[str, float]:
    """NEES (needs the true state), NIS, whiteness, PIT-KS, and the alpha-innovation variance vs S and vs the text."""
    if not ekf.history:
        return {"NEES": math.nan, "NIS": math.nan, "KS": math.nan, "var/S": math.nan, "var/text": math.nan,
                **{f"LB{h}": math.nan for h in LB_LAGS}}
    nu, s_cov, p_prior_alpha, x_post, p_post = (np.stack(a, axis=1) for a in zip(*ekf.history))
    err = x_post - np.stack([ep.alpha, np.log(ep.volume)], axis=2)
    nees = np.einsum("mki,mkij,mkj->mk", err, inv2(p_post), err)
    nis = np.einsum("mki,mkij,mkj->mk", nu, inv2(s_cov), nu)
    z = nu[:, :, 0] / np.sqrt(s_cov[:, :, 0, 0])
    text_var = ekf.Q[0, 0] + s_cov[:, :, 0, 0] - ekf.R[0, 0]  # sigma_alpha^2 (1 - rho^2) + H P H^T, as printed
    return {"NEES": float(nees.mean()), "NIS": float(nis.mean()),
            **{f"LB{h}": ljung_box_reject_rate(z, h) for h in LB_LAGS},
            "KS": float(stats.kstest(stats.norm.cdf(z).ravel(), "uniform").statistic),
            "var/S": float(np.mean(nu[:, :, 0] ** 2 / s_cov[:, :, 0, 0])),
            "var/text": float(np.mean(nu[:, :, 0] ** 2 / text_var))}


def nees_gate_as_printed(nees_mean: float, dim: int = STATE_DIM) -> bool:
    """F3: suspend when time-average NEES exceeds the state dimension by more than a factor of two."""
    return not nees_mean <= 2 * dim


def run_variants(m: int = M_EPISODES, seed: int = SEED) -> pd.DataFrame:
    """Diagnostics and shortfall for each filter variant, ungated and gated, against AC on the same paths."""
    ac_is = simulate(ACPolicy(), REGIME_3, m, seed).is_bps.mean()
    rows = []
    for name, kwargs in VARIANTS.items():
        ekf = ExtendedKalmanFilter(**kwargs)
        ungated = simulate(TiltedACPolicy(), REGIME_3, m, seed, belief_filter=ekf)
        diag = filter_diagnostics(ekf, ungated)
        gated_ekf = ExtendedKalmanFilter(**kwargs)
        gate = GatedPolicy(TiltedACPolicy(), gated_ekf)
        gated = simulate(gate, REGIME_3, m, seed, belief_filter=gated_ekf)
        rows.append({"variant": name, **diag, "NEES_gate": "suspend" if nees_gate_as_printed(diag["NEES"]) else "pass",
                     "IS_AC": ac_is, "IS_agent": ungated.is_bps.mean(), "IS_gated": gated.is_bps.mean(),
                     "agent_share": float(np.mean(gate.on_agent)), "error": gated_ekf.error})
    return pd.DataFrame(rows)


def main() -> None:
    """Print the diagnostics table and the control table (mean shortfall in bps)."""
    table = run_variants()
    fmt = {"float_format": lambda x: f"{x:.3f}", "index": False}
    print(table[["variant", "NEES", "NIS", "LB1", "LB5", "LB10", "KS", "var/S", "var/text"]].to_string(**fmt))
    print(table[["variant", "NEES_gate", "IS_AC", "IS_agent", "IS_gated", "agent_share"]].to_string(**fmt))
    for row in table[table["error"] != ""].itertuples():
        print(f"{row.variant}: filter failed closed ({row.error}); controller suspended, AC fallback")


if __name__ == "__main__":
    main()
