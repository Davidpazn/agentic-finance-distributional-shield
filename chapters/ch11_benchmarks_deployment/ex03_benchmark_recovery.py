"""Chapter 11, Verification Protocol: Algorithm (Benchmark Recovery Verification).

Runs the algorithm on Regime 1 for five candidate agents and the Phase 1
convergence check on an illustrative checkpoint log. Notice the printed ratio:
per-episode shortfall is <= 0 in about half the episodes, so the mean of ratios has
no stable value (it changes sign across seeds), while the corrected c_bar, on a
positive mean-variance cost, barely moves.
Run: python -m chapters.ch11_benchmarks_deployment.ex03_benchmark_recovery
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from .execution_env import (KAPPA, LAMBDA, N_INTERVALS, REGIME_1, S0, X0, ACPolicy, Belief, Episodes,
                            ExecutionPolicy, IdentityFilter, TiltedACPolicy, simulate)

M_EPISODES, N_EVAL, IS_TOLERANCE_BPS = 1_000, 10_000, 0.5
EPS_CONV_PHASE_1, EPS_CONV_DIAGNOSTICS, N_CONSECUTIVE = 1e-3, 0.01, 5

# Illustrative, not from the text: the algorithm's tolerance and a checkpoint log of residual amplitudes.
EPSILON = 0.01
CHECKPOINT_AMPLITUDES = (0.10, 0.05, 0.02, 0.008, 0.005, 0.005, 0.005, 0.005, 0.005)
SEED, SPREAD_SEEDS = 11, tuple(range(1, 17))


@dataclass(frozen=True)
class ResidualPolicy:
    """AC times (1 + amplitude cos(pi k / N)): an agent that has nearly, but not exactly, converged."""

    amplitude: float

    def propose(self, k: int, q: np.ndarray, belief: Belief) -> np.ndarray:
        """Smooth multiplicative residual on the AC trade."""
        return ACPolicy().propose(k, q, belief) * (1 + self.amplitude * math.cos(math.pi * k / N_INTERVALS))


CANDIDATES: dict[str, ExecutionPolicy] = {
    "stand-in agent": TiltedACPolicy(),
    "residual 0.5%": ResidualPolicy(0.005),
    "residual 3%": ResidualPolicy(0.03),
    "risk-neutral reward (TWAP)": ACPolicy(kappa=0.0),
    "over-urgent (4 kappa)": ACPolicy(kappa=4 * KAPPA),
}


class RecoveryReport(BaseModel):
    """One run of Benchmark Recovery Verification."""

    model_config = {"extra": "forbid"}

    candidate: str
    d_bar: float
    c_bar: float
    c_bar_as_printed: float
    rel_l2: float
    delta_mean_is_bps: float
    verdict: Literal["PASS", "FAIL"]
    reason: str


def episode_costs(ep: Episodes) -> tuple[np.ndarray, np.ndarray]:
    """Per-episode J: shortfall in dollars (as printed) and mean-variance cost impact + lambda (price-risk P&L)^2."""
    shortfall = ep.is_bps * X0 * S0 / 1e4
    impact = np.sum(REGIME_1.eta * ep.v**2 / ep.volume, axis=1)
    return shortfall, impact + LAMBDA * (shortfall - impact) ** 2


def classical_actions(ep: Episodes) -> np.ndarray:
    """pi_classical(s_t) evaluated on the candidate's own states s_t."""
    prior = IdentityFilter().prior(ep.q.shape[0])
    return np.stack([ACPolicy().propose(k, ep.q[:, k], prior) for k in range(N_INTERVALS)], axis=1)


def verify_recovery(name: str, ep: Episodes, ep_cl: Episodes, epsilon: float = EPSILON,
                    m: int = M_EPISODES) -> RecoveryReport:
    """d_bar and c_bar on the first m episodes, mean-IS gap on all; any error or non-finite value fails closed."""
    nan = float("nan")
    try:
        twap = X0 / N_INTERVALS  # actions in TWAP units make d_bar dimensionless, like c_bar
        d_bar = float(np.mean(np.abs(ep.v[:m] - classical_actions(ep)[:m]) / twap))
        (j_is, j_mv), (j_is_cl, j_mv_cl) = episode_costs(ep), episode_costs(ep_cl)
        if not np.all(np.isfinite(j_mv_cl[:m]) & (j_mv_cl[:m] > 0)):
            raise ValueError("classical cost is non-finite or non-positive")
        c_bar = float(np.mean(j_mv[:m] / j_mv_cl[:m]))
        c_printed = float(np.mean(j_is[:m] / j_is_cl[:m]))
        rel_l2 = float(np.mean(np.linalg.norm(ep.v - ep_cl.v, axis=1) / np.linalg.norm(ep_cl.v, axis=1)))
        delta_is = abs(float(ep.is_bps.mean() - ep_cl.is_bps.mean()))
        if not all(math.isfinite(x) for x in (d_bar, c_bar, rel_l2, delta_is)):
            raise ValueError("a recovery statistic is non-finite")
    except Exception as err:
        return RecoveryReport(candidate=name, d_bar=nan, c_bar=nan, c_bar_as_printed=nan, rel_l2=nan,
                              delta_mean_is_bps=nan, verdict="FAIL",
                              reason=f"failed closed on {type(err).__name__}: {err}")
    breaches = [f"d_bar {d_bar:.4f} > {epsilon}"] if d_bar > epsilon else []
    breaches += [f"c_bar {c_bar:.4f} > {1 + epsilon}"] if c_bar > 1 + epsilon else []
    return RecoveryReport(candidate=name, d_bar=d_bar, c_bar=c_bar, c_bar_as_printed=c_printed, rel_l2=rel_l2,
                          delta_mean_is_bps=delta_is, verdict="FAIL" if breaches else "PASS",
                          reason="; ".join(breaches) or "recovers the classical benchmark")


def phase1_converged(rel_errors: list[float], eps_conv: float, n_consecutive: int = N_CONSECUTIVE) -> bool:
    """Phase 1: the last n_consecutive checkpoints all have ||v - v_AC|| / ||v_AC|| < eps_conv."""
    tail = rel_errors[-n_consecutive:]
    return len(tail) == n_consecutive and all(e < eps_conv for e in tail)


def recovery_table(n_eval: int = N_EVAL, seed: int = SEED) -> tuple[pd.DataFrame, float]:
    """Reports for every candidate, and the share of classical episodes whose shortfall is <= 0."""
    ep_cl = simulate(ACPolicy(), REGIME_1, n_eval, seed)
    reports = [verify_recovery(name, simulate(policy, REGIME_1, n_eval, seed), ep_cl)
               for name, policy in CANDIDATES.items()]
    share_nonpositive = float(np.mean(episode_costs(ep_cl)[0][:M_EPISODES] <= 0))
    return pd.DataFrame([r.model_dump() for r in reports]), share_nonpositive


def seed_spread(seeds: tuple[int, ...] = SPREAD_SEEDS, n_eval: int = M_EPISODES) -> pd.DataFrame:
    """Per candidate across seeds: range of c_bar, range of the printed ratio, and how often the latter is below 1."""
    runs = [recovery_table(n_eval, seed) for seed in seeds]
    stack = pd.concat([table.set_index("candidate") for table, _ in runs], keys=seeds)
    by = stack.groupby(level="candidate", sort=False)
    return pd.DataFrame({"c_bar_min": by["c_bar"].min(), "c_bar_max": by["c_bar"].max(),
                         "printed_min": by["c_bar_as_printed"].min(), "printed_max": by["c_bar_as_printed"].max(),
                         "printed_below_1": by["c_bar_as_printed"].apply(lambda x: float((x < 1).mean())),
                         "shortfall_nonpositive": float(np.mean([share for _, share in runs]))})


def checkpoint_errors(seed: int = SEED) -> list[float]:
    """Relative L2 error to AC for each checkpoint of the illustrative log."""
    ep_cl = simulate(ACPolicy(), REGIME_1, 1, seed)
    return [float(np.linalg.norm(simulate(ResidualPolicy(a), REGIME_1, 1, seed).v - ep_cl.v)
                  / np.linalg.norm(ep_cl.v)) for a in CHECKPOINT_AMPLITUDES]


def main() -> None:
    """Print the recovery table and the Phase 1 tolerance comparison."""
    table, share = recovery_table()
    print(f"Benchmark recovery in Regime 1: M = {M_EPISODES:,} episodes, epsilon = {EPSILON}, "
          f"mean-IS gap on {N_EVAL:,} (tolerance {IS_TOLERANCE_BPS} bps)")
    print(table.drop(columns="reason").to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"classical episodes with shortfall <= 0: {share:.1%}")
    print(f"across {len(SPREAD_SEEDS)} seeds (M = {M_EPISODES:,} each): the printed ratio has no stable value")
    print(seed_spread().drop(columns="shortfall_nonpositive").to_string(float_format=lambda x: f"{x:.3f}"))
    errors = checkpoint_errors()
    print("Phase 1 checkpoints (illustrative log), relative L2:", " ".join(f"{e:.4f}" for e in errors))
    for label, eps in (("Phase 1", EPS_CONV_PHASE_1), ("Training Diagnostics", EPS_CONV_DIAGNOSTICS)):
        print(f"  converged at {label} tolerance {eps:g}: {phase1_converged(errors, eps)}")


if __name__ == "__main__":
    main()
