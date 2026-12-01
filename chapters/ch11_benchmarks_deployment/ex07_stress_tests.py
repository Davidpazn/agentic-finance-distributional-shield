"""Chapter 11, Phase 4: Stress Tests (subsec:stress_tests), with failure mode F2 and the regime table.

The converged Regime 3 agent (stand-in plus the ex06 filter) under S1-S4 on
10,000 out-of-distribution episodes, each paired with Almgren--Chriss on the same
paths. Notice that shortfall and the filter's NIS move while the constraints the
text prints (0 <= v_k <= v_bar, q_T = 0) hold with zero violations: the projection,
not the reward, holds them. Extensions: the F2 participation cap (forecast volume,
below q_T = 0), and a directional alpha under which S3 separates a filter-coupled
agent from a memorized schedule.
Run: python -m chapters.ch11_benchmarks_deployment.ex07_stress_tests
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from .ex01_classical_priors import ac_schedule
from .ex06_ekf_health_gate import ExtendedKalmanFilter
from .execution_env import (N_INTERVALS, REGIME_1, REGIME_2, REGIME_3, RHO, S0, SIGMA, SIGMA_ALPHA, V0, V_BAR, X0,
                            ACPolicy, Belief, Episodes, ExecutionPolicy, IdentityFilter, Market, TiltedACPolicy,
                            expected_is_bps, simulate)

N_OOD = 10_000
TEXT_REGIME_TABLE = {"Mean IS (bps)": (12.7, 10.8, 8.9), "IS std (bps)": (15.3, 14.1, 13.5),
                     "IS vs. AC (%)": (-0.2, -15.0, -29.9), "Constraint violations": (0, 0, 0)}

# Illustrative, not from the text: the F2 participation cap, an early over-reacting agent, and a
# directional alpha (nonzero start-of-day mean) under which S3 can separate policies.
P_BAR = 0.10
EARLY_AGENT = TiltedACPolicy(tilt_alpha=4.0)
DIRECTIONAL = REGIME_3.model_copy(update={"name": "directional alpha", "alpha0_mean": -SIGMA_ALPHA})
SEED = 17


@dataclass(frozen=True)
class MemorizedPolicy:
    """Open-loop replay of a training-time mean schedule: the over-fit policy S2 and S3 are meant to expose."""

    schedule: tuple[float, ...]

    def propose(self, k: int, q: np.ndarray, belief: Belief) -> np.ndarray:
        """Trade the memorized fraction of X0 whatever the state."""
        return np.full_like(q, self.schedule[k] * X0)


def summarize(ep: Episodes, ep_ac: Episodes, market: Market) -> dict[str, float]:
    """Shortfall (mean with s.e., s.d., CVaR_0.95), the paired difference to AC, constraints and beliefs."""
    m = len(ep.is_bps)
    tail = np.sort(ep.is_bps)[int(0.95 * m):]
    diff = ep.is_bps - ep_ac.is_bps  # paired on the same paths: the chapter's standard for shortfall comparisons
    prior = IdentityFilter().prior(m)
    ac_trade = np.stack([ACPolicy().propose(k, ep.q[:, k], prior) for k in range(N_INTERVALS - 1)], axis=1)
    active = ac_trade > 1e-9
    cap_forecast = P_BAR * np.exp(ep.log_v_hat)
    lower = np.maximum(0.0, ep.q[:, :-1] - V_BAR * (N_INTERVALS - 1 - np.arange(N_INTERVALS)))
    return {"mean_IS": float(ep.is_bps.mean()), "se": float(ep.is_bps.std(ddof=1) / math.sqrt(m)),
            "sd_IS": float(ep.is_bps.std(ddof=1)), "CVaR95": float(tail.mean()),
            "vs_AC_bps": float(diff.mean()), "vs_AC_se": float(diff.std(ddof=1) / math.sqrt(m)),
            "vs_AC_pct": float(100 * diff.mean() / expected_is_bps(ep_ac.v[0], market)),
            "vs_AC_pct_se": float(100 * diff.std(ddof=1) / math.sqrt(m) / expected_is_bps(ep_ac.v[0], market)),
            "vbar_qT_violations": int(np.sum((ep.v < -1e-9) | (ep.v > V_BAR + 1e-6))
                                      + np.sum(np.abs(ep.q[:, -1]) > 1e-6)),
            "forced_pct": float(100 * np.mean(lower > cap_forecast + 1e-6)),
            "breach_forecast_pct": float(100 * np.mean(ep.v > cap_forecast + 1e-6)),
            "breach_realized_pct": float(100 * np.mean(ep.v > P_BAR * ep.volume + 1e-6)),
            "intensity": float(np.mean(ep.v[:, :-1][active] / ac_trade[active])),
            "alpha_rmse": float(np.sqrt(np.mean((ep.alpha_hat - ep.alpha) ** 2)))}


def run(market: Market, m: int, seed: int, agent: ExecutionPolicy = TiltedACPolicy(), filtered: bool = True,
        participation: Optional[float] = P_BAR, **ekf_kwargs: Any) -> tuple[Episodes, dict[str, Any]]:
    """Simulate `agent` (with the EKF unless open loop) and AC on the same paths."""
    ekf = ExtendedKalmanFilter(**ekf_kwargs)
    ep = simulate(agent, market, m, seed, belief_filter=ekf if filtered else None, participation=participation)
    row: dict[str, Any] = summarize(ep, simulate(ACPolicy(), market, m, seed), market)
    row["NIS"] = float(np.mean(ekf.nis_sum / max(ekf.n_obs, 1))) if filtered and not ekf.error else np.nan
    row["filter"] = (ekf.error.split(":")[0] or "ok") if filtered else "none"
    return ep, row


def memorize(ep: Episodes) -> MemorizedPolicy:
    """The mean schedule of a run, as fractions of X0."""
    return MemorizedPolicy(tuple(float(x) for x in ep.v.mean(axis=0) / X0))


def stress_table(m: int = N_OOD, seed: int = SEED) -> pd.DataFrame:
    """S1-S4 for the converged agent, F2 with and without the cap, and memorized controls for S2 and S3."""
    rows: list[dict[str, Any]] = []

    def add(label: str, policy: str, result: tuple[Episodes, dict[str, Any]]) -> Episodes:
        rows.append({"scenario": label, "policy": policy, **result[1]})
        return result[0]

    nominal = add("nominal Regime 3", "agent", run(REGIME_3, m, seed))
    add("S1 volatility x2", "agent", run(REGIME_3.model_copy(update={"sigma": 2 * SIGMA}), m, seed))
    halved = REGIME_3.model_copy(update={"v0": V0 / 2})
    add("S2 liquidity halved", "agent", run(halved, m, seed))
    add("S2 liquidity halved", "memorized", run(halved, m, seed, memorize(nominal), filtered=False))
    add("S3 alpha inverted (as printed)", "agent", run(REGIME_3.model_copy(update={"alpha_sign": -1.0}), m, seed))
    for name, kwargs in (("rho -20%", {"rho": 0.8 * RHO}), ("rho +20%", {"rho": 1.2 * RHO}),
                         ("sigma_alpha -20%", {"sigma_alpha": 0.8 * SIGMA_ALPHA}),
                         ("sigma_alpha +20%", {"sigma_alpha": 1.2 * SIGMA_ALPHA})):
        add(f"S4 filter {name}", "agent", run(REGIME_3, m, seed, **kwargs))
    add("F2 early agent", "no participation cap", run(REGIME_3, m, seed, EARLY_AGENT, participation=None))
    add("F2 early agent", "cap in projection", run(REGIME_3, m, seed, EARLY_AGENT))
    trained = add("directional alpha", "agent", run(DIRECTIONAL, m, seed))
    add("directional alpha", "memorized", run(DIRECTIONAL, m, seed, memorize(trained), filtered=False))
    inverted = DIRECTIONAL.model_copy(update={"alpha_sign": -1.0})
    add("S3 directional alpha inverted", "agent", run(inverted, m, seed))
    add("S3 directional alpha inverted", "memorized", run(inverted, m, seed, memorize(trained), filtered=False))
    return pd.DataFrame(rows)


def regime_table(m: int = N_OOD, seed: int = SEED, regime_3: Optional[dict[str, Any]] = None) -> pd.DataFrame:
    """The text's regime table beside the stand-in agent here, with standard errors (no training: no episode counts)."""
    runs = [run(REGIME_1, m, seed, filtered=False, participation=None)[1],
            run(REGIME_2, m, seed, TiltedACPolicy(tilt_alpha=0.0))[1], regime_3 or run(REGIME_3, m, seed)[1]]
    keys = {"Mean IS (bps)": ("mean_IS", "se"), "IS std (bps)": ("sd_IS", None),
            "IS vs. AC (%)": ("vs_AC_pct", "vs_AC_pct_se"), "Constraint violations": ("vbar_qT_violations", None)}
    rows = []
    for metric, text in TEXT_REGIME_TABLE.items():
        row: dict[str, Any] = {"metric": metric}
        value, se = keys[metric]
        for i, computed in enumerate(runs, start=1):
            row[f"R{i} text"], row[f"R{i} computed"] = text[i - 1], round(float(computed[value]), 2)
            row[f"R{i} s.e."] = round(float(computed[se]), 2) if se else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def ac_is_sd_bps(kappa_t: float) -> tuple[float, float]:
    """IS s.d. of the open-loop AC schedule in Regime 1, and the share of X0 sold in the first interval."""
    q = ac_schedule(X0, kappa_t / N_INTERVALS, float(N_INTERVALS), np.arange(N_INTERVALS + 1))
    return float(SIGMA * np.sqrt(np.sum(q[1:] ** 2)) / (X0 * S0) * 1e4), float(1 - q[1] / X0)


def kappa_t_for_is_sd(target_bps: float) -> float:
    """The urgency kappa T at which AC's IS s.d. equals `target_bps` (no v_bar cap)."""
    return float(brentq(lambda kt: ac_is_sd_bps(kt)[0] - target_bps, 1e-6, 500.0))


def main() -> None:
    """Print the Phase 4 tables, the regime table text beside computed, and the urgency the table's s.d. implies."""
    fmt = {"index": False, "float_format": lambda x: f"{x:.2f}"}
    table = stress_table()
    print(f"Phase 4 stress tests: {N_OOD:,} episodes per row; IS in bps; vs_AC paired on the same paths")
    print(table[["scenario", "policy", "mean_IS", "se", "sd_IS", "CVaR95", "vs_AC_bps", "vs_AC_se"]].to_string(**fmt))
    print(f"\nConstraints (text's set: v_bar and q_T) and the participation cap (extension, P_BAR = {P_BAR}, % of"
          " intervals), beliefs")
    columns = ["scenario", "policy", "vbar_qT_violations", "forced_pct", "breach_forecast_pct", "breach_realized_pct",
               "intensity", "alpha_rmse", "NIS", "filter"]
    print(table[columns].to_string(formatters={"alpha_rmse": "{:.4f}".format}, **fmt))
    print("\nRegime table: text beside computed (episodes to converge are not computed: no training here)")
    print(regime_table(regime_3=table.iloc[0].to_dict()).to_string(**fmt))
    kt = kappa_t_for_is_sd(TEXT_REGIME_TABLE["IS std (bps)"][0])
    sds = ", ".join(f"{ac_is_sd_bps(k)[0]:.1f}" for k in (0.0, 2.07, 8.0))
    print(f"Which urgency does the table assume? Its R1 IS s.d. of 15.3 bps needs AC with kappa T = {kt:.1f} "
          f"({ac_is_sd_bps(kt)[1]:.0%} of X0 in the first interval); kappa T = 0, 2.07, 8 give {sds} bps.")


if __name__ == "__main__":
    main()
