"""Chapter 11, Statistical Validation Framework: Definition (Policy Comparison Test), Proposition (Sample Size for A/B Testing), Algorithm (Block Bootstrap for Policy Performance).

A promotion gate for a candidate execution policy: Welch's test, the sample size,
Bonferroni and Benjamini--Hochberg, and the block bootstrap on serially correlated
shortfall. Notice that two months of shadow data cannot promote anything, and that
an i.i.d. bootstrap on autocorrelated returns gives intervals that cover too rarely.
Run: python -m chapters.ch11_benchmarks_deployment.ex11_promotion_statistics
"""
from __future__ import annotations

import math
from typing import Literal

import numpy as np
import pandas as pd
from scipy import stats

ALPHA, BETA, SIGMA_BPS, DELTA_BPS, K_CANDIDATES = 0.05, 0.20, 10.0, 2.0, 10
TEXT_N_TWO_SIDED, TEXT_N_ONE_SIDED, TEXT_BONFERRONI = 392, 309, 0.005
TRADING_DAYS_PER_YEAR, TWO_MONTHS_DAYS = 252, 42

# Illustrative, not from the text: autocorrelation of daily shortfall, block length, bootstrap and Monte Carlo sizes.
PHI, BLOCK, B_BOOT, N_DAYS, N_DATASETS, SEED = 0.5, 10, 500, 250, 200, 31


def required_n(delta: float = DELTA_BPS, sigma: float = SIGMA_BPS, alpha: float = ALPHA, beta_: float = BETA,
               two_sided: bool = True, rounded_z: bool = False) -> float:
    """n >= 2 (z_{1-alpha/2} + z_{1-beta})^2 sigma^2 / delta^2 per policy (unrounded); see rounded_z below."""
    if rounded_z:  # the two-decimal quantiles that reproduce the text's 392 and "about 309"
        z_alpha, z_beta = (1.96 if two_sided else 1.645), 0.84
    else:
        z_alpha = stats.norm.ppf(1 - alpha / 2) if two_sided else stats.norm.ppf(1 - alpha)
        z_beta = stats.norm.ppf(1 - beta_)
    return 2 * (z_alpha + z_beta) ** 2 * sigma**2 / delta**2


def welch_test(j1: np.ndarray, j2: np.ndarray) -> dict[str, float]:
    """t = (J2_bar - J1_bar) / sqrt(s1^2/n + s2^2/n), with nu = n - 1 as printed and the Welch--Satterthwaite nu."""
    n = len(j1)
    v1, v2 = j1.var(ddof=1) / n, j2.var(ddof=1) / n
    t = (j2.mean() - j1.mean()) / math.sqrt(v1 + v2)
    nu_ws = (v1 + v2) ** 2 / (v1**2 / (n - 1) + v2**2 / (n - 1))
    return {"diff": float(j2.mean() - j1.mean()), "t": float(t), "nu_text": n - 1, "nu_welch": float(nu_ws),
            "p_text": float(2 * stats.t.sf(abs(t), n - 1)), "p_welch": float(2 * stats.t.sf(abs(t), nu_ws))}


def promotion_gate(j1: np.ndarray, j2: np.ndarray, k: int = 1) -> tuple[Literal["allow", "escalate", "reject"], str]:
    """allow = promote; escalate = stay in shadow mode; reject = keep the incumbent (also on any error).

    An extension of the Definition and Remark: the decision uses the Welch--Satterthwaite p-value (the text's
    nu = n - 1 is printed beside it) at a Bonferroni-adjusted level for k candidates.
    """
    try:
        needed = math.ceil(required_n())
        if len(j1) != len(j2) or len(j1) < needed:
            return "escalate", f"n = {min(len(j1), len(j2))} < {needed}: stay in shadow mode"
        test = welch_test(np.asarray(j1, dtype=float), np.asarray(j2, dtype=float))
        if not all(math.isfinite(test[key]) for key in ("t", "p_welch")):
            return "reject", "test statistic not finite"
        alpha_adj = ALPHA / k
        if test["p_welch"] < alpha_adj and test["diff"] > 0:
            return "allow", f"p_welch = {test['p_welch']:.4f} < {alpha_adj:.4f}, favorable"
        return "reject", f"p_welch = {test['p_welch']:.4f} vs {alpha_adj:.4f}, diff {test['diff']:+.2f} bps"
    except Exception as err:
        return "reject", f"failed closed on {type(err).__name__}: {err}"


def benjamini_hochberg(p_values: np.ndarray, alpha: float = ALPHA) -> np.ndarray:
    """Step-up: reject the j smallest p-values for the largest j with p_(j) <= alpha j / k."""
    k = len(p_values)
    order = np.argsort(p_values)
    passing = np.nonzero(p_values[order] <= alpha * np.arange(1, k + 1) / k)[0]
    rejected = np.zeros(k, dtype=bool)
    if len(passing):
        rejected[order[: passing[-1] + 1]] = True
    return rejected


def block_bootstrap_ci(j: np.ndarray, block: int, b: int, alpha: float,
                       rng: np.random.Generator) -> tuple[float, float]:
    """Algorithm as printed: resample ceil(n/l) non-overlapping blocks, keep n, take order statistics B alpha/2."""
    n = len(j)
    lo_rank, hi_rank = math.floor(b * alpha / 2), math.ceil(b * (1 - alpha / 2))
    if lo_rank < 1:
        raise ValueError(f"B = {b} is too small for a {1 - alpha:.0%} interval")
    blocks = [j[i:i + block] for i in range(0, n, block)]
    picks = rng.integers(0, len(blocks), size=(b, len(blocks)))
    means = np.sort([np.concatenate([blocks[i] for i in row])[:n].mean() for row in picks])
    return float(means[lo_rank - 1]), float(means[hi_rank - 1])


def ar1_shortfall(n: int, rng: np.random.Generator, mean: float = 0.0, phi: float = PHI) -> np.ndarray:
    """Daily risk-adjusted return (bps) with AR(1) serial dependence and marginal s.d. SIGMA_BPS."""
    e = rng.standard_normal(n) * SIGMA_BPS * math.sqrt(1 - phi**2)
    x = np.empty(n)
    x[0] = rng.standard_normal() * SIGMA_BPS
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    return mean + x


def bootstrap_coverage(n_datasets: int = N_DATASETS, seed: int = SEED) -> pd.DataFrame:
    """Share of 95% intervals covering the true mean (0): i.i.d. (l = 1) vs block (l = BLOCK) bootstrap."""
    rng = np.random.default_rng(seed)
    data = [ar1_shortfall(N_DAYS, rng) for _ in range(n_datasets)]
    rows = []
    for label, block in (("i.i.d. bootstrap (l = 1)", 1), (f"block bootstrap (l = {BLOCK})", BLOCK)):
        cis = np.array([block_bootstrap_ci(j, block, B_BOOT, ALPHA, rng) for j in data])
        rows.append({"method": label, "coverage": float(np.mean((cis[:, 0] <= 0) & (0 <= cis[:, 1]))),
                     "mean_width_bps": float(np.mean(cis[:, 1] - cis[:, 0]))})
    return pd.DataFrame(rows)


def promotion_cases(seed: int = SEED) -> pd.DataFrame:
    """The gate on independent daily outcomes: two months of shadow data, then a powered run alone and among k."""
    rng = np.random.default_rng(seed)
    n_full = math.ceil(required_n())
    j1, j2 = (rng.normal(mu, SIGMA_BPS, n_full) for mu in (0.0, DELTA_BPS))
    rows = []
    for label, n, k in (("shadow, two months", TWO_MONTHS_DAYS, 1), ("powered run, 1 candidate", n_full, 1),
                        (f"powered run, best of {K_CANDIDATES}", n_full, K_CANDIDATES)):
        status, reason = promotion_gate(j1[:n], j2[:n], k)
        test = welch_test(j1[:n], j2[:n])
        rows.append({"case": label, "n": n, "k": k, **{key: test[key] for key in ("t", "nu_text", "nu_welch",
                     "p_text", "p_welch")}, "status": status, "reason": reason})
    return pd.DataFrame(rows)


def main() -> None:
    """Print the sample-size comparison, the promotion gate, multiple testing, and bootstrap coverage."""
    two, one = required_n(), required_n(two_sided=False)
    print(f"sample size: two-sided {two:.2f} -> n >= {math.ceil(two)} (text {TEXT_N_TWO_SIDED}); one-sided "
          f"{one:.2f} -> {math.ceil(one)} (text about {TEXT_N_ONE_SIDED}); with z rounded to 1.96/1.645 and 0.84: "
          f"{required_n(rounded_z=True):.1f} and {required_n(two_sided=False, rounded_z=True):.1f}")
    print(f"  at one trajectory a day: {math.ceil(two)} days = {math.ceil(two) / TRADING_DAYS_PER_YEAR:.2f} years; "
          f"two months ({TWO_MONTHS_DAYS} days) needs {math.ceil(two) / TWO_MONTHS_DAYS:.1f} trajectories a day")
    print(f"Bonferroni, k = {K_CANDIDATES}: alpha_adj = {ALPHA / K_CANDIDATES:.3f} (text {TEXT_BONFERRONI})")
    print(promotion_cases().to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    p_values = np.array([0.001, 0.004, 0.006, 0.012, 0.03, 0.2, 0.4, 0.5, 0.7, 0.9])
    print(f"illustrative p-values {p_values.tolist()}: Bonferroni promotes {int(np.sum(p_values < ALPHA / 10))},"
          f" Benjamini-Hochberg {int(benjamini_hochberg(p_values).sum())}")
    print(f"bootstrap on AR(1) daily data (phi = {PHI}, {N_DAYS} days, B = {B_BOOT}, {N_DATASETS} datasets):")
    print(bootstrap_coverage().to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
