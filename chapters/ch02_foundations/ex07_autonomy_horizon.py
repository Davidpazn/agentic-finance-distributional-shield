"""Chapter 2, Constraints, Shields, and Robustness: Corollary (Autonomy horizon bound under independent step errors) (cor:autonomy-bound).

Reproduces the reliability-decay numbers, the autonomy-horizon table, the union bound and the
no-failure sample sizes, then derives a horizon from validation counts with a one-sided
Clopper-Pearson bound. Applied to the spine's packet, treating its four hand-built invalid cases as if
they were independent trials, 0 false accepts in 4 would support no unsupervised step.
Run: python -m chapters.ch02_foundations.ex07_autonomy_horizon
"""
from __future__ import annotations

import math
from fractions import Fraction
from pathlib import Path

import pandas as pd
from scipy.stats import betabinom, binom

from experiments.execution_spine import clopper_pearson

SPINE_METRICS = Path(__file__).resolve().parents[2] / "data" / "execution_spine_metrics.csv"

# Values printed in the text.
P_DECAY, T_YEAR, RHO = 0.995, 252, 0.1
TEXT_DECAY = {"p^T": 0.283, "failure rate": 0.72, "sd inflation": 5.0, "rho lower bound": -0.004}
TABLE_P = (0.99, 0.999, 0.9999, 0.99999)
TABLE_EPS = (1e-2, 1e-3, 1e-6)
TEXT_TABLE = {0.99: (1, 0, 0), 0.999: (10, 1, 0), 0.9999: (100, 10, 0), 0.99999: (1005, 100, 0)}
DELTA, Q_STARS = 0.05, (1e-4, 1e-5, 1e-6)
TEXT_SAMPLE_SIZES = (29_956, 299_572, 2_995_731)

# illustrative, not from the text: the failure budget used to turn validation counts into a
# horizon, and three validation campaigns of a fixed task (m failures in n trials)
EPS_CERT = 1e-2
CAMPAIGNS = (("0 failures in 300", 0, 300), ("0 failures in 29,956", 0, 29_956), ("3 failures in 29,956", 3, 29_956))


def trajectory_reliability(p: float, horizon: int) -> float:
    """Proposition (Reliability decay under compounding): P(trajectory correct) = p^T."""
    return p ** horizon


def t_max(p: float, eps: float) -> float:
    """T_max(p, eps) = floor(log(1 - eps) / log p); infinite when p = 1, zero unless 0 < p <= 1, 0 < eps < 1."""
    if not (0.0 < p <= 1.0 and 0.0 < eps < 1.0):
        return 0.0  # fail closed: an invalid reliability or budget supports no unsupervised step
    return math.inf if p == 1.0 else float(math.floor(math.log(1.0 - eps) / math.log(p)))


def t_max_union(q: float, eps: float) -> int:
    """Remark (Dependence-robust autonomy bound): sum of q_t <= eps gives T <= floor(eps / q).

    The quotient is taken on the decimal values (0.29 / 0.01 is 29, where floats give 28.999...)."""
    if not (0.0 < q <= 1.0 and 0.0 < eps < 1.0):
        return 0
    return math.floor(Fraction(repr(float(eps))) / Fraction(repr(float(q))))


def q_upper(m: int, n: int, delta: float = DELTA) -> float:
    """One-sided 1 - delta Clopper-Pearson bound B^{-1}(1 - delta; m + 1, n - m), 1 when m = n.

    It equals the upper end of the spine's two-sided interval at alpha = 2 delta."""
    if n <= 0 or not 0 <= m <= n:
        return 1.0  # fail closed: counts that cannot be validated certify nothing
    return clopper_pearson(m, n, alpha=2.0 * delta)[1]


def no_failure_sample_size(q_star: float, delta: float = DELTA) -> int:
    """Corollary (No-failure sample size): the least n with n >= log(delta) / log(1 - q_star)."""
    return math.ceil(math.log(delta) / math.log(1.0 - q_star))


def decay_table() -> pd.DataFrame:
    """Text and computed values for the reliability-decay proposition."""
    computed = {"p^T": trajectory_reliability(P_DECAY, T_YEAR), "failure rate": 1.0 - P_DECAY ** T_YEAR,
                "sd inflation": math.sqrt(1.0 + (T_YEAR - 1) * RHO), "rho lower bound": -1.0 / (T_YEAR - 1)}
    return pd.DataFrame([{"quantity": k, "text": TEXT_DECAY[k], "computed": v} for k, v in computed.items()])


def correlated_errors() -> pd.DataFrame:
    """Extension: one law with Corr(E_s, E_t) = rho (beta-binomial) beside independence.

    The variance matches the text's formula for any such law; P(no error) depends on the full law."""
    q = 1.0 - P_DECAY
    scale = 1.0 / RHO - 1.0
    laws = (("independent (binomial)", binom(T_YEAR, q), 0.0),
            (f"beta-binomial, rho = {RHO}", betabinom(T_YEAR, q * scale, (1.0 - q) * scale), RHO))
    return pd.DataFrame([{"error-count law": name, "P(N_T = 0)": float(law.pmf(0)), "sd(N_T)": float(law.std()),
                          "text formula sd": math.sqrt(T_YEAR * q * (1 - q) * (1 + (T_YEAR - 1) * rho)),
                          "P(N_T >= 5)": float(law.sf(4))} for name, law, rho in laws])


def horizon_table() -> pd.DataFrame:
    """The autonomy-horizon table as computed, with the text's value in brackets."""
    return pd.DataFrame([{"p": p, **{f"eps={e:g}": f"{t_max(p, e):.0f} ({TEXT_TABLE[p][j]})"
                                     for j, e in enumerate(TABLE_EPS)}} for p in TABLE_P])


def certified_horizons() -> pd.DataFrame:
    """Point-estimate versus certified horizons, including the spine's B3 packet read as independent trials."""
    spine = pd.read_csv(SPINE_METRICS)
    b3 = spine[(spine.system == "B3 typed shield") & (spine.metric == "false_accept_invalid")].iloc[0]
    rows = []
    for label, m, n in ((f"spine B3 packet, {int(b3.k)} false accepts in {int(b3.n)}*", int(b3.k), int(b3.n)), *CAMPAIGNS):
        p_hat, p_cert = 1.0 - m / n, 1.0 - q_upper(m, n)
        rows.append({"validation": label, "p_hat": p_hat, "p certified": p_cert,
                     "T_max(p_hat)": t_max(p_hat, EPS_CERT), "T_max(p certified)": t_max(p_cert, EPS_CERT),
                     "union T": t_max_union(q_upper(m, n), EPS_CERT)})
    return pd.DataFrame(rows)


def _horizon(value: float) -> str:
    return "inf" if math.isinf(value) else f"{value:.0f}"


def main() -> None:
    print(f"Reliability decay, p = {P_DECAY}, T = {T_YEAR}, rho = {RHO}")
    print(decay_table().to_string(index=False, float_format="{:.4f}".format))
    print("\nExtension: what a constant pairwise correlation does to the error count")
    print(correlated_errors().to_string(index=False, float_format="{:.4f}".format))
    print("\nT_max(p, eps) = floor(log(1 - eps) / log p): computed (text)")
    print(horizon_table().to_string(index=False))
    exact = [no_failure_sample_size(q) for q in Q_STARS]
    approx = [math.log(1.0 / DELTA) / q for q in Q_STARS]
    print(f"\nNo-failure sample sizes at delta = {DELTA}: text {TEXT_SAMPLE_SIZES}, computed {tuple(exact)}, "
          f"approximation log(1/delta)/q* = ({', '.join(f'{a:,.1f}' for a in approx)})")
    print(f"\nHorizons from validation counts at delta = {DELTA}, eps = {EPS_CERT}: use p certified, not p_hat")
    print(certified_horizons().to_string(index=False, float_format="{:.6f}".format, formatters={
        "T_max(p_hat)": _horizon, "T_max(p certified)": _horizon}))
    print("* four hand-built invalid proposals, treated as if they were independent trials of a fixed task")


if __name__ == "__main__":
    main()
