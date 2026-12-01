"""Chapter 11, Four Canonical Priors in Closed Form (sec:four_priors).

Markowitz, Merton, Almgren--Chriss and Avellaneda--Stoikov as typed closed forms,
each evaluated on what the text says it is right (and, for Markowitz, wrong) about.
Notice the last block: the Avellaneda--Stoikov spread as the text prints it beside
the 2008 form.
Run: python -m chapters.ch11_benchmarks_deployment.ex01_classical_priors
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from agentic_spine import build_covariance

# Illustrative inputs, not from the text.
EQUITIES = ["AAPL", "MSFT", "TSLA", "NVDA", "JPM"]
MU_DAILY = np.array([6.0, 5.0, 9.0, 10.0, 3.0]) * 1e-4
MU_NOISE = 0.20
MERTON_MU, MERTON_R = 0.07, 0.03
AC_X0, AC_T = 100_000.0, 1.0
AS_S, AS_SIGMA, AS_GAMMA, AS_K, AS_T = 100.0, 2.0, 0.1, 1.5, 1.0
SEED = 11


def _check_positive(**values: float) -> None:
    for name, value in values.items():
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive, got {value!r}")


def markowitz_weights(mu: np.ndarray, sigma: np.ndarray, lam: float) -> np.ndarray:
    """w* = Sigma^{-1} mu / lambda; a covariance that is not positive definite raises."""
    _check_positive(lam=lam)
    np.linalg.cholesky(sigma)
    return np.linalg.solve(sigma, mu) / lam


def merton_fraction(mu: float, r: float, gamma: float, sigma: float) -> float:
    """w* = (mu - r) / (gamma sigma^2), the CRRA--GBM risky share."""
    _check_positive(gamma=gamma, sigma=sigma)
    return (mu - r) / (gamma * sigma**2)


def ac_kappa(lam: float, sigma: float, eta: float) -> float:
    """kappa = sqrt(lambda sigma^2 / eta), with eta the per-share linear temporary impact."""
    _check_positive(lam=lam, sigma=sigma, eta=eta)
    return math.sqrt(lam * sigma**2 / eta)


def ac_schedule(X0: float, kappa: float, T: float, t: np.ndarray | float) -> np.ndarray:
    """Remaining holdings x*(t) = X0 sinh(kappa (T - t)) / sinh(kappa T); kappa = 0 is TWAP."""
    _check_positive(T=T)
    if not math.isfinite(kappa) or kappa < 0:
        raise ValueError(f"kappa must be finite and non-negative, got {kappa!r}")
    t = np.asarray(t, dtype=float)
    if np.any((t < 0) | (t > T)):
        raise ValueError("t must lie in [0, T]")
    if kappa == 0.0:
        return X0 * (1.0 - t / T)
    return X0 * np.sinh(kappa * (T - t)) / np.sinh(kappa * T)


def as_reservation_price(s: float, q: float, gamma: float, sigma: float, T: float, t: float) -> float:
    """r(s, q, t) = s - q gamma sigma^2 (T - t)."""
    return s - q * gamma * sigma**2 * (T - t)


def as_offsets_as_printed(gamma: float, sigma: float, k: float, T: float, t: float) -> tuple[float, float]:
    """(delta+, delta-) = gamma sigma^2 (T - t) +/- log(1 + gamma/k)/gamma, as the text prints it."""
    _check_positive(gamma=gamma, k=k)
    base, tilt = gamma * sigma**2 * (T - t), math.log1p(gamma / k) / gamma
    return base + tilt, base - tilt


def as_half_spread(gamma: float, sigma: float, k: float, T: float, t: float) -> float:
    """Avellaneda--Stoikov (2008): each quote sits gamma sigma^2 (T - t)/2 + log(1 + gamma/k)/gamma from r."""
    _check_positive(gamma=gamma, k=k)
    return 0.5 * gamma * sigma**2 * (T - t) + math.log1p(gamma / k) / gamma


def markowitz_noise_study(seed: int = SEED, draws: int = 500) -> dict[str, float]:
    """Under MU_NOISE noise in mu: weight swing (wrong about), sign survival and rank correlation (right about)."""
    sigma = build_covariance(EQUITIES)
    w = markowitz_weights(MU_DAILY, sigma, 5.0)
    rng = np.random.default_rng(seed)
    noisy = [markowitz_weights(MU_DAILY * (1 + MU_NOISE * rng.standard_normal(len(EQUITIES))), sigma, 5.0)
             for _ in range(draws)]
    return {"swing": float(np.median([np.linalg.norm(x - w) / np.linalg.norm(w) for x in noisy])),
            "signs_kept": float(np.mean([np.all(np.sign(x) == np.sign(w)) for x in noisy])),
            "rank_corr": float(np.median([stats.spearmanr(x, w)[0] for x in noisy]))}


def prior_table() -> pd.DataFrame:
    """One row per checked property: prior, quantity, value."""
    sigma = build_covariance(EQUITIES)
    w5, w10 = markowitz_weights(MU_DAILY, sigma, 5.0), markowitz_weights(MU_DAILY, sigma, 10.0)
    noise = markowitz_noise_study()
    rows = [
        ("Markowitz", "w* at lambda=5 (" + ", ".join(EQUITIES) + ")", np.array2string(w5, precision=3)),
        ("Markowitz", "max |w*(lambda=10) - w*(lambda=5)/2|", f"{np.max(np.abs(w10 - w5 / 2)):.1e}"),
        ("Markowitz", f"median |dw|/|w| under {MU_NOISE:.0%} noise in mu", f"{noise['swing']:.2f}"),
        ("Markowitz", "share of noisy draws keeping every sign", f"{noise['signs_kept']:.2f}"),
        ("Markowitz", "median rank correlation of noisy w* with w*", f"{noise['rank_corr']:.2f}"),
    ]
    for gamma, vol in ((2.0, 0.20), (4.0, 0.20), (2.0, 0.40)):
        rows.append(("Merton", f"w* at gamma={gamma:g}, sigma={vol:.2f}",
                     f"{merton_fraction(MERTON_MU, MERTON_R, gamma, vol):.4f}"))
    for kappa_T in (0.0, 2.0, 8.0):
        x = ac_schedule(AC_X0, kappa_T / AC_T, AC_T, [0.25, 0.5, 0.75]) / AC_X0
        rows.append(("Almgren-Chriss", f"x*(t)/X0 at t=T/4,T/2,3T/4, kappa T={kappa_T:g}",
                     np.array2string(x, precision=3)))
    for q in (-2.0, 0.0, 2.0):
        rows.append(("Avellaneda-Stoikov", f"r(s, q={q:g}, t=0)",
                     f"{as_reservation_price(AS_S, q, AS_GAMMA, AS_SIGMA, AS_T, 0.0):.3f}"))
    up, down = as_offsets_as_printed(AS_GAMMA, AS_SIGMA, AS_K, AS_T, 0.0)
    half = as_half_spread(AS_GAMMA, AS_SIGMA, AS_K, AS_T, 0.0)
    rows += [
        ("Avellaneda-Stoikov", "text: (delta+, delta-) at t=0", f"({up:.3f}, {down:.3f})"),
        ("Avellaneda-Stoikov", "AS 2008: (delta_ask, delta_bid) at t=0", f"({half:.3f}, {half:.3f})"),
        ("Avellaneda-Stoikov", "total spread: text vs AS 2008", f"{up + down:.3f} vs {2 * half:.3f}"),
    ]
    return pd.DataFrame(rows, columns=["prior", "quantity", "value"])


def main() -> None:
    """Print the four priors' checked properties."""
    with pd.option_context("display.max_colwidth", 80, "display.width", 140):
        print(prior_table().to_string(index=False))


if __name__ == "__main__":
    main()
