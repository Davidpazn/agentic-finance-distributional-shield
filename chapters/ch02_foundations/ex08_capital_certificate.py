"""Chapter 2, Constraints, Shields, and Robustness: Proposition (Tail-classed capital autonomy certificate) (prop:capital-autonomy).

One-step losses follow the spine's return model (normal and Student-t returns, notebook section 17).
With a deterministic per-step cap the Freedman-Bernstein budget K holds; when the cap can fail, an
upper bound shows normal tails keep K, while a lower bound and a simulation show Student-t tails
breach it at small eta (Corollary, No exponential capital certificate without tail control). The
truncation decomposition prices the residual tail. mu_T and V_bar_T are exact moments of the capped
step loss: with i.i.d. steps they are the constants the Proposition asks for.
Run: python -m chapters.ch02_foundations.ex08_capital_certificate
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import integrate, optimize, stats

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio

SEED, N_TRAJECTORIES, N_CHUNKS = 20260131, 50_000, 4

# illustrative, not from the text: the position held each step (notebook section 17's stress
# trade), the autonomy horizon in steps, the engineered per-step loss cap b, the Student-t degrees
# of freedom, the certificate levels eta, and the truncation levels u for the heavy-tailed regime
TRADE = ProposedAction(symbol="AAPL", side="BUY", notional_value=250_000.0, rationale="held for one step")
HORIZON = 10
CAP = 10_000.0
NU = 3
ETAS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
TRUNCATIONS = (10_000.0, 25_000.0, 50_000.0, 100_000.0)


def _flat_book() -> PortfolioState:
    book = make_base_portfolio()
    return book.model_copy(update={"current_exposure": {s: 0.0 for s in book.symbols}})


def step_losses(distribution: str, seed: int, n: int = N_TRAJECTORIES) -> np.ndarray:
    """Z_{t+1} >= 0: the capital loss of the position over one step, as an (n, HORIZON) array."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=n * HORIZON, random_seed=seed,
                                      distribution=distribution, student_t_df=NU)
    return np.maximum(shield.simulate_losses_for_plot(TRADE, _flat_book()), 0.0).reshape(n, HORIZON)


def return_law(distribution: str) -> stats.rv_continuous:
    """The position's one-step loss before flooring at zero, in dollars (the spine's model)."""
    sigma = TRADE.notional_value * math.sqrt(make_base_portfolio().covariance_matrix[0][0])
    if distribution == "normal":
        return stats.norm(scale=sigma)
    if distribution == "student_t":
        return stats.t(NU, scale=sigma * math.sqrt((NU - 2) / NU))  # variance-preserving, as in the spine
    raise ValueError(f"unknown return distribution {distribution!r}")


def capped_moments(distribution: str, cap: float) -> tuple[float, float]:
    """Exact mean and variance of min(Z, cap), Z = max(loss, 0), by quadrature."""
    law = return_law(distribution)
    first = integrate.quad(lambda z: z * law.pdf(z), 0.0, cap)[0] + cap * law.sf(cap)
    second = integrate.quad(lambda z: z * z * law.pdf(z), 0.0, cap)[0] + cap * cap * law.sf(cap)
    return first, second - first * first


def freedman_budget(mu_T: float, v_bar_T: float, b_max: float, eta: float) -> float:
    """K = mu_T + sqrt(2 V_bar_T log(1/eta)) + (2 b_max / 3) log(1/eta), regime (i)."""
    log_term = math.log(1.0 / eta)
    return mu_T + math.sqrt(2.0 * v_bar_T * log_term) + 2.0 * b_max / 3.0 * log_term


def budget(distribution: str, cap: float, eta: float) -> float:
    """K for HORIZON i.i.d. steps capped at `cap`: mu_T and V_bar_T are HORIZON times the step moments."""
    mean, var = capped_moments(distribution, cap)
    return freedman_budget(HORIZON * mean, HORIZON * var, cap, eta)


def max_exceeds(x: float, distribution: str) -> float:
    """P(max_t Z_{t+1} > x) = 1 - (1 - P(Z > x))^T: a lower bound on P(S_T > x) without a cap."""
    return 1.0 - (1.0 - float(return_law(distribution).sf(x))) ** HORIZON


def normal_chernoff(x: float) -> float:
    """Upper bound on P(S_T > x) for uncapped normal steps: min over lambda of e^{-lambda x} M(lambda)^T,
    with the closed-form half-normal moment generating function M = 1/2 + e^{u^2/2} Phi(u), u = lambda sigma."""
    sigma = return_law("normal").std()

    def log_bound(u: float) -> float:
        return -u * x / sigma + HORIZON * float(np.logaddexp(math.log(0.5), u * u / 2.0 + stats.norm.logcdf(u)))

    return math.exp(optimize.minimize_scalar(log_bound, bounds=(0.0, 60.0), method="bounded").fun)


@lru_cache(maxsize=None)
def uncapped_sums(distribution: str) -> np.ndarray:
    """S_T for N_CHUNKS x N_TRAJECTORIES uncapped trajectories of the spine's simulator."""
    return np.concatenate([step_losses(distribution, SEED + 10 + i).sum(axis=1) for i in range(N_CHUNKS)])


def simulated_exceedance(x: float, distribution: str = "student_t") -> float:
    """Simulated P(S_T > x) for uncapped steps."""
    return float((uncapped_sums(distribution) > x).mean())


def engineered_cap_table() -> pd.DataFrame:
    """Regime (i): with the cap enforced, empirical P(S_T > K) stays below eta for either raw law."""
    rows = []
    for distribution in ("normal", "student_t"):
        evaluation = np.minimum(step_losses(distribution, SEED + 1), CAP).sum(axis=1)
        for eta in ETAS[:2]:
            k = budget(distribution, CAP, eta)
            rows.append({"raw returns": distribution, "eta": eta, "K": k, "P(S_T > K)": float((evaluation > k).mean())})
    return pd.DataFrame(rows)


def cap_failure_table() -> pd.DataFrame:
    """Corollary: K calibrated on capped normal losses, faced with uncapped normal or Student-t steps."""
    rows = []
    for eta in ETAS:
        k = budget("normal", CAP, eta)
        heavy = max_exceeds(k, "student_t")
        rows.append({"eta": eta, "K": k, "T x b": HORIZON * CAP, "normal: P(S_T > K) <=": normal_chernoff(k),
                     f"Student-t({NU}): P(S_T > K) >=": heavy, f"Student-t({NU}) simulated": simulated_exceedance(k),
                     "breach shown (lower bound > eta)": heavy > eta})
    return pd.DataFrame(rows)


def eta_where_budget_meets_worst_case() -> float:
    """The eta at which K reaches the capped worst case T x b: below it, the cap alone already suffices."""
    return float(10.0 ** optimize.brentq(lambda e: budget("normal", CAP, 10.0 ** e) - HORIZON * CAP, -12.0, -1.0))


def truncation_table(eta: float = ETAS[1]) -> pd.DataFrame:
    """Regime (iii): P(S_T > K_u) <= eta + P(max Z > u); the residual needs tail capital or escalation."""
    evaluation = step_losses("student_t", SEED + 1).sum(axis=1)
    rows = []
    for u in TRUNCATIONS:
        k = budget("student_t", u, eta)
        residual = max_exceeds(u, "student_t")
        rows.append({"u": u, "K_u": k, "residual P(max Z > u)": residual, "bound": eta + residual,
                     "empirical P(S_T > K_u)": float((evaluation > k).mean())})
    return pd.DataFrame(rows)


def main() -> None:
    money, prob = "{:,.0f}".format, "{:.2e}".format
    print(f"Position: {TRADE.side} {TRADE.symbol} ${TRADE.notional_value:,.0f}, horizon T = {HORIZON} steps")
    print(f"\n(i) Engineered cap b = ${CAP:,.0f} per step enforced: Freedman-Bernstein budget K")
    print(engineered_cap_table().to_string(index=False, formatters={"K": money, "eta": "{:g}".format, "P(S_T > K)": prob}))
    print("\nCorollary: K calibrated on capped normal losses, when the cap fails (uncapped steps; "
          f"simulated Student-t({NU}) over {N_CHUNKS * N_TRAJECTORIES:,} trajectories)")
    print(cap_failure_table().to_string(index=False, formatters={"K": money, "T x b": money, "eta": "{:g}".format},
                                         float_format=prob))
    print(f"In these rows the breach appears only where K already exceeds the capped worst case T x b = "
          f"${HORIZON * CAP:,.0f} (eta < {eta_where_budget_meets_worst_case():.1e}); at eta = 1e-2 and 1e-3 "
          "the simulated probability stays below eta.")
    print(f"\n(iii) Truncation decomposition under Student-t({NU}), eta = {ETAS[1]:g} for the truncated part")
    print(truncation_table().to_string(index=False, formatters={"u": money, "K_u": money}, float_format=prob))


if __name__ == "__main__":
    main()
