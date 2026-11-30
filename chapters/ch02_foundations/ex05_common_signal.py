"""Chapter 2, Common Noise and Common Priors: Proposition (Common signal as a correlating device) (prop:common-signal-corr).

Agents that never exchange a message still move together when they read one public signal Z through
one prior: Cov(A_i, A_j) = Cov(E[A_i|Z], E[A_j|Z]), which is Var(m(Z)) >= 0 for identical policies.
Removing a chat channel removes only the conditional covariance it added. Extensions beyond the
two-agent Proposition: a population of copies does not diversify the common term away, and the
spine's per-proposal shield admits every one of these correlated proposals.
Run: python -m chapters.ch02_foundations.ex05_common_signal
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from numpy.polynomial.hermite_e import hermegauss

from agentic_spine import DeterministicRiskShield, ProposedAction, core_policy

SEED, N_DRAWS, N_POPULATION_DRAWS, N_SHIELD_CHECKS = 20260131, 1_000_000, 20_000, 2_000
POPULATIONS = (1, 10, 100, 1_000)

# illustrative, not from the text: the policy's dollar response to a standard-normal public signal,
# the residual (idiosyncratic) noise in dollars, a second desk's slope, and the weight with which a
# chatting agent copies its peer's residual
SCALE = 200_000.0
SIGMA = 100_000.0
SECOND_DESK_SLOPE = 0.5
CHAT_WEIGHT = 0.6
UNIT = 1e6  # report covariances in (USD 1,000)^2


def m(z: np.ndarray) -> np.ndarray:
    """E[A | Z = z] for agents built on the same prior: a saturating response to the signal."""
    return SCALE * np.tanh(z)


def var_under_normal(f: Callable[[np.ndarray], np.ndarray], degree: int = 80) -> float:
    """Var(f(Z)) for Z ~ N(0, 1) by Gauss-Hermite quadrature: an independent check on Monte Carlo."""
    nodes, weights = hermegauss(degree)
    weights = weights / np.sqrt(2.0 * np.pi)
    mean = float(weights @ f(nodes))
    return float(weights @ (f(nodes) - mean) ** 2)


def simulate_pair(scenario: str, n: int = N_DRAWS, seed: int = SEED) -> dict[str, np.ndarray]:
    """Draws of Z, the two actions, and their conditional means E[A_i | Z], E[A_j | Z]."""
    rng = np.random.default_rng(seed)
    z, eps_i, eps_j = rng.standard_normal(n), SIGMA * rng.standard_normal(n), SIGMA * rng.standard_normal(n)
    if scenario == "no common signal":
        m_i, m_j = np.zeros(n), np.zeros(n)
    elif scenario == "same signal, different slopes":
        m_i, m_j = SCALE * z, SECOND_DESK_SLOPE * SCALE * z
    else:
        m_i = m_j = m(z)
    if scenario == "same prior, chat on":
        eps_j = CHAT_WEIGHT * eps_i + np.sqrt(1.0 - CHAT_WEIGHT ** 2) * eps_j  # breaks conditional independence
    return {"z": z, "a_i": m_i + eps_i, "a_j": m_j + eps_j, "m_i": m_i, "m_j": m_j}


SCENARIOS: dict[str, float] = {
    "no common signal": 0.0,
    "same signal, different slopes": SECOND_DESK_SLOPE * SCALE ** 2,
    "same prior, chat on": var_under_normal(m) + CHAT_WEIGHT * SIGMA ** 2,
    "same prior, chat removed": var_under_normal(m),
}


def _cov(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.cov(x, y)[0, 1])


def _cov_se(x: np.ndarray, y: np.ndarray) -> float:
    """Monte Carlo standard error of the sample covariance, from the centred products."""
    return float(np.std((x - x.mean()) * (y - y.mean()), ddof=1) / np.sqrt(len(x)))


def covariance_table(n: int = N_DRAWS, seed: int = SEED) -> pd.DataFrame:
    """Sample Cov(A_i, A_j) next to Cov(E[A_i|Z], E[A_j|Z]) and the population value per scenario."""
    rows = []
    for scenario, population_cov in SCENARIOS.items():
        draws = simulate_pair(scenario, n, seed)
        rows.append({"scenario": scenario, "Cov(A_i,A_j)": _cov(draws["a_i"], draws["a_j"]) / UNIT,
                     "s.e.": _cov_se(draws["a_i"], draws["a_j"]) / UNIT,
                     "Cov(E[A_i|Z],E[A_j|Z])": _cov(draws["m_i"], draws["m_j"]) / UNIT,
                     "population Cov": population_cov / UNIT,
                     "Corr(A_i,A_j)": float(np.corrcoef(draws["a_i"], draws["a_j"])[0, 1])})
    return pd.DataFrame(rows)


def population_table(n: int = N_POPULATION_DRAWS, seed: int = SEED) -> pd.DataFrame:
    """Extension: Var of the mean action of N identical agents, Var(m(Z)) + sigma^2 / N, floored by Var(m(Z))."""
    rows = []
    for size in POPULATIONS:
        rng = np.random.default_rng(seed)
        z, total = rng.standard_normal(n), np.zeros(n)
        for _ in range(size):
            total += m(z) + SIGMA * rng.standard_normal(n)
        rows.append({"N agents": size, "Var(mean action)": float(np.var(total / size, ddof=1)) / UNIT,
                     "Var(m(Z)) + sigma^2/N": (var_under_normal(m) + SIGMA ** 2 / size) / UNIT})
    return pd.DataFrame(rows)


def per_proposal_allow_rate(actions: np.ndarray) -> float:
    """Extension: share of single-agent proposals the spine's deterministic shield allows; errors reject."""
    policy = core_policy()
    shield = DeterministicRiskShield(policy.desk_risk_limit, policy.restricted_list)
    allowed = 0
    for a in actions:
        try:
            proposal = ProposedAction(symbol="AAPL", side="BUY" if a > 0 else "SELL",
                                      notional_value=abs(float(a)), rationale="common-signal agent")
            allowed += shield.evaluate(proposal).status == "allow"
        except Exception:  # fail closed: a proposal that cannot be typed is not admissible
            continue
    return allowed / len(actions)


def main() -> None:
    fmt = "{:,.1f}".format
    print("Two agents, no messages exchanged except in 'chat on'; covariances in (USD 1,000)^2")
    print(covariance_table().to_string(index=False, formatters={
        "Cov(A_i,A_j)": fmt, "s.e.": fmt, "Cov(E[A_i|Z],E[A_j|Z])": fmt, "population Cov": fmt, "Corr(A_i,A_j)": "{:.3f}".format}))
    print("\nA population of identical agents (same prior, no chat): the common term does not average out")
    print(population_table().to_string(index=False, float_format=fmt))
    draws = simulate_pair("same prior, chat removed")
    print(f"\nPer-proposal shield allow rate for these correlated proposals: "
          f"{per_proposal_allow_rate(draws['a_i'][:N_SHIELD_CHECKS]):.1%} (one proposal at a time; "
          f"the correlation is outside its view)")


if __name__ == "__main__":
    main()
