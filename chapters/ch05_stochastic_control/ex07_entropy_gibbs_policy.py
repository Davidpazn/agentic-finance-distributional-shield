"""Chapter 5, Main Theoretical Results: Theorem (Entropy-regularized verification).

A one-step, discrete-action instance of the Gibbs variational principle in the theorem's proof (an
extension: the HJB itself is not solved). The reference measure m sits on the BUY sizes the shield
allows. Notice that tau log Z equals the best entropy-regularized value, that tau -> 0 recovers the best
admissible size rather than the unconstrained optimum, tau -> infinity recovers m, and pi << m keeps
every draw admissible.
Run: python -m chapters.ch05_stochastic_control.ex07_entropy_gibbs_policy
"""
from __future__ import annotations

from typing import Any, Optional

import numpy as np
from scipy.special import logsumexp

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

SEED = 20260131

# h(a) = a E[X] - a^2 (gamma + lambda Var X) / 2 for BUY AAPL on a $25k grid, with the confident belief
# E[X] = 20bp, sd = 1% (unconstrained optimum $666,667). Illustrative, not from the text.
GRID = np.arange(0.0, 1_000_001.0, 25_000.0)
MEAN, VAR, GAMMA_MV, LAMBDA_MV = 0.002, 0.01**2, 2e-9, 1e-5
TAUS = (1.0, 10.0, 50.0, 200.0, 1e4)
N_RANDOM_POLICIES = 2_000


def score(a: np.ndarray) -> np.ndarray:
    """h(a) = r(x, a) + L^a V(t, x), here the one-step mean-variance reward."""
    return a * MEAN - 0.5 * a**2 * (GAMMA_MV + LAMBDA_MV * VAR)


def admissible_reference(portfolio: PortfolioState, n_simulations: int = DEFAULT_N_SIMS,
                         shield: Optional[DistributionalRiskShield] = None) -> np.ndarray:
    """m: uniform on the sizes the shield allows; an erroring check leaves a size out of the support."""
    shield = shield or DistributionalRiskShield(core_policy(), n_simulations=n_simulations, random_seed=DEFAULT_SEED)
    allowed = np.zeros(len(GRID), dtype=bool)
    for i, a in enumerate(GRID):
        try:
            proposal = ProposedAction(symbol="AAPL", side="BUY", notional_value=float(a), rationale="grid")
            allowed[i] = shield.evaluate(proposal, portfolio).status == "allow"
        except Exception:  # fail closed: never put reference mass on an unverified size
            allowed[i] = False
    if not allowed.any():
        raise ValueError("no admissible action: the reference measure is empty")
    return allowed / allowed.sum()


def kl(pi: np.ndarray, m: np.ndarray) -> float:
    """KL(pi || m), infinite when pi is not absolutely continuous with respect to m."""
    if np.any((pi > 0) & (m == 0)):
        return float("inf")
    mask = pi > 0
    return float(np.sum(pi[mask] * np.log(pi[mask] / m[mask])))


def gibbs_policy(h: np.ndarray, m: np.ndarray, tau: float) -> tuple[np.ndarray, float]:
    """d pi*/dm proportional to exp(h / tau); returns pi* and tau log integral exp(h / tau) dm."""
    support = m > 0
    log_weights = np.full(len(h), -np.inf)
    log_weights[support] = np.log(m[support]) + h[support] / tau
    log_z = float(logsumexp(log_weights[support]))
    return np.exp(log_weights - log_z), tau * log_z


def regularised_value(pi: np.ndarray, h: np.ndarray, m: np.ndarray, tau: float) -> float:
    """E_pi[h] + tau H_m(pi), with H_m = -KL(pi || m) and the -inf convention."""
    return float(pi @ h) - tau * kl(pi, m)


def tau_sweep(m: np.ndarray) -> list[dict[str, Any]]:
    """For each tau: the variational identity, a random-policy check, the mean size, and the distance to m."""
    h, rng = score(GRID), np.random.default_rng(SEED)
    rows = []
    for tau in TAUS:
        pi, value = gibbs_policy(h, m, tau)
        candidates = np.zeros((N_RANDOM_POLICIES, len(GRID)))
        candidates[:, m > 0] = rng.dirichlet(np.ones(int(np.sum(m > 0))), N_RANDOM_POLICIES)
        best_random = max(regularised_value(p, h, m, tau) for p in candidates)
        rows.append({"tau": tau, "E_h": float(pi @ h), "kl": kl(pi, m), "tau_log_z": value,
                     "identity_residual": abs(value - regularised_value(pi, h, m, tau)),
                     "gap_to_best_random": value - best_random, "mean_size": float(pi @ GRID),
                     "p_inadmissible": float(pi[m == 0].sum()), "tv_to_m": 0.5 * float(np.abs(pi - m).sum())})
    return rows


def sample_and_verify(m: np.ndarray, tau: float = 50.0, n_simulations: int = DEFAULT_N_SIMS) -> tuple[float, str]:
    """Draw from pi* and still send the draw through the shield: nothing bypasses evaluate()."""
    pi, _ = gibbs_policy(score(GRID), m, tau)
    a = float(np.random.default_rng(SEED).choice(GRID, p=pi))
    shield = DistributionalRiskShield(core_policy(), n_simulations=n_simulations, random_seed=DEFAULT_SEED)
    verdict = shield.evaluate(ProposedAction(symbol="AAPL", side="BUY", notional_value=a, rationale="Gibbs draw"),
                              make_base_portfolio())
    return a, verdict.status


def main() -> None:
    """Print the support of m, the tau sweep and the absolute-continuity check."""
    m = admissible_reference(make_base_portfolio())
    print(f"supp(m): {int(np.sum(m > 0))} of {len(GRID)} sizes, BUY AAPL 0..{GRID[m > 0].max():,.0f};"
          f" unconstrained argmax of h: {MEAN / (GAMMA_MV + LAMBDA_MV * VAR):,.0f}")
    print(f"{'tau':>8s} {'E_pi[h]':>8s} {'KL(pi|m)':>9s} {'tau log Z':>10s} {'identity':>9s} {'vs best random':>14s}"
          f" {'E_pi[a]':>9s} {'P(inadm.)':>9s} {'TV(pi,m)':>9s}")
    for r in tau_sweep(m):
        print(f"{r['tau']:8.0f} {r['E_h']:8.1f} {r['kl']:9.4f} {r['tau_log_z']:10.2f} {r['identity_residual']:9.1e}"
              f" {r['gap_to_best_random']:14.4f} {r['mean_size']:9,.0f} {r['p_inadmissible']:9.1f} {r['tv_to_m']:9.3f}")
    leaky = np.where(GRID == 500_000.0, 0.01, 0.0) + 0.99 * m
    print(f"A policy with 1% mass on 500,000 (outside supp m): KL = {kl(leaky, m)},"
          f" regularised value = {regularised_value(leaky, score(GRID), m, 50.0)}")
    a, status = sample_and_verify(m)
    print(f"One draw from pi* at tau=50: BUY AAPL {a:,.0f} -> shield {status}")


if __name__ == "__main__":
    main()
