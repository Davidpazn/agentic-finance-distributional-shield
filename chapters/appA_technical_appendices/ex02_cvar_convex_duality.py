"""Appendix A, Convex Analysis: Definition (Convex function and subgradient) and Theorem (Fenchel duality).

On the shield's own Monte Carlo losses, the Rockafellar-Uryasev function from the benchmark
formulas table is minimised at VaR95, its minimum is the shield's CVaR95 (exactly so when
n(1 - alpha) is an integer and no loss ties the quantile), and zero is a subgradient there. The dual
LP, the standard Lagrange dual of the printed formula (an extension: the text prints only the formula
and the general duality statement), returns the same value with VaR as the multiplier on E[Z] = 1, so
CVaR is a worst-case change of measure (see ex01).
Run: python -m chapters.appA_technical_appendices.ex02_cvar_convex_duality
"""
from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from scipy.optimize import linprog

from agentic_spine import DistributionalRiskReport, DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, build_packet

ALPHA = 0.95  # the shield's VaR95 / CVaR95 level
CASE_ID = "safe-aapl-buy"  # first case of the execution-spine packet
# illustrative, not from the text: the dual LP's cost grows superlinearly in the scenario count
N_DUAL = 5_000
SUBGRADIENT_LEVELS = (0.90, 0.99)  # interpolated quantiles, away from the minimiser


class PrimalSolution(BaseModel):
    """Minimum of F_alpha over the empirical law and the interval of minimisers."""

    model_config = {"extra": "forbid"}

    zeta_lower: float
    zeta_upper: float
    value: float


class DualSolution(BaseModel):
    """Solution of max E_P[L Z] over densities 0 <= Z <= 1/(1-alpha) with E_P[Z] = 1."""

    model_config = {"extra": "forbid"}

    value: float
    multiplier: float
    z_min: float
    z_max: float
    z_mean: float
    share_at_cap: float
    share_at_zero: float


def _validated(losses: np.ndarray, alpha: float) -> np.ndarray:
    """Fail closed: no risk number is computed from empty or non-finite losses."""
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}.")
    values = np.asarray(losses, dtype=float)
    if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("Losses must be a non-empty one-dimensional array of finite numbers.")
    return values


def spine_proposal(case_id: str = CASE_ID) -> ProposedAction:
    """The typed proposal for one case of the execution-spine packet."""
    return ProposedAction(**next(case.raw for case in build_packet() if case.case_id == case_id))


def shield_losses(
    proposal: ProposedAction, n_simulations: int = DEFAULT_N_SIMS, seed: int = DEFAULT_SEED
) -> tuple[np.ndarray, DistributionalRiskReport]:
    """Post-trade losses and the shield's own report, drawn from one seed so they match."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=n_simulations, random_seed=seed)
    portfolio = make_base_portfolio()
    decision = shield.evaluate(proposal, portfolio)
    if decision.distributional_report is None:
        raise ValueError(f"The shield stopped before the distributional step: {decision.reason}")
    return shield.simulate_losses_for_plot(proposal, portfolio), decision.distributional_report


def rockafellar_uryasev(zeta: float, losses: np.ndarray, alpha: float = ALPHA) -> float:
    """F_alpha(zeta) = zeta + E[(L - zeta)^+] / (1 - alpha)."""
    values = _validated(losses, alpha)
    return float(zeta + np.maximum(values - zeta, 0.0).mean() / (1.0 - alpha))


def ru_minimum(losses: np.ndarray, alpha: float = ALPHA) -> PrimalSolution:
    """Exact minimum: F_alpha is piecewise linear with kinks at the losses, so evaluate every kink."""
    ordered = np.sort(_validated(losses, alpha))
    n = ordered.size
    strictly_above = np.append(np.cumsum(ordered[::-1])[::-1][1:], 0.0)  # sum of L_(i) for i > j
    excess = strictly_above - (n - 1 - np.arange(n)) * ordered
    f_at_kinks = ordered + excess / (n * (1.0 - alpha))
    value = float(f_at_kinks.min())
    minimisers = ordered[np.isclose(f_at_kinks, value, rtol=1e-10, atol=0.0)]
    return PrimalSolution(zeta_lower=float(minimisers.min()), zeta_upper=float(minimisers.max()), value=value)


def subdifferential(zeta: float, losses: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    """[1 - P(L >= zeta)/(1-alpha), 1 - P(L > zeta)/(1-alpha)], every g with F(y) >= F(zeta) + g(y - zeta)."""
    values = _validated(losses, alpha)
    left = 1.0 - float(np.mean(values >= zeta)) / (1.0 - alpha)
    right = 1.0 - float(np.mean(values > zeta)) / (1.0 - alpha)
    return left, right


def cvar_dual(losses: np.ndarray, alpha: float = ALPHA) -> DualSolution:
    """Solve the dual LP; Z* is a Radon-Nikodym density dQ/dP and its value is E_Q[L]."""
    values = _validated(losses, alpha)
    n = values.size
    cap = 1.0 / (1.0 - alpha)
    result = linprog(c=-values / n, A_eq=np.full((1, n), 1.0 / n), b_eq=[1.0], bounds=(0.0, cap), method="highs")
    if result.status != 0:
        raise RuntimeError(f"Dual LP failed closed: {result.message}")
    z = result.x
    return DualSolution(
        value=-float(result.fun),
        # HiGHS reports d(min objective)/d(b_eq); the maximisation flips the sign.
        multiplier=-float(result.eqlin.marginals[0]),
        z_min=float(z.min()),
        z_max=float(z.max()),
        z_mean=float(z.mean()),
        share_at_cap=float(np.mean(np.isclose(z, cap))),
        share_at_zero=float(np.mean(np.isclose(z, 0.0))),
    )


def main() -> None:
    proposal = spine_proposal()
    losses, report = shield_losses(proposal)
    primal = ru_minimum(losses)
    print(f"Case {CASE_ID}: {proposal.side} {proposal.symbol} ${proposal.notional_value:,.0f} | "
          f"alpha={ALPHA} | {DEFAULT_N_SIMS:,} scenarios, seed {DEFAULT_SEED}")
    print()
    print("Primal: Rockafellar-Uryasev on the shield's losses")
    print(f"  shield VaR95         {report.var_95:>12,.2f}")
    print(f"  argmin F_alpha       [{primal.zeta_lower:,.2f}, {primal.zeta_upper:,.2f}]")
    print(f"  shield CVaR95        {report.cvar_95:>12,.2f}")
    print(f"  min F_alpha          {primal.value:>12,.2f}")
    print()
    print(f"  {'zeta':<30} {'left slope':>10} {'right slope':>11}")
    points = [(f"q{SUBGRADIENT_LEVELS[0]:.2f}", float(np.quantile(losses, SUBGRADIENT_LEVELS[0]))),
              ("kink: argmin lower end", primal.zeta_lower),  # an order statistic, where the slope jumps
              (f"q{SUBGRADIENT_LEVELS[1]:.2f}", float(np.quantile(losses, SUBGRADIENT_LEVELS[1])))]
    for label, zeta in points:
        left, right = subdifferential(zeta, losses)
        print(f"  {f'{label} {zeta:,.0f}':<30} {left:>10.4f} {right:>11.4f}")
    print()
    small, _ = shield_losses(proposal, n_simulations=N_DUAL)
    small_primal = ru_minimum(small)
    dual = cvar_dual(small)
    print(f"Dual LP on {N_DUAL:,} scenarios (same seed)")
    print(f"  primal min F_alpha   {small_primal.value:>12,.2f}")
    print(f"  dual max E_P[L Z]    {dual.value:>12,.2f}   gap {small_primal.value - dual.value:.2e}")
    print(f"  multiplier on E[Z]=1 {dual.multiplier:>12,.2f}   argmin [{small_primal.zeta_lower:,.2f}, "
          f"{small_primal.zeta_upper:,.2f}]")
    print(f"  Z* = {dual.z_max:.0f} on {dual.share_at_cap:.2%} of scenarios, 0 on {dual.share_at_zero:.2%}; "
          f"E_P[Z*] = {dual.z_mean:.6f}")


if __name__ == "__main__":
    main()
