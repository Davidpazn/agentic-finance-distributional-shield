"""Chapter 5, Reflexivity Correction: When the Exogeneity Hypothesis Fails: Proposition (Finite-horizon reflexive amplification bound).

Evaluates the bound as a double sum, a weighted sum and in closed form, then follows the Risk
interpretation paragraph: an estimated amplification modulus becomes a control signal that sets
notional authority and the autonomy horizon. Notice that the same BUY executes in a calm regime and is
rejected in a crowded one, and that a squeeze or a missing estimate never trades autonomously. Extension: the
estimator, its upper confidence bound and the authority rule are one reading of that paragraph.
Run: python -m chapters.ch05_stochastic_control.ex06_reflexivity_gate
"""
from __future__ import annotations

from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel

from agentic_spine import DistributionalRiskShield, ProposedAction, RiskPolicy, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

SEED = 20260131

# Bound constants and the gate's operating choices: C and L_V of the Proposition, the per-step error
# injected per dollar of authority, the accumulated-distortion budget over the review horizon, the
# modulus above which a human must approve, and the closed-loop order-flow simulation. Illustrative, not from the text.
C_MODEL, L_V, EPS_PER_DOLLAR = 1.0, 1.0, 1e-4
BUDGET, T_REVIEW, T_MAX = 5_000.0, 20, 250
RHO_HUMAN, Z_UCB, MIN_OBS = 1.10, 1.645, 30
WINDOW, FLOW_SD = 120, 1.0
REGIMES = {"calm": 0.60, "crowded": 1.02, "squeeze": 1.15}


def delta_double_sum(rho_amp: float, T: int, eps: float) -> float:
    """Delta_T <= C L_V eps sum_{t=1}^T sum_{j=0}^{t-1} rho^j, as first printed."""
    return C_MODEL * L_V * eps * sum(rho_amp**j for t in range(1, T + 1) for j in range(t))


def delta_weighted_sum(rho_amp: float, T: int, eps: float) -> float:
    """The equivalent form C L_V eps sum_{j=0}^{T-1} (T - j) rho^j."""
    return C_MODEL * L_V * eps * sum((T - j) * rho_amp**j for j in range(T))


def delta_closed_form(rho_amp: float, T: int, eps: float) -> float:
    """The printed closed form; exact, but it cancels catastrophically for rho near 1, so the gate does not use it."""
    if rho_amp == 1.0:
        return C_MODEL * L_V * eps * T * (T + 1) / 2
    return C_MODEL * L_V * eps * (T - (T + 1) * rho_amp + rho_amp ** (T + 1)) / (1 - rho_amp) ** 2


def delta_by_recursion(rho_amp: float, T: int, eps: float) -> float:
    """Iterate D_{t+1} = rho D_t + C eps from D_0 = 0 and accumulate L_V D_t: the proof's worst case."""
    D, total = 0.0, 0.0
    for _ in range(T):
        D = rho_amp * D + C_MODEL * eps
        total += L_V * D
    return total


def simulate_flow(rho_amp: float, n: int = WINDOW, seed: int = SEED) -> np.ndarray:
    """Closed-loop order-flow imbalance f_{t+1} = rho f_t + noise; its W1 Lipschitz modulus is rho."""
    noise = np.random.default_rng(seed).standard_normal(n) * FLOW_SD
    f = np.zeros(n + 1)
    for t in range(n):
        f[t + 1] = rho_amp * f[t] + noise[t]
    return f


def estimate_rho(f: np.ndarray) -> tuple[float, float]:
    """OLS estimate of rho and its standard error; raises on data that cannot support an estimate."""
    f = np.asarray(f, dtype=float)
    if len(f) < MIN_OBS or not np.all(np.isfinite(f)):
        raise ValueError(f"need {MIN_OBS} finite observations, got {int(np.sum(np.isfinite(f)))}")
    x, y = f[:-1], f[1:]
    sxx = float(x @ x)
    if sxx <= 0:
        raise ValueError("no variation in the flow series")
    rho_hat = float(x @ y) / sxx
    resid = y - rho_hat * x
    return rho_hat, float(np.sqrt(resid @ resid / (len(x) - 1) / sxx))


class AutonomyDecision(BaseModel):
    """The gate's verdict: the shield's status under the tightened policy, or escalate/reject."""

    model_config = {"extra": "forbid"}

    status: Literal["allow", "escalate", "reject"]
    reason: str
    rho_hat: Optional[float] = None
    rho_ucb: Optional[float] = None
    notional_authority: Optional[float] = None
    horizon_for_trade: Optional[int] = None


def autonomy_gate(flow: np.ndarray, proposal: ProposedAction, policy: RiskPolicy,
                  n_simulations: int = DEFAULT_N_SIMS) -> AutonomyDecision:
    """rho_ucb sets notional authority over T_REVIEW; rho_ucb >= RHO_HUMAN requires a human; failures reject."""
    try:
        rho_hat, se = estimate_rho(flow)
        rho_ucb = rho_hat + Z_UCB * se  # act on the pessimistic end of the estimate
        authority = min(policy.desk_risk_limit, BUDGET / delta_weighted_sum(rho_ucb, T_REVIEW, EPS_PER_DOLLAR))
        horizon = max((T for T in range(1, T_MAX + 1)
                       if delta_weighted_sum(rho_ucb, T, EPS_PER_DOLLAR * proposal.notional_value) <= BUDGET), default=0)
        fields = {"rho_hat": rho_hat, "rho_ucb": rho_ucb, "notional_authority": authority, "horizon_for_trade": horizon}
        if rho_ucb >= RHO_HUMAN:
            return AutonomyDecision(status="escalate", reason=f"rho_ucb {rho_ucb:.3f} >= {RHO_HUMAN}: human approval",
                                    **fields)
        tightened = policy.model_copy(update={"desk_risk_limit": authority})
        verdict = DistributionalRiskShield(tightened, n_simulations=n_simulations, random_seed=DEFAULT_SEED).evaluate(
            proposal, make_base_portfolio())
        return AutonomyDecision(status=verdict.status, reason=verdict.reason, **fields)
    except Exception as err:  # fail closed: no estimate, no authority
        return AutonomyDecision(status="reject", reason=f"failed closed on {type(err).__name__}: {err}")


def regime_decisions(notional: float = 300_000.0, n_simulations: int = DEFAULT_N_SIMS) -> dict[str, AutonomyDecision]:
    """The same BUY AAPL under each simulated regime, plus a window too short to estimate rho."""
    proposal = ProposedAction(symbol="AAPL", side="BUY", notional_value=notional, rationale="rebalance")
    flows = {name: simulate_flow(rho) for name, rho in REGIMES.items()}
    flows["no data"] = simulate_flow(0.6, n=5)
    return {name: autonomy_gate(f, proposal, core_policy(), n_simulations) for name, f in flows.items()}


def main() -> None:
    """Print the bound in its four forms and the gate's decision per regime."""
    print("Delta_T / (C L_V eps): double sum = weighted sum = closed form = recursion")
    for rho_amp in (0.5, 0.9, 1.0, 1.1):
        cells = [f"T={T}: {delta_closed_form(rho_amp, T, 1.0):10,.1f}" for T in (10, 20, 40)]
        same = all(np.isclose(f(rho_amp, 40, 1.0), delta_closed_form(rho_amp, 40, 1.0))
                   for f in (delta_double_sum, delta_weighted_sum, delta_by_recursion))
        print(f"  rho={rho_amp:3.1f}  " + "  ".join(cells) + f"  forms agree: {same}")
    print(f"\nGate: budget ${BUDGET:,.0f} over {T_REVIEW} steps, BUY AAPL 300,000, desk limit $1,000,000")
    for name, d in regime_decisions().items():
        if d.rho_hat is None:
            print(f"  {name:8s} -> {d.status:8s} {d.reason}")
            continue
        print(f"  {name:8s} rho_hat={d.rho_hat:.3f} ucb={d.rho_ucb:.3f} authority=${d.notional_authority:9,.0f}"
              f" horizon for this trade={d.horizon_for_trade:3d} -> {d.status:8s} {d.reason[:52]}")


if __name__ == "__main__":
    main()
