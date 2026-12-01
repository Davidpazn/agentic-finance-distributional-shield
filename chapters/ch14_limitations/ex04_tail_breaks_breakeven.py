"""Chapter 14, The Cost Objection: where the break-even inequality breaks, and the portfolio rule.

Concedes the text's case (p = 0.99 at one-tenth the engineering cost favours the shielded LLM),
then adds the three conditions the text names: heavy-tailed loss given failure, correlated failures
from a shared foundation-model prior, and a regulatory tail (illustrative, not legal advice). The loss
model, and holding p fixed while the tail moves, are an extension: the text says the conditions
degrade p. The portfolio rule then routes tasks, failing closed when a profile is incomplete.
Run: python -m chapters.ch14_limitations.ex04_tail_breaks_breakeven
"""
from __future__ import annotations

from typing import Literal, Optional, Union

import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy.stats import norm

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_SEED

P_SUCCESS = 0.99  # from the text
STO_COST_RATIO = 0.10  # from the text: one-tenth the engineering cost of a deterministic rewrite
EPS = 1.0 - P_SUCCESS
# illustrative, not from the text: costs over a one-year horizon, capital quantile, workflow scale,
# the erroneous position a failure leaves behind (fixed size, or Pareto with the same mean), and the
# regulatory tail
C_DET = 500_000.0
C_AUDIT = 40_000.0
COST_OF_CAPITAL = 0.10
QUANTILE = 0.995
N_AGENTS, N_STEPS = 5, 400
ERROR_TRADE = ProposedAction(symbol="TSLA", side="BUY", notional_value=200_000.0, rationale="erroneous fill")
SIZE_INDEX = 1.5
Q_REG, FINE_SCALE, FINE_INDEX = 0.02, 100_000.0, 1.5
YEARS, MARKET_SIMS = 20_000, 50_000
SEED_REPLICATES = 60  # independent re-simulations of each row

Route = Literal["stochastic", "deterministic_authority", "budgeted_stochastic", "reject"]


def market_loss_per_dollar() -> np.ndarray:
    """One-day loss per dollar of the erroneous position, from the shield's own simulator."""
    portfolio = make_base_portfolio()
    flat = portfolio.model_copy(update={"current_exposure": {s: 0.0 for s in portfolio.symbols}})
    shield = DistributionalRiskShield(core_policy(), n_simulations=MARKET_SIMS, random_seed=DEFAULT_SEED)
    return np.maximum(shield.simulate_losses_for_plot(ERROR_TRADE, flat), 0.0) / ERROR_TRADE.notional_value


def pareto(rng: np.random.Generator, mean: float, index: float, size: int) -> np.ndarray:
    """Classical Pareto draws with tail index `index` and the given mean."""
    return mean * (index - 1.0) / index * (1.0 + rng.pareto(index, size))


def annual_losses(unit_loss: np.ndarray, heavy_sizes: bool, shared_prior: bool, regulatory: bool,
                  seed: Union[int, list[int]] = DEFAULT_SEED) -> np.ndarray:
    """Simulated yearly loss with the same per-action failure probability EPS in every scenario."""
    rng = np.random.default_rng(seed)
    # A shared prior is one common shock per step: every agent fails on the same draw (a single eps event).
    events = rng.binomial(N_STEPS if shared_prior else N_AGENTS * N_STEPS, EPS, size=YEARS)
    per_event = N_AGENTS if shared_prior else 1
    n = int(events.sum())
    sizes = pareto(rng, ERROR_TRADE.notional_value, SIZE_INDEX, n) if heavy_sizes else ERROR_TRADE.notional_value
    weights = per_event * sizes * rng.choice(unit_loss, n)
    losses = np.bincount(np.repeat(np.arange(YEARS), events), weights=weights, minlength=YEARS)
    if regulatory:
        fines = rng.binomial(per_event * events, Q_REG)
        amounts = pareto(rng, FINE_SCALE * FINE_INDEX / (FINE_INDEX - 1.0), FINE_INDEX, int(fines.sum()))
        losses = losses + np.bincount(np.repeat(np.arange(YEARS), fines), weights=amounts, minlength=YEARS)
    return losses


def expected_loss(unit_loss: np.ndarray, regulatory: bool) -> float:
    """Closed-form E[L] = n eps (E[size] E[unit loss] + q_reg E[fine]), the same with heavy sizes or a shared prior."""
    fine = Q_REG * FINE_SCALE * FINE_INDEX / (FINE_INDEX - 1.0) if regulatory else 0.0  # E[fine] per failing action
    return N_AGENTS * N_STEPS * EPS * (ERROR_TRADE.notional_value * float(unit_loss.mean()) + fine)


def delta_c(losses: np.ndarray, gaussian: bool) -> tuple[float, float, float]:
    """(E[L], q(L), Delta C = C_audit + C_hedge + C_legal) with C_hedge on unexpected loss at QUANTILE."""
    mean, q = float(losses.mean()), float(np.quantile(losses, QUANTILE))
    # gaussian=True is the z sigma form of the hedging-cost equation; False uses the simulated quantile.
    unexpected = norm.ppf(QUANTILE) * float(losses.std(ddof=1)) if gaussian else q - mean
    return mean, q, C_AUDIT + COST_OF_CAPITAL * max(unexpected, 0.0) + mean


def verdict(mean: float, se: float, positive: int, replicates: int) -> str:
    """The break-even sign: fixed if every re-simulation agrees, else read from the mean at two standard errors."""
    if positive == replicates:
        return "stochastic"
    if positive == 0:
        return "deterministic"
    if mean - 2.0 * se > 0:
        return "stochastic on average"
    return "deterministic on average" if mean + 2.0 * se < 0 else "not distinguishable"


def breakeven_table(seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """The text's p = 0.99 case, then each tail condition added in turn."""
    unit_loss = market_loss_per_dollar()
    scenarios = [
        ("point estimate of p (naive)", False, False, False, True),
        ("+ heavy-tailed severity", True, False, False, False),
        ("+ correlated failures", True, True, False, False),
        ("+ regulatory tail", True, True, True, False)]
    rows = []
    for name, heavy, shared, regulatory, gaussian in scenarios:
        losses = annual_losses(unit_loss, heavy, shared, regulatory, seed)
        mean, q, dc = delta_c(losses, gaussian)
        replicate_dc = [delta_c(annual_losses(unit_loss, heavy, shared, regulatory, [seed, r]), gaussian)[2]
                        for r in range(1, SEED_REPLICATES + 1)]
        margins = C_DET - (STO_COST_RATIO * C_DET + np.array(replicate_dc))
        m_mean, m_se = float(margins.mean()), float(margins.std(ddof=1) / np.sqrt(SEED_REPLICATES))
        positive = int((margins > 0).sum())
        rows.append((name, mean, q, dc, C_DET - (STO_COST_RATIO * C_DET + dc), m_mean, m_se, positive,
                     verdict(m_mean, m_se, positive, SEED_REPLICATES)))
    columns = ["scenario", "E[L]", f"q{QUANTILE:g}(L)", "Delta C", "margin", f"mean of {SEED_REPLICATES}", "s.e.",
               f"> 0 in {SEED_REPLICATES}", "verdict"]
    return pd.DataFrame(rows, columns=columns)


def joint_failure(shared_prior: bool, steps: int = 1_000_000, seed: int = DEFAULT_SEED) -> float:
    """Simulated probability that two agents fail on the same step: eps^2 independent, eps shared."""
    rng = np.random.default_rng(seed)
    if shared_prior:
        return float(np.mean(rng.random(steps) < EPS))
    return float(np.mean((rng.random(steps) < EPS) & (rng.random(steps) < EPS)))


class TaskProfile(BaseModel):
    """The attributes the portfolio rule reads; None means unknown."""

    model_config = {"extra": "forbid"}

    name: str
    reversible: Optional[bool] = None
    large_notional: Optional[bool] = None
    regulated: Optional[bool] = None
    customer_facing: Optional[bool] = None
    correlated_failures: Optional[bool] = None
    failures_observable: Optional[bool] = None
    substitute_disproportionate: Optional[bool] = None
    autonomy_budget_id: Optional[str] = None
    residual_risk_owner: Optional[str] = None


def route(task: TaskProfile) -> tuple[Route, str]:
    """The portfolio rule, with the middle band gated on an autonomy budget and a residual-risk owner."""
    try:
        flags = task.model_dump(exclude={"name", "autonomy_budget_id", "residual_risk_owner"})
        missing = sorted(k for k, v in flags.items() if v is None)
        if missing:
            return "reject", f"incomplete profile: {', '.join(missing)}"
        poles = {"irreversible": not task.reversible, "large_notional": task.large_notional,
                 "regulated": task.regulated, "customer_facing": task.customer_facing,
                 "correlated_failures": task.correlated_failures}
        if any(poles.values()):
            return "deterministic_authority", ", ".join(k for k, v in poles.items() if v)
        if task.failures_observable and task.substitute_disproportionate:
            return "stochastic", "reversible, bounded, observable, costly to hard-code"
        if (task.autonomy_budget_id or "").strip() and (task.residual_risk_owner or "").strip():
            return "budgeted_stochastic", f"budget {task.autonomy_budget_id}, owner {task.residual_risk_owner}"
        return "reject", "middle band without an autonomy budget and a residual-risk owner"
    except Exception as error:
        return "reject", f"failed closed on {type(error).__name__}: {error}"


# illustrative, not from the text: a stochastic-pole baseline and tasks across both poles and the middle band
BASELINE_FLAGS = dict(reversible=True, large_notional=False, regulated=False, customer_facing=False,
                      correlated_failures=False, failures_observable=True, substitute_disproportionate=True)
TASKS: list[TaskProfile] = [
    TaskProfile(name="internal research summary", **BASELINE_FLAGS),
    TaskProfile(name="client order submission", **{**BASELINE_FLAGS, "reversible": False, "customer_facing": True}),
    TaskProfile(name="break triage, 5 agents one model", **{**BASELINE_FLAGS, "correlated_failures": True}),
    TaskProfile(name="collateral dispute first reply", **{**BASELINE_FLAGS, "failures_observable": False},
                autonomy_budget_id="ab-07", residual_risk_owner="risk-owner-03"),
    TaskProfile(name="same, no residual-risk owner", **{**BASELINE_FLAGS, "failures_observable": False},
                autonomy_budget_id="ab-07"),
    TaskProfile(name="profile missing regulated flag", **{**BASELINE_FLAGS, "regulated": None}),
]


def main() -> None:
    """Print the text's ratios, the break-even table and the routed tasks."""
    print(f"Cost objection | p = {P_SUCCESS} and C_sto = {STO_COST_RATIO:g} C_det from the text; "
          f"C_det = {C_DET:,.0f}, {N_AGENTS} agents x {N_STEPS} actions/yr (illustrative)")
    print(f"E[loss | failure] / E[loss per action] = 1/(1-p) = {1 / EPS:.0f}x")
    print(f"P(two agents fail together): independent eps^2 = {EPS ** 2:.4f} (simulated "
          f"{joint_failure(False):.4f}); shared prior eps = {EPS:.4f} (simulated {joint_failure(True):.4f})\n")
    table = breakeven_table()
    print(table.to_string(index=False, float_format=lambda x: f"{x:,.0f}"))
    unit_loss = market_loss_per_dollar()
    print(f"E[L] in closed form: {expected_loss(unit_loss, False):,.0f} in the first three rows (same p), "
          f"{expected_loss(unit_loss, True):,.0f} in the last; one run's E[L] scatters around these, widely in the "
          f"Pareto rows (index {SIZE_INDEX:g}: infinite variance).")
    last, negative = table.iloc[-1], SEED_REPLICATES - int(table.iloc[-1][f"> 0 in {SEED_REPLICATES}"])
    print(f"Stable result: Delta C with all three conditions / naive Delta C = "
          f"{table['Delta C'].iloc[-1] / table['Delta C'].iloc[0]:.1f}x at the same p.")
    print(f"Last row: mean margin {last[f'mean of {SEED_REPLICATES}']:,.0f} (s.e. {last['s.e.']:,.0f}) over "
          f"{SEED_REPLICATES} re-simulations, {last['verdict']}; {negative} of {SEED_REPLICATES} single "
          f"{YEARS:,}-year runs were negative, so one run of this length cannot fix its sign.")
    print("\nPortfolio rule:")
    for task in TASKS:
        decision, reason = route(task)
        print(f"  {task.name:<34} {decision:<24} {reason}")


if __name__ == "__main__":
    main()
