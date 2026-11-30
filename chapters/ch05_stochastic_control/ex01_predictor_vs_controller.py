"""Chapter 5, Predictors, Controllers, and Financial Agents: Definition (Predictor) and Definition (Controller).

A predictor f_t maps history to a forecast law; a controller kappa_t maps that belief to a sized,
typed action or to reject/escalate, inside the shield. Notice that two laws with the same mean get
different sizes, and that "BUY AAPL" on its own is not an action at all. Extension: the controller clips its size
to the desk and concentration limits before the shield sees it.
Run: python -m chapters.ch05_stochastic_control.ex01_predictor_vs_controller
"""
from __future__ import annotations

from typing import Any, Literal, Mapping, Optional

import numpy as np
from pydantic import BaseModel, Field, ValidationError

from agentic_spine import (
    DistributionalRiskShield,
    PortfolioState,
    ProposedAction,
    RiskPolicy,
    core_policy,
    make_base_portfolio,
)
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, policy_version, state_hash

from ._audit import content_hash

# Mean-variance controller of Example (Mean-preserving spread): J(a) = a E[X] - a^2 (gamma + lambda Var X) / 2,
# with a in dollars of notional and X the next-day return. Illustrative, not from the text.
GAMMA_MV = 2e-9
LAMBDA_MV = 1e-5
HISTORY_DAYS = 250
HISTORY_SEED = 7


class ForecastLaw(BaseModel):
    """The forecast object Y_hat_t of Definition (Predictor): a law summarised by mean and variance."""

    model_config = {"extra": "forbid"}

    symbol: str
    mean: float = Field(allow_inf_nan=False)
    variance: float = Field(gt=0.0, allow_inf_nan=False)


class ControllerDecision(BaseModel):
    """One output of kappa_t: an action routed through the shield, or a fail-closed reject."""

    model_config = {"extra": "forbid"}

    status: Literal["allow", "escalate", "reject"]
    a_star: Optional[float] = None
    proposal: Optional[ProposedAction] = None
    reason: str
    rules: list[str] = Field(default_factory=list)


def synthetic_history(mean: float, sd: float, n: int = HISTORY_DAYS) -> np.ndarray:
    """Daily returns standardised so the sample mean and sd are exactly `mean` and `sd`."""
    z = np.random.default_rng(HISTORY_SEED).standard_normal(n)
    return mean + sd * (z - z.mean()) / z.std(ddof=1)


def predictor(symbol: str, history: np.ndarray) -> dict[str, Any]:
    """f_t: H_t -> Y. Returns a raw forecast; it does not say how to act on it."""
    if len(history) < 2:
        raise ValueError(f"need at least 2 observations, got {len(history)}")
    return {"symbol": symbol, "mean": float(np.mean(history)), "variance": float(np.var(history, ddof=1))}


def predictor_signal_as_order(symbol: str, side: str) -> list[str]:
    """Try to execute a bare directional signal; return the fields that make it non-executable."""
    try:
        ProposedAction(symbol=symbol, side=side)
    except ValidationError as err:
        return sorted(str(e["loc"][0]) for e in err.errors())
    return []


def feasible_interval(symbol: str, portfolio: PortfolioState, policy: RiskPolicy) -> tuple[float, float]:
    """Signed trade range allowed by the desk, concentration and long-only limits."""
    exposure = portfolio.current_exposure.get(symbol, 0.0)
    cap = policy.max_symbol_weight * portfolio.current_value
    lo = max(-policy.desk_risk_limit, -cap - exposure, -exposure if policy.long_only else -np.inf)
    hi = min(policy.desk_risk_limit, cap - exposure)
    return lo, hi


def failed_closed(err: Exception) -> ControllerDecision:
    """A reject that records the exception type and, for a contract violation, the offending fields."""
    if isinstance(err, ValidationError):
        detail = "invalid " + ", ".join(sorted(str(e["loc"][0]) for e in err.errors() if e["loc"]))
    else:
        detail = str(err)
    return ControllerDecision(status="reject", reason=f"failed closed on {type(err).__name__}: {detail}")


def controller(raw_belief: Mapping[str, Any], portfolio: PortfolioState, policy: RiskPolicy,
               shield: DistributionalRiskShield) -> ControllerDecision:
    """kappa_t: B_t => A_t U {reject, escalate}; sizes, respects feasibility, defers to the shield."""
    try:
        law = ForecastLaw(**raw_belief)
        a_star = law.mean / (GAMMA_MV + LAMBDA_MV * law.variance)
        lo, hi = feasible_interval(law.symbol, portfolio, policy)
        a = float(np.clip(a_star, lo, hi))
        proposal = ProposedAction(
            symbol=law.symbol, side="BUY" if a >= 0 else "SELL", notional_value=abs(a),
            rationale=f"kappa: a*={a_star:,.0f} clipped to [{lo:,.0f}, {hi:,.0f}]",
        )
        verdict = shield.evaluate(proposal, portfolio)
        return ControllerDecision(status=verdict.status, a_star=a_star, proposal=proposal,
                                  reason=verdict.reason, rules=verdict.deterministic_rules)
    except Exception as err:  # fail closed: any malformed belief or failing check rejects
        return failed_closed(err)


def decide(symbol: str, history: np.ndarray, portfolio: PortfolioState, policy: RiskPolicy,
           shield: DistributionalRiskShield) -> ControllerDecision:
    """Predictor then controller; a predictor failure is a missing input, so it rejects."""
    try:
        raw = predictor(symbol, history)
    except Exception as err:
        return failed_closed(err)
    return controller(raw, portfolio, policy, shield)


def audit_row(case: str, decision: ControllerDecision, portfolio: PortfolioState, policy: RiskPolicy) -> dict[str, Any]:
    """A replayable record whose id is the hash of its content."""
    row = {
        "case": case,
        "status": decision.status,
        "a_star": None if decision.a_star is None else round(decision.a_star, 2),
        "proposal": decision.proposal.model_dump(mode="json") if decision.proposal else None,
        "reason": decision.reason,
        "rules": decision.rules,
        "state_hash": state_hash(portfolio),
        "policy_version": policy_version(policy),
    }
    return {"row_id": content_hash(row)[:16], **row}


def run_scenarios(n_simulations: int = DEFAULT_N_SIMS) -> list[dict[str, Any]]:
    """The six belief scenarios of the printed table, as audit rows."""
    portfolio, policy = make_base_portfolio(), core_policy()
    shield = DistributionalRiskShield(policy, n_simulations=n_simulations, random_seed=DEFAULT_SEED)
    # (case, symbol, history) chosen to show sizing, a feasibility clip, a shield reject and two fail-closed paths.
    cases = [
        ("calm: E[X]=10bp, sd=1%", "AAPL", synthetic_history(0.001, 0.01)),
        ("spread: E[X]=10bp, sd=3%", "AAPL", synthetic_history(0.001, 0.03)),
        ("confident: E[X]=20bp, sd=1%", "AAPL", synthetic_history(0.002, 0.01)),
        ("vol under-forecast: TSLA sd=2%", "TSLA", synthetic_history(0.004, 0.02)),
        ("predictor failed: empty history", "AAPL", np.array([])),
    ]
    rows = [audit_row(c, decide(s, h, portfolio, policy, shield), portfolio, policy) for c, s, h in cases]
    nan_belief = {"symbol": "AAPL", "mean": 0.001, "variance": float("nan")}
    rows.append(audit_row("malformed belief: variance=nan", controller(nan_belief, portfolio, policy, shield),
                          portfolio, policy))
    return rows


def main() -> None:
    """Print the bare-signal check and the six controller decisions."""
    missing = predictor_signal_as_order("AAPL", "BUY")
    print(f"Predictor output 'BUY AAPL' as an order -> not an action; missing fields: {', '.join(missing)}\n")
    print(f"{'case':34s} {'a*':>10s} {'order':>18s} {'status':>8s}  reason")
    for row in run_scenarios():
        p = row["proposal"]
        order = f"{p['side']} {p['symbol']} {p['notional_value']:,.0f}" if p else "-"
        a_star = f"{row['a_star']:,.0f}" if row["a_star"] is not None else "-"
        print(f"{row['case']:34s} {a_star:>10s} {order:>18s} {row['status']:>8s}  {row['reason'][:64]}")


if __name__ == "__main__":
    main()
