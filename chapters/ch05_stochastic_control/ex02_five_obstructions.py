"""Chapter 5, Why Prediction Alone Fails: Five Mathematical Obstructions: the five obstruction Propositions.

One small computation per proposition: the action moves the predicted price, equal means imply
different actions, today's trade shrinks tomorrow's admissible set, greedy use of a perfect one-step
forecast loses to Bellman, and deployed capital changes the drift the predictor was trained on.
Extension: Obstruction 3 finds the edge of the admissible set by bisection over the shield's evaluate().
Run: python -m chapters.ch05_stochastic_control.ex02_five_obstructions
"""
from __future__ import annotations

from typing import Any

import numpy as np

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

SEED = 20260131

# Obstruction 1: dS = b(S,u) dt + sigma dW with b(S,u) = eta * u ($ per period per k-shares/period).
# Obstruction 2: J(a) = a E[X] - a^2 (gamma + lambda Var X) / 2. Obstruction 4: liquidation costs.
# Obstruction 5: drift b(u_bar) = alpha_hist - psi (u_bar - u_hist), u_bar in $bn. Illustrative, not from the text.
ETA_IMPACT, SIGMA_PRICE, DT = 0.02, 0.5, 1.0
GAMMA_MV, LAMBDA_MV = 2e-9, 1e-5
ETA_TEMP, LAMBDA_HOLD, Q0, HORIZON = 1.0, 0.1, 10, 5
ALPHA_HIST, SIGMA_ANNUAL, PSI, U_HIST = 0.10, 0.10, 0.02, 0.5


def price_depends_on_action(trade_rates: tuple[float, ...] = (-50.0, 0.0, 25.0, 50.0, 100.0),
                            n_paths: int = 200_000, u_bar: float = 0.0) -> list[dict[str, float]]:
    """Proposition (The price depends on the action): a control-free forecast is biased by eta (u - u_bar) dt."""
    rng = np.random.default_rng(SEED)
    history = ETA_IMPACT * u_bar * DT + SIGMA_PRICE * np.sqrt(DT) * rng.standard_normal(n_paths)
    forecast = float(history.mean())  # the control-free predictor, fitted on increments seen while trading at u_bar
    dW = rng.standard_normal(n_paths) * np.sqrt(DT)
    rows = []
    for u in trade_rates:
        realised = float(np.mean(ETA_IMPACT * u * DT + SIGMA_PRICE * dW))
        rows.append({"u": u, "E_dS_mc": realised, "forecast": forecast,
                     "bias_mc": realised - forecast, "bias_theory": ETA_IMPACT * (u - u_bar) * DT})
    return rows


def point_forecasts_are_generically_insufficient(mean: float = 0.001) -> list[dict[str, float]]:
    """Proposition (Point forecasts are generically insufficient) with Example (Mean-preserving spread)."""
    laws = {"N(m, 1%^2)": 0.01**2, "N(m, 3%^2)": 0.03**2}  # same mean; the second is a mean-preserving spread
    a_grid = np.linspace(0.0, 1e6, 200_001)

    def J(a: np.ndarray, var: float) -> np.ndarray:
        return a * mean - 0.5 * a**2 * (GAMMA_MV + LAMBDA_MV * var)

    a_star = {name: float(a_grid[np.argmax(J(a_grid, var))]) for name, var in laws.items()}
    rows = []
    for name, var in laws.items():
        other = next(a for n, a in a_star.items() if n != name)
        regret = float(J(np.array(a_star[name]), var) - J(np.array(other), var))
        rows.append({"law": name, "var": var, "a_star": a_star[name],
                     "a_closed_form": mean / (GAMMA_MV + LAMBDA_MV * var), "regret_other_action": regret})
    return rows


def largest_admissible_buy(shield: DistributionalRiskShield, portfolio: PortfolioState, symbol: str,
                           upper: float, tol: float = 100.0) -> float:
    """Extension: bisection over evaluate() for the edge of A_safe(X_t) along BUY `symbol` (monotone in size assumed)."""
    lo, hi = 0.0, upper
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        try:
            probe = ProposedAction(symbol=symbol, side="BUY", notional_value=mid, rationale="probe")
            ok = shield.evaluate(probe, portfolio).status == "allow"
        except Exception:  # fail closed: an erroring check never widens A_safe
            ok = False
        lo, hi = (mid, hi) if ok else (lo, mid)
    return lo


def constraints_are_endogenous(trade: float = 300_000.0, n_simulations: int = DEFAULT_N_SIMS) -> list[dict[str, Any]]:
    """Proposition (Constraints are endogenous): the same BUY AAPL is admissible at t=0, not at t=1."""
    policy = core_policy()
    shield = DistributionalRiskShield(policy, n_simulations=n_simulations, random_seed=DEFAULT_SEED)
    state = make_base_portfolio()
    rows = []
    for t in (0, 1):
        verdict = shield.evaluate(ProposedAction(symbol="AAPL", side="BUY", notional_value=trade, rationale="u_t"), state)
        rows.append({"t": t, "aapl_exposure": state.current_exposure["AAPL"], "status": verdict.status,
                     "reason": verdict.reason,
                     "headroom": largest_admissible_buy(shield, state, "AAPL", policy.desk_risk_limit)})
        if verdict.status == "allow":  # X_{t+1} depends on u_t
            exposure = dict(state.current_exposure, AAPL=state.current_exposure["AAPL"] + trade)
            state = state.model_copy(update={"current_exposure": exposure})
    return rows


def myopic_optimization_is_generically_suboptimal() -> dict[str, Any]:
    """Proposition (Myopic optimization is generically suboptimal): greedy vs the Bellman equation."""
    def reward(q: int, a: int) -> float:  # r = -(temporary impact + holding risk on the inventory left)
        return -(ETA_TEMP * a**2 + LAMBDA_HOLD * (q - a) ** 2)

    V = np.full((HORIZON + 1, Q0 + 1), -np.inf)
    V[HORIZON, 0] = 0.0  # admissibility: inventory must be zero at the deadline
    policy = np.zeros((HORIZON, Q0 + 1), dtype=int)
    for t in range(HORIZON - 1, -1, -1):
        for q in range(Q0 + 1):
            values = [reward(q, a) + V[t + 1, q - a] for a in range(q + 1)]  # gamma = 1, finite horizon
            policy[t, q], V[t, q] = int(np.argmax(values)), max(values)

    def roll_out(choose) -> tuple[list[int], float]:
        q, schedule, total = Q0, [], 0.0
        for t in range(HORIZON):
            a = q if t == HORIZON - 1 else choose(t, q)
            schedule.append(a)
            total, q = total + reward(q, a), q - a
        return schedule, total

    greedy = roll_out(lambda t, q: max(range(q + 1), key=lambda a: reward(q, a)))
    bellman = roll_out(lambda t, q: int(policy[t, q]))
    return {"greedy_schedule": greedy[0], "greedy_value": greedy[1],
            "bellman_schedule": bellman[0], "bellman_value": bellman[1], "V0": float(V[0, Q0])}


def data_generating_process_is_an_equilibrium_object(own_capital: tuple[float, ...] = (0.0, 0.5, 1.5, 3.0, 5.5),
                                                     years: int = 100) -> list[dict[str, float]]:
    """Proposition (The data-generating process is an equilibrium object) and its Example: Sharpe decays with capital."""
    z = np.random.default_rng(SEED).standard_normal(252 * years)
    rows = []
    for c in own_capital:
        u_bar = U_HIST + c  # aggregate (1/N) sum_i u^i moves when the agent deploys capacity
        drift = ALPHA_HIST - PSI * (u_bar - U_HIST)
        daily = drift / 252 + SIGMA_ANNUAL / np.sqrt(252) * z
        rows.append({"own_capital_bn": c, "u_bar_bn": u_bar, "sharpe_predicted": ALPHA_HIST / SIGMA_ANNUAL,
                     "sharpe_realised": float(daily.mean() / daily.std(ddof=1) * np.sqrt(252)),
                     "sharpe_theory": drift / SIGMA_ANNUAL, "drift_bias": PSI * (U_HIST - u_bar)})
    return rows


def main() -> None:
    """Print one block per obstruction."""
    print("1  The price depends on the action (control-free forecast learned at u_bar=0)")
    for r in price_depends_on_action():
        print(f"   u={r['u']:6.1f}  E[dS] mc={r['E_dS_mc']:+.3f}  forecast={r['forecast']:+.3f}  "
              f"bias={r['bias_mc']:+.3f}  eta(u-u_bar)dt={r['bias_theory']:+.3f}")
    print("2  Point forecasts are generically insufficient (same E[X]=10bp)")
    for r in point_forecasts_are_generically_insufficient():
        print(f"   {r['law']:18s} a*={r['a_star']:9,.0f}  closed form={r['a_closed_form']:9,.0f}  "
              f"regret of the other law's a*={r['regret_other_action']:6.1f} $")
    print("3  Constraints are endogenous (BUY AAPL 300,000 twice)")
    for r in constraints_are_endogenous():
        print(f"   t={r['t']}  AAPL={r['aapl_exposure']:9,.0f}  admissible BUY up to {r['headroom']:9,.0f}  "
              f"-> {r['status']:6s} {r['reason'][:50]}")
    m = myopic_optimization_is_generically_suboptimal()
    print("4  Myopic optimization is generically suboptimal (sell 10 lots in 5 periods)")
    print(f"   greedy  {m['greedy_schedule']}  value={m['greedy_value']:7.2f}")
    print(f"   Bellman {m['bellman_schedule']}  value={m['bellman_value']:7.2f}  (V_0={m['V0']:.2f})")
    print("5  The data-generating process is an equilibrium object (historical aggregate $0.5bn)")
    for r in data_generating_process_is_an_equilibrium_object():
        print(f"   own ${r['own_capital_bn']:.1f}bn  Sharpe predicted={r['sharpe_predicted']:.2f}  "
              f"realised={r['sharpe_realised']:.2f}  theory={r['sharpe_theory']:.2f}  drift bias={r['drift_bias']:+.3f}")


if __name__ == "__main__":
    main()
