"""Chapter 7, Coordination Mechanisms for Financial Agents: Hierarchical Coordination.

The orchestrator projects the mean-variance target onto the limit set K_t; every leg then goes
through the shield on the running book, and only allowed legs are split across M venues (per
asset) by equalising marginal cost. K_t is read two ways: projecting the trade onto the
position box can leave positions outside K_t, while Pi_K(q*) - q_{t-1} never does.
Run: python -m chapters.ch07_multi_agent.ex05_hierarchical_coordination
"""
from __future__ import annotations

import numpy as np
from pydantic import BaseModel
from scipy.optimize import minimize

from agentic_spine import DistributionalRiskShield, ProposedAction, build_covariance, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

# Illustrative, not from the text: alpha scale, risk aversion lambda (per dollar), impact
# exponent beta and three venues with impact coefficients eta_m and fees c_m (per dollar).
ALPHA_SEED = 20260131
ALPHA_SCALE = 0.05
LAMBDA = 3.5e-6
BETA = 0.5
ETA = np.array([1.0e-6, 1.5e-6, 3.0e-6])
FEE = np.array([2.0e-4, 1.0e-4, 0.5e-4])


class FillReport(BaseModel):
    """The execution agent's report (u_realized, cost_t) for one leg, with the shield's verdict."""
    model_config = {"extra": "forbid"}
    symbol: str
    u_target: float
    status: str
    reason: str
    u_realized: float
    venue_split: list[float]
    cost: float


def project_box_budget(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, budget: float) -> np.ndarray:
    """Euclidean projection onto {lo <= x <= hi, sum(x) <= budget}: x = clip(y - tau, lo, hi)."""
    if lo.sum() > budget or np.any(lo > hi):
        raise ValueError("the admissible set is empty")  # fail closed: no target rather than a guess
    x = np.clip(y, lo, hi)
    if x.sum() <= budget:
        return x
    tau_lo, tau_hi = 0.0, float(np.max(y - lo))
    for _ in range(200):
        tau = 0.5 * (tau_lo + tau_hi)
        tau_lo, tau_hi = (tau, tau_hi) if np.clip(y - tau, lo, hi).sum() > budget else (tau_lo, tau)
    return np.clip(y - tau_hi, lo, hi)


def desk_inputs() -> dict[str, np.ndarray]:
    """Sigma_t, alpha_t, q_{t-1} and K_t = {0 <= q <= w_max V, |q - q_{t-1}| <= desk limit, sum q <= G V}."""
    portfolio, policy = make_base_portfolio(), core_policy()
    sigma = build_covariance(portfolio.symbols)
    vols = np.sqrt(np.diag(sigma))
    alpha = ALPHA_SCALE * vols * np.random.default_rng(ALPHA_SEED).standard_normal(len(vols))
    value, q_prev = portfolio.current_value, np.array([portfolio.current_exposure[s] for s in portfolio.symbols])
    return {"sigma": sigma, "alpha": alpha, "q_prev": q_prev,
            "lo": np.maximum(0.0, q_prev - policy.desk_risk_limit),
            "hi": np.minimum(policy.max_symbol_weight * value, q_prev + policy.desk_risk_limit),
            "budget": np.array(policy.max_gross_exposure_multiple * value)}


def targets(inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """u_target under both readings of K_t, plus the printed formula on the trade set K_t - q_{t-1}."""
    q_star = np.linalg.solve(inputs["sigma"], inputs["alpha"]) / LAMBDA
    q_prev, lo, hi, budget = inputs["q_prev"], inputs["lo"], inputs["hi"], float(inputs["budget"])
    raw_trade = q_star - q_prev
    return {
        "q_star": q_star,
        "u_trade_on_position_box": project_box_budget(raw_trade, lo, hi, budget),
        "u_position_reading": project_box_budget(q_star, lo, hi, budget) - q_prev,
        "u_trade_set": project_box_budget(raw_trade, lo - q_prev, hi - q_prev, budget - q_prev.sum()),
    }


def violation(q_after: np.ndarray, inputs: dict[str, np.ndarray]) -> float:
    """Largest breach of K_t in dollars (0 when the positions are admissible)."""
    box = np.maximum(inputs["lo"] - q_after, 0) + np.maximum(q_after - inputs["hi"], 0)
    return float(max(box.max(), q_after.sum() - float(inputs["budget"]), 0.0))


def venue_cost(u: np.ndarray) -> float:
    """Objective of the sub-problem: sum_m eta_m |u_m|^(1+beta) + c_m |u_m|."""
    return float(np.sum(ETA * np.abs(u) ** (1 + BETA) + FEE * np.abs(u)))


def split_across_venues(u_target: float) -> np.ndarray:
    """KKT: active venues equalise marginal cost (1+beta) eta_m u_m^beta + c_m = nu."""
    total = abs(u_target)

    def alloc(nu: float) -> np.ndarray:
        return (np.maximum(nu - FEE, 0.0) / ((1 + BETA) * ETA)) ** (1 / BETA)

    nu_lo, nu_hi = float(FEE.min()), float(FEE.max() + (1 + BETA) * ETA.max() * total ** BETA)
    for _ in range(200):
        nu = 0.5 * (nu_lo + nu_hi)
        nu_lo, nu_hi = (nu, nu_hi) if alloc(nu).sum() < total else (nu_lo, nu)
    split = alloc(nu_hi)
    return np.sign(u_target) * split * (total / split.sum() if split.sum() > 0 else 0.0)


def split_numerically(u_target: float) -> np.ndarray:
    """Cross-check with a general-purpose solver (SLSQP) on the same problem, in shares of the order."""
    total = abs(u_target)
    result = minimize(lambda x: venue_cost(total * x) / total, np.full(len(ETA), 1 / len(ETA)), method="SLSQP",
                      bounds=[(0, 1)] * len(ETA), constraints={"type": "eq", "fun": lambda x: x.sum() - 1},
                      options={"ftol": 1e-15, "maxiter": 1000})
    return np.sign(u_target) * total * result.x


def execute(symbols: list[str], u_target: np.ndarray, seed: int = DEFAULT_SEED,
            n_sims: int = DEFAULT_N_SIMS) -> list[FillReport]:
    """Each leg, sells first, goes through evaluate() on the running book; only allowed legs fill."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=n_sims, random_seed=seed)
    book, reports = make_base_portfolio(), []
    for i in np.argsort(u_target, kind="stable"):
        symbol, u = symbols[i], float(u_target[i])
        if abs(u) < 1.0:
            continue
        leg = ProposedAction(symbol=symbol, side="BUY" if u > 0 else "SELL", notional_value=abs(u),
                             rationale="Rebalance leg toward the projected target.")
        verdict = shield.evaluate(leg, book)
        split = split_across_venues(u) if verdict.status == "allow" else np.zeros(len(ETA))
        reports.append(FillReport(symbol=symbol, u_target=u, status=verdict.status, reason=verdict.reason,
                                  u_realized=float(split.sum()), venue_split=split.tolist(), cost=venue_cost(split)))
        if verdict.status == "allow":
            book = book.model_copy(update={"current_exposure": {**book.current_exposure,
                                                                symbol: book.current_exposure[symbol] + u}})
    return reports


def main() -> None:
    inputs, symbols = desk_inputs(), make_base_portfolio().symbols
    t, q_prev = targets(inputs), inputs["q_prev"]
    printed = t["u_trade_on_position_box"]
    header = ("symbol", "q_prev", "q*", "u, K on positions", "u, trade on box", "q after, trade on box")
    print("".join(f"{h:>{w}}" if i else f"{h:<{w}}" for i, (h, w) in enumerate(zip(header, (8, 11, 12, 19, 17, 23)))))
    for i, s in enumerate(symbols):
        print(f"{s:<8}{q_prev[i]:>11,.0f}{t['q_star'][i]:>12,.0f}{t['u_position_reading'][i]:>19,.0f}"
              f"{printed[i]:>17,.0f}{q_prev[i] + printed[i]:>23,.0f}")
    print(f"\nbreach of K_t: positions reading ${violation(q_prev + t['u_position_reading'], inputs):,.0f}, "
          f"trade on position box ${violation(q_prev + printed, inputs):,.0f}")
    print(f"printed formula on the trade set equals positions reading: max gap "
          f"${np.max(np.abs(t['u_trade_set'] - t['u_position_reading'])):.2e}")
    reports = execute(symbols, t["u_position_reading"])
    allowed = [r for r in reports if r.status == "allow"]
    print(f"\nlegs through the shield, sells first: {len(allowed)} of {len(reports)} allowed and filled")
    for r in reports:
        if r.status != "allow":
            print(f"  {r.symbol} {r.u_target:,.0f} not filled ({r.status}): {r.reason}")
    largest = max(allowed, key=lambda r: abs(r.u_realized))
    numeric = split_numerically(largest.u_realized)
    print(f"venue split of {largest.symbol} {largest.u_realized:,.0f}: "
          + ", ".join(f"{u:,.0f}" for u in largest.venue_split)
          + f"  cost ${largest.cost:,.2f} (SLSQP ${venue_cost(numeric):,.2f})")


if __name__ == "__main__":
    main()
