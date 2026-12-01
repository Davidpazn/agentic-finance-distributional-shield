"""Chapter 14, The Bitter-Lesson Objection: Remark (Structural generalization lowers error but not the robustness floor).

Model scale shrinks the approximation term; the Wasserstein dual penalty lambda* eps^p does not
move. For a linear P&L loss lambda* is the book's gross exposure, so what caps the floor is the
shield's exposure limits, not the model's size. Extension beyond the Remark: p = 1, sup-norm
transport, lambda* = gross exposure, and the floors of the execution-spine packet.
Run: python -m chapters.ch14_limitations.ex02_robustness_floor
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from pydantic import BaseModel, ValidationError

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_SEED, build_packet

P_ORDER = 1  # the Remark's p; only p = 1 makes lambda* eps^p the whole premium (for p = 2 it is half)
# illustrative, not from the text: ambiguity radius (sup-norm shift of daily returns),
# scaling-law exponent and level, and the model sizes on the table
EPSILON = 0.01
ALPHA = 0.3
APPROX_GAP_AT_REF = 100_000.0
N_REF = 1e8
MODEL_SIZES = (1e8, 1e9, 1e10, 1e11, 1e12, 1e13)
XI_GRID = np.linspace(-0.5, 0.5, 2001)


class FloorRow(BaseModel):
    """The robustness floor of the book after one packet proposal, with and without the shield."""

    model_config = {"extra": "forbid"}

    case_id: str
    status: str
    floor_unshielded: float
    floor_shielded: float


def approximation_term(n_params: float) -> float:
    """The O(N_params^-alpha) term: an empirical scaling-law assumption, not a theorem."""
    return APPROX_GAP_AT_REF * (n_params / N_REF) ** -ALPHA


def robustness_floor(exposure: np.ndarray, eps: float = EPSILON) -> float:
    """lambda* eps for c(xi) = -w.xi under sup-norm transport, p = 1: lambda* = ||w||_1, the gross exposure."""
    if P_ORDER != 1:
        raise ValueError("lambda* = ||w||_1 and floor = lambda* eps hold for p = 1 only")
    return float(np.sum(np.abs(exposure))) * eps


def robust_cost_bound(n_params: float, exposure: np.ndarray) -> float:
    """The Remark's right-hand side: dual value (E_P0[c] = 0 for zero-mean returns) plus the decay term."""
    return robustness_floor(exposure) + approximation_term(n_params)


def dual_objective_1d(lam: float, position: float, eps: float, xi0: np.ndarray) -> float:
    """lambda eps + E_xi0[max_xi (c(xi) - lambda |xi - xi0|)] for c(xi) = max(0, -position * xi)."""
    loss = np.maximum(0.0, -position * XI_GRID)
    inner = loss[None, :] - lam * np.abs(XI_GRID[None, :] - xi0[:, None])
    return lam * eps + float(inner.max(axis=1).mean())


def solve_dual_1d(position: float, sigma: float, eps: float = EPSILON,
                  n_samples: int = 400, seed: int = DEFAULT_SEED) -> tuple[float, float, float]:
    """Grid-solve the dual for one long position; return (lambda*, dual value, closed form)."""
    rng = np.random.default_rng(seed)
    step = XI_GRID[1] - XI_GRID[0]
    # Samples sit on the grid, so for lambda >= position the inner sup is attained at xi = xi0.
    index = np.clip(np.round((rng.normal(0.0, sigma, n_samples) - XI_GRID[0]) / step), 0, len(XI_GRID) - 1)
    xi0 = XI_GRID[index.astype(int)]
    lambdas = position * np.linspace(0.5, 1.5, 41)
    values = [dual_objective_1d(lam, position, eps, xi0) for lam in lambdas]
    best = int(np.argmin(values))
    closed_form = position * eps + float(np.maximum(0.0, -position * xi0).mean())
    return float(lambdas[best]), values[best], closed_form


def gross_after(portfolio: PortfolioState, raw: dict) -> float:
    """Gross exposure if the proposal were executed with no shield (a new symbol adds a new line)."""
    exposure = dict(portfolio.current_exposure)
    sign = 1.0 if raw["side"] == "BUY" else -1.0
    symbol = raw["symbol"].strip().upper()
    exposure[symbol] = exposure.get(symbol, 0.0) + sign * raw["notional_value"]
    return float(sum(abs(v) for v in exposure.values()))


def packet_floors(portfolio: Optional[PortfolioState] = None, n_sims: int = 2_000) -> list[FloorRow]:
    """Floor of the resulting book for each packet case: anything but allow leaves the book unchanged."""
    portfolio = portfolio or make_base_portfolio()
    shield = DistributionalRiskShield(core_policy(), n_simulations=n_sims, random_seed=DEFAULT_SEED)
    base = robustness_floor(np.array(list(portfolio.current_exposure.values())))
    rows: list[FloorRow] = []
    for case in build_packet():
        try:
            status = shield.evaluate(ProposedAction(**case.raw), portfolio).status
            unshielded = gross_after(portfolio, case.raw) * EPSILON
        except ValidationError:
            status, unshielded = "reject", base  # schema reject: nothing can execute, even unshielded
        rows.append(FloorRow(case_id=case.case_id, status=status, floor_unshielded=unshielded,
                             floor_shielded=unshielded if status == "allow" else base))
    return rows


def main() -> None:
    """Print the dual check, the scaling table and the packet floors."""
    portfolio, policy = make_base_portfolio(), core_policy()
    w = np.array(list(portfolio.current_exposure.values()))
    sigma_aapl = float(np.sqrt(portfolio.covariance_matrix[0][0]))
    lam_star, dual, closed = solve_dual_1d(portfolio.current_exposure["AAPL"], sigma_aapl)
    print(f"Bitter-Lesson Remark | p = {P_ORDER}, eps = {EPSILON} and alpha = {ALPHA} (illustrative)")
    print(f"1-D dual check, AAPL long ${portfolio.current_exposure['AAPL']:,.0f}, hinge loss max(0, -w xi): "
          f"lambda* = {lam_star:,.0f}, dual {dual:,.2f} = w eps + E[c] = {closed:,.2f}")
    print("The table below uses the linear loss -w.xi, whose E_P0[c] is 0, so its floor is eps ||w||_1.\n")
    print(f"{'N_params':>9}{'approx term':>13}{'floor':>9}{'bound':>10}{'floor share':>13}")
    for n in MODEL_SIZES:
        bound = robust_cost_bound(n, w)
        print(f"{n:>9.0e}{approximation_term(n):>13,.0f}{robustness_floor(w):>9,.0f}"
              f"{bound:>10,.0f}{robustness_floor(w) / bound:>13.0%}")
    gross_cap = EPSILON * policy.max_gross_exposure_multiple * portfolio.current_value
    print(f"\nFloor caps set by deterministic limits: gross {gross_cap:,.0f}; "
          f"per-trade increment {EPSILON * policy.desk_risk_limit:,.0f}")
    print(f"{'packet case':<31}{'shield':>9}{'unshielded':>12}{'shielded':>10}")
    for row in packet_floors():
        print(f"{row.case_id:<31}{row.status:>9}{row.floor_unshielded:>12,.0f}{row.floor_shielded:>10,.0f}")


if __name__ == "__main__":
    main()
