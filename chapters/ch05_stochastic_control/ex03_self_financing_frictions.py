"""Chapter 5, Self-Financing Dynamics With Frictions: the cash and wealth recursions and the four cost forms.

A daily signal strategy runs through the book's ledger B_t = (1+r_f)B_{t-1} - u_t'S_t - C_t under each
cost form. Notice that wealth moves only through prices, interest and costs, and that the expected edge
before costs (closed form) is gone after them: averaged over 100 further paths, no cost form leaves 5% of
it. One 1,000-day path cannot show this and can end ahead after costs: its edge has a standard deviation of
over a third of its mean, and its quadratic, power-law and transient costs vary from path to path as much.
A ledger that breaks the identity is rejected (the reconciliation gate is an extension).
Run: python -m chapters.ch05_stochastic_control.ex03_self_financing_frictions
"""
from __future__ import annotations

from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, ValidationError

from agentic_spine import build_covariance

SEED = 20260131
SYMBOLS = ["AAPL", "MSFT", "TSLA", "NVDA", "JPM"]
COST_MODELS = ("frictionless", "proportional", "quadratic", "power_law", "transient")

# Synthetic book and strategy: prices start at 100, the signal has information coefficient IC with the
# next return, and each name holds +/- DOLLARS_PER_NAME. Cost parameters put a $1M trade at roughly
# 5 to 10 bp. Illustrative, not from the text.
DAYS, S0, CAPITAL, R_F = 1_000, 100.0, 10_000_000.0, 0.04 / 252
IC, DOLLARS_PER_NAME = 0.05, 1_000_000.0
C_PROP, LAMBDA_QUAD, ETA_POW, BETA_POW = 0.001, 1e-5, 5e-4, 0.5
KAPPA_TRANSIENT, TAU_TRANSIENT = 5e-6, 2.0
RESIDUAL_TOL = 1e-6
N_PATHS = 100  # further market paths, seeds SEED + 1 ... SEED + N_PATHS, for the expected edge; illustrative


def cost(model: str, u: np.ndarray, S: np.ndarray) -> float:
    """C_t(u_t, S_t) for the three explicit cost forms; transient impact acts on prices instead."""
    if model == "proportional":
        return float(np.sum(C_PROP * np.abs(u) * S))
    if model == "quadratic":
        return float(0.5 * u @ (LAMBDA_QUAD * np.eye(len(u))) @ u)  # C = u' Lambda u / 2
    if model == "power_law":
        return float(np.sum(ETA_POW * np.abs(u) ** (1.0 + BETA_POW)))
    return 0.0


def market_and_strategy(seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Unimpacted prices S0_t (days+1, d) and holdings q_t in shares chosen from a noisy signal."""
    rng = np.random.default_rng(seed)
    cov = build_covariance(SYMBOLS)
    returns = rng.multivariate_normal(np.zeros(len(SYMBOLS)), cov, size=DAYS, method="cholesky")
    prices = S0 * np.vstack([np.ones(len(SYMBOLS)), np.cumprod(1.0 + returns, axis=0)])
    signal = returns / np.sqrt(np.diag(cov)) + np.sqrt(1.0 / IC**2 - 1.0) * rng.standard_normal(returns.shape)
    holdings = np.zeros_like(prices)
    holdings[1:-1] = DOLLARS_PER_NAME * np.sign(signal[1:]) / prices[1:-1]  # q_t set at t, earns S_{t+1}-S_t
    return prices, holdings


def run_ledger(model: str, seed: int = SEED) -> dict[str, np.ndarray]:
    """The book's self-financing recursion; returns B_t, W_t, C_t, the traded prices S_t and q_t."""
    unimpacted, q = market_and_strategy(seed)
    u = np.diff(q, axis=0, prepend=q[:1])  # u_t = q_t - q_{t-1}, with q_0 = 0
    S = unimpacted.copy()
    if model == "transient":  # S_t = S0_t + sum_{s<=t} K(t-s) u_s with K(tau) = kappa exp(-tau / tau_d)
        impact = np.zeros(len(SYMBOLS))
        for t in range(len(S)):
            impact = np.exp(-1.0 / TAU_TRANSIENT) * impact + KAPPA_TRANSIENT * u[t]
            S[t] = unimpacted[t] + impact
    B, C = np.zeros(len(S)), np.zeros(len(S))
    B[0] = CAPITAL
    for t in range(1, len(S)):
        C[t] = cost(model, u[t], S[t])
        B[t] = (1.0 + R_F) * B[t - 1] - u[t] @ S[t] - C[t]
    W = B + np.sum(q * S, axis=1)
    return {"B": B, "W": W, "C": C, "S": S, "q": q}


class LedgerRow(BaseModel):
    """One reported ledger line; the reconciliation gate recomputes wealth from it."""

    model_config = {"extra": "forbid"}

    t: int
    cash: float
    holdings: list[float]
    prices: list[float]
    wealth: float
    cost: float


class Reconciliation(BaseModel):
    """Verdict of the ledger gate: official arithmetic stays in the deterministic core."""

    model_config = {"extra": "forbid"}

    status: Literal["allow", "reject"]
    reason: str
    max_residual: Optional[float] = None
    first_bad_t: Optional[int] = None


def ledger_rows(ledger: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    """Serialise a ledger as the rows an external system would report."""
    return [{"t": t, "cash": float(ledger["B"][t]), "holdings": ledger["q"][t].tolist(),
             "prices": ledger["S"][t].tolist(), "wealth": float(ledger["W"][t]), "cost": float(ledger["C"][t])}
            for t in range(len(ledger["B"]))]


def reconcile(raw_rows: list[dict[str, Any]], r_f: float = R_F, tol: float = RESIDUAL_TOL) -> Reconciliation:
    """Check W_t = B_t + q_t'S_t and W_{t+1}-W_t = r_f B_t + q_t'(S_{t+1}-S_t) - C_{t+1}; fail closed."""
    try:
        rows = [LedgerRow(**r) for r in raw_rows]
        worst, first_bad = 0.0, None

        def mark(row: LedgerRow) -> float:
            return abs(row.wealth - (row.cash + float(np.dot(row.holdings, row.prices))))

        for prev, cur in zip(rows[:-1], rows[1:]):
            q, dS = np.array(prev.holdings), np.array(cur.prices) - np.array(prev.prices)
            step = abs((cur.wealth - prev.wealth) - (r_f * prev.cash + float(q @ dS) - cur.cost))
            parts = (mark(prev), mark(cur), step)
            if not np.all(np.isfinite(parts)):  # max() would silently drop a NaN
                raise ValueError(f"non-finite ledger value at t={cur.t}")
            residual = max(parts) / max(1.0, abs(prev.wealth))
            worst = max(worst, residual)
            if residual > tol and first_bad is None:
                first_bad = cur.t
        if first_bad is not None:
            return Reconciliation(status="reject", reason=f"self-financing identity broken at t={first_bad}",
                                  max_residual=worst, first_bad_t=first_bad)
        return Reconciliation(status="allow", reason="ledger reconciles", max_residual=worst)
    except Exception as err:  # fail closed: a ledger that cannot be checked is not booked
        detail = "" if isinstance(err, ValidationError) else f": {err}"
        return Reconciliation(status="reject", reason=f"failed closed on {type(err).__name__}{detail}")


def cost_comparison() -> list[dict[str, Any]]:
    """Per cost model: change in wealth, its three sources, and the reconciliation verdict."""
    out = []
    for model in COST_MODELS:
        led = run_ledger(model)
        trading = float(np.sum(led["q"][:-1] * np.diff(led["S"], axis=0)))
        interest = float(R_F * np.sum(led["B"][:-1]))
        verdict = reconcile(ledger_rows(led))
        out.append({"model": model, "dW": float(led["W"][-1] - led["W"][0]), "trading": trading,
                    "interest": interest, "costs": float(np.sum(led["C"])), "status": verdict.status,
                    "max_residual": verdict.max_residual})
    return out


def expected_edge() -> float:
    """Closed-form expected edge before costs: each of the DAYS-1 daily $1M bets earns sigma IC sqrt(2/pi)."""
    sigma = np.sqrt(np.diag(build_covariance(SYMBOLS)))
    return (DAYS - 1) * DOLLARS_PER_NAME * IC * np.sqrt(2.0 / np.pi) * float(sigma.sum())


def edge_over_paths(n_paths: int = N_PATHS) -> dict[str, Any]:
    """Edge before costs on paths SEED+1..SEED+n_paths, and the share of the expected edge left after each cost form."""
    after = {model: np.zeros(n_paths) for model in COST_MODELS}
    for k in range(n_paths):
        for model in COST_MODELS:
            led = run_ledger(model, seed=SEED + 1 + k)
            after[model][k] = float(np.sum(led["q"][:-1] * np.diff(led["S"], axis=0)) - np.sum(led["C"]))
    edge, expected = after["frictionless"], expected_edge()
    # E[after costs] = E[edge] - E[edge lost]: a path's own edge cancels in its loss, leaving only the costs' noise.
    lost = {model: (edge - after[model]) / expected for model in COST_MODELS[1:]}
    left = {model: (1.0 - float(v.mean()), float(v.std(ddof=1) / np.sqrt(n_paths))) for model, v in lost.items()}
    return {"expected": expected, "mean": float(edge.mean()), "sd": float(edge.std(ddof=1)), "left": left}


def tampered_ledger(t_bad: int = 100, amount: float = 10_000.0) -> list[dict[str, Any]]:
    """Book an unexplained gain to cash and wealth: wealth 'appears through accounting convention'."""
    rows = ledger_rows(run_ledger("proportional"))
    for row in rows[t_bad:]:
        row["cash"] += amount
        row["wealth"] += amount
    return rows


def main() -> None:
    """Print the cost-model table for one path, the expected edge over further paths, and the two rejected ledgers."""
    print(f"{'cost model':13s} {'sum q dS':>11s} {'sum C':>11s} {'after costs':>12s} {'sum r_f B':>10s} {'dW':>11s}"
          "  gate   max residual")
    for r in cost_comparison():
        print(f"{r['model']:13s} {r['trading']:11,.0f} {r['costs']:11,.0f} {r['trading'] - r['costs']:12,.0f}"
              f" {r['interest']:10,.0f} {r['dW']:11,.0f}  {r['status']:6s} {r['max_residual']:.1e}")
    paths = edge_over_paths()
    print(f"expected edge before costs (closed form) {paths['expected']:,.0f}; over {N_PATHS} further paths: mean"
          f" {paths['mean']:,.0f}, s.d. of one path {paths['sd']:,.0f}")
    print(f"left after costs, as a share of it, mean of {N_PATHS} paths (s.e.): " + ", ".join(
        f"{model} {left:+.1%} ({se:.1%})" for model, (left, se) in paths["left"].items()))
    bad = reconcile(tampered_ledger())
    print(f"tampered ledger (+$10,000 to cash at t=100) -> {bad.status}: {bad.reason}")
    nan_rows = ledger_rows(run_ledger("quadratic"))
    nan_rows[5]["prices"][0] = float("nan")
    nan_verdict = reconcile(nan_rows)
    print(f"ledger with a NaN price -> {nan_verdict.status}: {nan_verdict.reason}")


if __name__ == "__main__":
    main()
