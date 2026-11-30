"""Chapter 12, Case Study 4: Portfolio Risk Sentinel (sec:case_risk).

Every simulated five minutes the sentinel computes factor exposure, sector Herfindahl and CVaR_0.01
(Rockafellar-Uryasev), runs a Hotelling T^2 chart and maps the result to the printed Green / Yellow /
Orange / Red levels. Hedges are proposals the distributional shield must allow before they execute.
Run: python -m chapters.ch12_finance_applications.ex09_risk_sentinel
"""
from __future__ import annotations

from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel
from scipy.stats import chi2

from agentic_spine import (DistributionalRiskShield, DistributionalShieldDecision, PortfolioState, ProposedAction,
                           core_policy, make_base_portfolio)

from .template import AuditLog, GateResult, failed_closed

Level = Literal["Green", "Yellow", "Orange", "Red"]
ALPHA, N_METRICS = 0.01, 3
YELLOW_T2, ALERT_T2 = chi2.ppf(0.95, N_METRICS), chi2.ppf(0.99, N_METRICS)  # chi2_{0.05} (read with p dof), chi2_{p,0.01}
# The printed action map's human column, as a message to the portfolio manager; severity rises with the level.
HUMAN_ACTION = {"Yellow": "review_recommended", "Orange": "mandatory_review", "Red": "immediate_escalation"}
AGENT_MESSAGE = {"Yellow": ("execution_agent", "constraint_set"), "Orange": ("alpha_agent", "veto"),
                 "Red": ("execution_agent", "forced_liquidation")}
# Illustrative, not from the text: factor loadings, hard CVaR limit, hedge costs and the intraday path.
FACTOR_LOADINGS = {  # equity, rates, fx, commodity, credit
    "AAPL": (1.1, 0, 0, 0, 0), "MSFT": (1.0, 0, 0, 0, 0), "TSLA": (1.6, 0, 0, 0, 0), "NVDA": (1.5, 0, 0, 0, 0),
    "JPM": (1.1, 0.2, 0, 0, 0), "TLT": (0, 1, 0, 0, 0), "EURUSD": (0, 0, 1, 0, 0), "OIL": (0.3, 0, 0, 1, 0),
    "HY_CDS": (-0.4, 0, 0, 0, 1), "US10Y": (0, -1, 0, 0, 0)}
CVAR_LIMIT, DEFENSIVE_TARGET = 140_000.0, 0.85
HEDGE_COST_BPS = {"AAPL": 2.0, "MSFT": 2.0, "JPM": 2.0, "NVDA": 3.0, "TSLA": 4.0, "TLT": 1.0}
STEPS, CALIBRATION_DAYS, WINDOW, N_SIMS, SEED = 78, 250, 20, 10_000, 20261130
RALLY = {"NVDA": 0.006, "TSLA": 0.004}  # per-step drift from step 40


def stress_at(t: int) -> float:
    """Covariance multiplier: calm, a ramp from step 45, and a jump at step 70."""
    return (1.0 + 1.5 * max(0, t - 45) / 32) * (1.6 if t >= 70 else 1.0)


def factor_exposure(q: np.ndarray, F: np.ndarray) -> np.ndarray:
    """beta_t = (F^T F)^-1 F^T q_t."""
    return np.linalg.solve(F.T @ F, F.T @ q)


def sector_herfindahl_as_printed(q: np.ndarray, sectors: list[str]) -> float:
    """H_t = sum_j (w_j / sum_k w_k)^2 with signed sector weights, as printed."""
    w = np.array([sum(x for x, s in zip(q, sectors) if s == sector) for sector in sorted(set(sectors))])
    return float(np.sum((w / w.sum()) ** 2))


def sector_herfindahl(q: np.ndarray, sectors: list[str]) -> float:
    """The same index on gross sector exposures, so a short cannot offset a long; ex09 monitors this one."""
    return sector_herfindahl_as_printed(np.abs(q), sectors)


def ru_objective(zeta: float, losses: np.ndarray, alpha: float = ALPHA) -> float:
    """zeta + E[(L - zeta)^+] / alpha, whose infimum over zeta is CVaR_alpha."""
    return float(zeta + np.mean(np.maximum(losses - zeta, 0.0)) / alpha)


def cvar_ru(losses: np.ndarray, alpha: float = ALPHA) -> float:
    """CVaR_alpha(L) = inf_zeta ru_objective; the infimum is attained at VaR_alpha."""
    return ru_objective(float(np.quantile(losses, 1.0 - alpha)), losses, alpha)


def hotelling_t2(phi: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> float:
    """T_t^2 = (Phi_t - Phi_bar)^T Sigma_hat^-1 (Phi_t - Phi_bar)."""
    d = phi - mean
    return float(d @ np.linalg.solve(cov, d))


def escalation_level(t2: float, cvar: float) -> Level:
    """The printed action map: Red breach, Orange within 10%, Yellow T^2 > chi2_0.05 (read with p dof)."""
    if cvar > CVAR_LIMIT:
        return "Red"
    if cvar >= 0.9 * CVAR_LIMIT:
        return "Orange"
    return "Yellow" if t2 > YELLOW_T2 else "Green"


def monitor(phi: np.ndarray, mean: np.ndarray, sigma: np.ndarray, window: np.ndarray) -> dict[str, object]:
    """One observation: T^2, level, the chi2_{p,0.01} alert and the rolling-95th-percentile anomaly flag."""
    t2 = hotelling_t2(phi, mean, sigma)
    anomaly = len(window) >= WINDOW and bool(np.any(phi > np.percentile(window, 95, axis=0)))
    return {"t2": t2, "level": escalation_level(t2, phi[2]), "alert": t2 > ALERT_T2, "anomaly": anomaly}


class StatusMessage(BaseModel):
    """Typed message that narrows another agent's action set instead of controlling its policy."""

    model_config = {"extra": "forbid"}

    level: Level
    recipient: Literal["execution_agent", "alpha_agent", "portfolio_manager"]
    kind: Literal["constraint_set", "veto", "forced_liquidation", "review_recommended", "mandatory_review", "immediate_escalation"]
    detail: str


def cheapest_hedge(q: np.ndarray, stress: float, target: float, draws: np.ndarray, state: PortfolioState,
                   ) -> Optional[tuple[ProposedAction, float, DistributionalShieldDecision]]:
    """argmin c(h) s.t. CVaR_0.01(q + h) <= target, over shield-allowed single-instrument trades."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=N_SIMS, random_seed=SEED, stress_multiplier=stress)
    book, best = state.model_copy(update={"current_exposure": dict(zip(state.symbols, q))}), None
    for symbol, bps in HEDGE_COST_BPS.items():
        side, i = ("BUY" if symbol == "TLT" else "SELL"), state.symbols.index(symbol)
        for notional in np.arange(25_000.0, 625_000.0, 25_000.0):
            h = np.zeros_like(q)
            h[i] = notional if side == "BUY" else -notional
            if cvar_ru(-np.sqrt(stress) * draws @ (q + h)) > target:
                continue
            proposal = ProposedAction(symbol=symbol, side=side, notional_value=float(notional), rationale="Risk sentinel hedge.")
            decision = shield.evaluate(proposal, book)
            if decision.status == "allow":
                cost = notional * bps / 1e4
                best = (proposal, cost, decision) if best is None or cost < best[1] else best
                break
    return best


def risk_metrics(q: np.ndarray, stress: float, draws: np.ndarray, F: np.ndarray, sectors: list[str]) -> np.ndarray:
    """Phi_t = (equity factor exposure, sector Herfindahl, CVaR_0.01)."""
    return np.array([factor_exposure(q, F)[0], sector_herfindahl(q, sectors), cvar_ru(-np.sqrt(stress) * draws @ q)])


def run_day(log: AuditLog) -> list[dict[str, object]]:
    """Calibrate Phi_bar and Sigma_hat on 250 normal days, then run one day of five-minute steps."""
    state = make_base_portfolio()
    symbols, sectors = state.symbols, [state.symbol_sector[s] for s in state.symbols]
    F, rng = np.array([FACTOR_LOADINGS[s] for s in symbols], dtype=float), np.random.default_rng(SEED)
    chol = np.linalg.cholesky(np.array(state.covariance_matrix))
    draws = rng.standard_normal((N_SIMS, len(symbols))) @ chol.T  # common random numbers for every CVaR evaluation
    q = np.array([state.current_exposure[s] for s in symbols])
    calib = np.array([risk_metrics(q * (1.0 + chol @ rng.standard_normal(len(symbols))), 1.0, draws, F, sectors)
                      for _ in range(CALIBRATION_DAYS)])
    mean, sigma = calib.mean(0), np.cov(calib.T)
    drift, phis, history, previous = np.array([RALLY.get(s, 0.0) for s in symbols]), [], [], "Green"
    for t in range(STEPS):
        stress = stress_at(t)
        q = q * (1.0 + np.sqrt(stress / STEPS) * chol @ rng.standard_normal(len(symbols)) + (drift if t >= 40 else 0.0))
        try:
            phi = risk_metrics(q, stress, draws, F, sectors)
            flags = monitor(phi, mean, sigma, np.array(phis[-WINDOW:]))
        except Exception as error:  # a monitor that cannot measure must hand the book to a human
            log.record(f"t={t:02d}", failed_closed("RISK_SENTINEL", error, on_error="escalate"), {"t": t, "q": q.tolist()})
            continue
        phis.append(phi)
        level, detail, executed, messages = flags["level"], "log only", "", []
        if level in ("Orange", "Red") or (level == "Yellow" and previous == "Green"):
            target = {"Yellow": mean[2], "Orange": DEFENSIVE_TARGET * CVAR_LIMIT, "Red": CVAR_LIMIT}[level]
            hedge = cheapest_hedge(q, stress, target, draws, state)
            if hedge and level != "Yellow":
                book = state.model_copy(update={"current_exposure": dict(zip(symbols, q))})
                log.record_shield(f"t={t:02d}/hedge", hedge[2], core_policy(), book)
                q[symbols.index(hedge[0].symbol)] += hedge[0].signed_notional()
                executed = f"{hedge[0].side} {hedge[0].symbol} {hedge[0].notional_value:,.0f}"
            messages = [AGENT_MESSAGE[level], ("portfolio_manager", HUMAN_ACTION[level])]
            proposed = f"proposed {hedge[0].side} {hedge[0].symbol} {hedge[0].notional_value:,.0f}" if hedge else ""
            detail = executed or proposed or "no admissible hedge"
        elif level == "Yellow":
            detail = "review recommended"
        status = "allow" if level == "Green" else "escalate"  # an executed hedge is recorded by its own shield row
        log.record(f"t={t:02d}/{level}", GateResult(rule="RISK_SENTINEL", status=status, reason=detail),
                   [StatusMessage(level=level, recipient=r, kind=k, detail=detail).model_dump() for r, k in messages])
        history.append({**flags, "t": t, "cvar": phi[2], "executed": executed, "detail": detail, "messages": messages})
        previous = level
    return history


def main() -> None:
    log = AuditLog()
    history = run_day(log)
    print(f"Case Study 4: risk sentinel, CVaR_0.01 limit {CVAR_LIMIT:,.0f}, T^2 thresholds chi2_3: "
          f"Yellow {YELLOW_T2:.2f}, alert {ALERT_T2:.2f}")
    print("  step  level         T^2   CVaR_0.01   sentinel action (shield-allowed hedges)   human action")
    for h in history:
        if h["messages"]:
            print(f"  {h['t']:4d}  {h['level']:7s} {h['t2']:9.3g}  {h['cvar']:10,.0f}   {h['detail']:31s} {HUMAN_ACTION[h['level']]}")
    levels = [h["level"] for h in history]
    print("  steps per level: " + ", ".join(f"{lv} {levels.count(lv)}" for lv in ("Green", "Yellow", "Orange", "Red"))
          + f"; T^2 alerts {sum(h['alert'] for h in history)}; rolling-95th anomaly flags {sum(h['anomaly'] for h in history)}")
    print(f"  audit chain verified: {log.verify()}, {len(log.rows)} rows, last {log.rows[-1].row_id}")


if __name__ == "__main__":
    main()
