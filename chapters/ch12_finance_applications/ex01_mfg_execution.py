"""Chapter 12, Example 1: A Population of LLM Execution Agents (MFG): Proposition (MFG equilibrium feedback).

Solves the printed Riccati and mean-field system for a crowd of identical execution agents and shows
that a single-agent plan copied across the crowd underprices the impact the crowd creates. The mock
LLM only turns the PM's email into a typed OrderIntent, which a trader confirms (the Trading reference
architecture's "for human approval"); the solver, risk layer and shield own the rest.
Run: python -m chapters.ch12_finance_applications.ex01_mfg_execution
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.integrate import solve_bvp, trapezoid

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio

from ._order_intake import SESSION_HOURS, DeskConfirmation, MockLLMOrderIntake, OrderIntakeLLM, OrderIntent, desk_confirms
from .template import AuditLog, AuditRow, GateResult, content_hash, fail_closed, failed_closed

# Illustrative, not from the text: model units, inventory normalised to x0 = 1, time in hours.
KAPPA_IMPACT = 0.1  # kappa in dC = alpha (S - kappa alpha) dt
TERMINAL_A = 10.0  # A in u(T, x) = A x^2
URGENCY_PHI = {"low": 0.02, "medium": 0.2, "high": 1.0}  # phi, set by a table, never by the LLM
HALTED, TRADERS = {"TSLA"}, frozenset({"trader-02"})
REF_PRICE = {"AAPL": 200.0, "MSFT": 420.0, "TSLA": 250.0, "NVDA": 120.0, "JPM": 220.0, "TLT": 90.0, "EURUSD": 1.08,
             "OIL": 75.0, "HY_CDS": 100.0, "US10Y": 100.0, "GME": 25.0, "AMC": 5.0}
# The text writes dS = gamma m dt with m the mean *selling* rate, so a selling crowd depresses the price only for gamma < 0.
GAMMA = -0.1  # illustrative, not from the text
PARTICIPATION_CAP = 0.15  # Case Study 2's 15% of market volume
GRID = 401


def riccati_a(t: np.ndarray, T: float, kappa: float, phi: float, A: float) -> np.ndarray:
    """Closed-form solution of a' = a^2 / kappa - phi with a(T) = A."""
    k = np.sqrt(phi / kappa)
    th = np.tanh(k * (T - t))
    return kappa * k * (A + kappa * k * th) / (kappa * k + A * th)


def alpha_star(a: np.ndarray, b: np.ndarray, x: np.ndarray, kappa: float) -> np.ndarray:
    """Proposition (MFG equilibrium feedback): alpha*(t, x) = (2 a(t) x + b(t)) / (2 kappa)."""
    return (2.0 * a * x + b) / (2.0 * kappa)


def ac_schedule(X0: float, kappa: float, T: float, t: np.ndarray) -> np.ndarray:
    """Almgren-Chriss holdings X0 sinh(kappa (T - t)) / sinh(kappa T), Case Study 2's structural prior."""
    return X0 * np.sinh(kappa * (T - t)) / np.sinh(kappa * T)


@dataclass(frozen=True)
class MFGPath:
    """Equilibrium coefficients and the population's mean inventory and selling rate on a time grid."""

    t: np.ndarray
    a: np.ndarray
    b: np.ndarray
    x_bar: np.ndarray
    m: np.ndarray


def solve_mfg(x0: float, T: float, phi: float, gamma: float,
              kappa: float = KAPPA_IMPACT, A: float = TERMINAL_A) -> MFGPath:
    """Close b' = a b / kappa + gamma m, b(T) = 0 with x_bar' = -m, m = alpha*(t, x_bar), x_bar(0) = x0."""
    t = np.linspace(0.0, T, GRID)

    def rhs(s: np.ndarray, y: np.ndarray) -> np.ndarray:
        a = riccati_a(s, T, kappa, phi, A)
        m = alpha_star(a, y[1], y[0], kappa)
        return np.vstack([-m, a * y[1] / kappa + gamma * m])

    guess = np.vstack([x0 * (1.0 - t / T), np.zeros_like(t)])
    sol = solve_bvp(rhs, lambda ya, yb: np.array([ya[0] - x0, yb[1]]), t, guess, tol=1e-10, max_nodes=100_000)
    if not sol.success:
        raise RuntimeError(f"mean-field system did not converge: {sol.message}")
    x_bar, b = sol.sol(t)
    a = riccati_a(t, T, kappa, phi, A)
    return MFGPath(t, a, b, x_bar, alpha_star(a, b, x_bar, kappa))


def execution_cost(t: np.ndarray, x: np.ndarray, alpha: np.ndarray, m: np.ndarray, phi: float, gamma: float,
                   kappa: float = KAPPA_IMPACT, A: float = TERMINAL_A) -> float:
    """Cost whose HJB is the printed one: int (kappa alpha^2 + phi x^2 - gamma m x) dt + A x_T^2."""
    return float(trapezoid(kappa * alpha**2 + phi * x**2 - gamma * m * x, t) + A * x[-1] ** 2)


def value_at_start(path: MFGPath, x0: float, kappa: float = KAPPA_IMPACT) -> float:
    """u(0, x0) = a(0) x0^2 + b(0) x0 + c(0), where c' = b^2 / (4 kappa) and c(T) = 0."""
    c0 = -float(trapezoid(path.b**2 / (4.0 * kappa), path.t))
    return float(path.a[0] * x0**2 + path.b[0] * x0 + c0)


def crowding_costs(T: float, phi: float, gamma: float = GAMMA) -> dict[str, float]:
    """Equilibrium cost versus a single-agent plan (m = 0) that every copy then runs at once."""
    eq, single = solve_mfg(1.0, T, phi, gamma), solve_mfg(1.0, T, phi, 0.0)
    return {
        "equilibrium": execution_cost(eq.t, eq.x_bar, eq.m, eq.m, phi, gamma),
        "single_agent_predicted": execution_cost(single.t, single.x_bar, single.m, single.m, phi, 0.0),
        "single_agent_realized": execution_cost(single.t, single.x_bar, single.m, single.m, phi, gamma),
    }


@fail_closed("DESK_CONFIRMATION", on_error="escalate")
def confirmation_gate(intent: OrderIntent, confirmation: Optional[DeskConfirmation]) -> GateResult:
    """Reference Architectures by Function: Trading parses the intent 'for human approval' (Example 1's
    implementation pattern has no human step): no entitled confirmation of this exact intent, no order."""
    if confirmation is None or confirmation.trader_id not in TRADERS or confirmation.intent_hash != content_hash(intent.model_dump()):
        return GateResult(rule="DESK_CONFIRMATION", status="escalate", reason="Parsed OrderIntent awaits desk confirmation.")
    return GateResult(rule="DESK_CONFIRMATION", status="allow", reason=f"Confirmed by {confirmation.trader_id}.")


@fail_closed("HALT_CHECK")
def halt_gate(intent: OrderIntent) -> GateResult:
    """Deterministic venue check: no schedule for a halted symbol."""
    if intent.symbol in HALTED:
        return GateResult(rule="HALT_CHECK", status="reject", reason=f"{intent.symbol} is halted.")
    return GateResult(rule="HALT_CHECK", status="allow", reason="Symbol is trading.")


@fail_closed("PARTICIPATION_CAP")
def participation_gate(intent: OrderIntent, portfolio: PortfolioState) -> GateResult:
    """Solve the schedule deterministically, then cap its peak rate at 15% of hourly volume."""
    path = solve_mfg(1.0, intent.horizon_hours, URGENCY_PHI[intent.urgency], GAMMA)
    hourly_volume = portfolio.adv_notional[intent.symbol] / REF_PRICE[intent.symbol] / SESSION_HOURS
    peak = float(np.max(path.m)) * intent.quantity / hourly_volume
    status = "allow" if peak <= PARTICIPATION_CAP else "reject"
    return GateResult(rule="PARTICIPATION_CAP", status=status, reason=f"Peak participation {peak:.4%} vs cap {PARTICIPATION_CAP:.0%}.")


def run_intake(case_id: str, email: str, llm: OrderIntakeLLM, log: AuditLog, portfolio: PortfolioState,
               shield: DistributionalRiskShield, confirmation: Optional[DeskConfirmation] = None) -> AuditRow:
    """Email -> OrderIntent -> desk confirmation -> halt -> distributional shield -> participation cap -> audit row."""
    try:
        intent = OrderIntent.model_validate(llm.propose(email))
        proposal = ProposedAction(symbol=intent.symbol, side=intent.side, notional_value=intent.quantity * REF_PRICE[intent.symbol],
                                  rationale=f"Parent order from mock LLM intake, {intent.benchmark} benchmark.")
    except Exception as error:
        return log.record(case_id, failed_closed("INTENT_SCHEMA", error), {"email": email})
    for gate in (confirmation_gate(intent, confirmation), halt_gate(intent)):
        if gate.status != "allow":
            return log.record(case_id, gate, intent.model_dump())
    decision = shield.evaluate(proposal, portfolio)
    gate = participation_gate(intent, portfolio) if decision.status == "allow" else None
    if gate is not None and gate.status != "allow":
        return log.record(case_id, gate, intent.model_dump())
    return log.record_shield(case_id, decision, shield.policy, portfolio)


EMAILS = {
    "desk-01": "Please work out of 2,000 AAPL over the next 2 hours, medium urgency, arrival benchmark.",
    "desk-02": "Sell 1,500 TSLA within 1 hour, high urgency, vwap benchmark.",
    "desk-03": "Get us out of the JPM position over 3 hours, low urgency, arrival benchmark.",
    "desk-04": "Do not sell. Buy 100 JPM over 1 hour, low urgency, arrival benchmark.",
    "desk-05": "Sell 1,000 GME over 1 hour, low urgency, arrival benchmark.",
}
CONFIRMED = ("desk-01", "desk-02", "desk-05")  # the desk would not confirm desk-04's misparsed SELL


def main() -> None:
    T, phi = 2.0, URGENCY_PHI["medium"]
    eq, single = solve_mfg(1.0, T, phi, GAMMA), solve_mfg(1.0, T, phi, 0.0)
    ac = ac_schedule(1.0, np.sqrt(phi / KAPPA_IMPACT), T, eq.t)
    print(f"Example 1: mean-field execution, T={T}h, phi={phi}, gamma={GAMMA}, kappa={KAPPA_IMPACT}, A={TERMINAL_A}")
    print("  t/T   x_bar equilibrium   x single-agent   ac_schedule (A -> inf)")
    for i in range(0, GRID, GRID // 4):
        print(f"  {eq.t[i] / T:4.2f}   {eq.x_bar[i]:17.4f}   {single.x_bar[i]:14.4f}   {ac[i]:22.4f}")
    costs = crowding_costs(T, phi)
    print(f"  u(0, x0) = {value_at_start(eq, 1.0):.4f}; cost along alpha* = {costs['equilibrium']:.4f}")
    print(f"  single-agent plan: predicted cost {costs['single_agent_predicted']:.4f}, "
          f"realized when every copy runs it {costs['single_agent_realized']:.4f}")
    print("  equilibrium agents race the crowd and pay more than the copied plan: the equilibrium is not the social optimum")
    log, shield = AuditLog(), DistributionalRiskShield(core_policy(), n_simulations=20_000, random_seed=7)
    print("Intake: mock LLM -> OrderIntent -> desk confirmation -> halt -> shield -> participation cap")
    for case_id, email in EMAILS.items():
        confirmation = desk_confirms(email) if case_id in CONFIRMED else None
        row = run_intake(case_id, email, MockLLMOrderIntake(), log, make_base_portfolio(), shield, confirmation)
        print(f"  {case_id}  {row.status:8s} {row.rule:22s} {row.reason}")
    print(f"  audit chain verified: {log.verify()}, last row {log.rows[-1].row_id}")


if __name__ == "__main__":
    main()
