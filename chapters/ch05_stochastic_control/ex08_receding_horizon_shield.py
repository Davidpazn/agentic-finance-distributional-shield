"""Chapter 5, Receding-Horizon Control and the Deployment Idiom: Definition (Receding-horizon policy).

A mock LLM planner proposes multi-step sell schedules; the deterministic core scores them with the model and a
terminal cost phi, sends only the first step through the shield, projects it if needed, logs a hash-chained
audit row and replans (Remark: Shields, MPC, and the deterministic core). Notice that phi = 0 saves the selling
for a deadline dump the shield blocks, while an Almgren-Chriss phi trades smoothly. Extensions: the mock planner,
whose candidate set sets the size of that dump; the projection, a search over evaluate(); and the window, which
shrinks to min(H, T - t) near the deadline where the Definition keeps H fixed.
Run: python -m chapters.ch05_stochastic_control.ex08_receding_horizon_shield
"""
from __future__ import annotations

import math
from contextlib import suppress
from typing import Annotated, Any, Callable, Optional

from pydantic import BaseModel, Field, ValidationError

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, RiskPolicy, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, policy_version, state_hash

from ._audit import GENESIS, content_hash, verify_chain

Phi = Callable[[float, int], float]  # a terminal cost phi(q, steps left)
# Sell AAPL from $650k to $50k within T_DEADLINE steps, planning H_WINDOW ahead; Almgren-Chriss impact ETA, risk
# aversion LAMBDA_RISK, vol SIGMA, a child-order limit, the AC urgencies the mock LLM tries. Illustrative, not from the text.
TARGET, T_DEADLINE, H_WINDOW = 50_000.0, 8, 3
ETA, LAMBDA_RISK, SIGMA, CHILD_LIMIT = 2e-8, 1e-6, 0.02, 150_000.0
KAPPA_AC, PLANNER_KAPPAS, TOL = math.sqrt(LAMBDA_RISK * SIGMA**2 / ETA), (0.01, 0.5, 1.0, 2.0, 4.0), 1e-6


def ac_schedule(X0: float, kappa: float, T: float, t: float) -> float:
    """Almgren-Chriss holdings X0 sinh(kappa (T - t)) / sinh(kappa T); kappa is the AC urgency, not a controller."""
    return X0 * math.sinh(kappa * (T - t)) / math.sinh(kappa * T)


class AgenticFinancialSystem(BaseModel):
    """Definition (Agentic financial system), M = (X, O, A, P, Psi, R, gamma, K), for this execution task.

    M is the world; the agent (rho, pi, Pi, E, M, J) is the ledger read, the planner with the core's argmax, the
    shield with its projection, the executor, the audit chain and the receding-horizon objective."""

    model_config = {"extra": "forbid", "frozen": True}

    state_space: str = "q: AAPL notional still to sell"  # X
    observation_space: str = "q read exactly from the ledger"  # O, so Psi is the identity
    action_space: tuple[float, float] = (0.0, 1_000_000.0)  # A: sell notional per step
    eta: float = ETA
    risk_aversion: float = LAMBDA_RISK
    sigma: float = SIGMA
    gamma: float = 1.0
    admissibility: RiskPolicy  # K, enforced by the shield

    def transition(self, q: float, a: float) -> float:
        """P(dq' | q, a): deterministic inventory update."""
        return q - a

    def observe(self, q: float) -> float:
        """Psi(do' | x', a): the ledger reports q exactly."""
        return q

    def reward(self, q: float, a: float) -> float:
        """R: minus temporary impact and the risk charge on the inventory left after trading."""
        return -(self.eta * a**2 + self.risk_aversion * self.sigma**2 * (q - a) ** 2)


class CandidatePlan(BaseModel):
    """A typed multi-step proposal: sell notionals for the next steps."""

    model_config = {"extra": "forbid"}

    plan_id: str
    sells: list[Annotated[float, Field(ge=0.0, allow_inf_nan=False)]] = Field(min_length=1)
    rationale: str


class MockLLMPlanner:
    """mock LLM: deterministic stand-in for a language-model planner; it proposes, it never decides."""

    def propose(self, q: float, t: int) -> list[dict[str, Any]]:
        """Raw candidate plans for the next min(H, T - t) steps, as a model would emit them."""
        steps = min(H_WINDOW, T_DEADLINE - t)
        plans = []
        for mult in PLANNER_KAPPAS:
            path = [ac_schedule(q, mult * KAPPA_AC, T_DEADLINE - t, j) for j in range(steps + 1)]
            plans.append({"plan_id": f"ac-x{mult:g}", "sells": [path[j] - path[j + 1] for j in range(steps)],
                          "rationale": f"Almgren-Chriss schedule at {mult:g}x urgency"})
        last = q if t + steps == T_DEADLINE else 0.0
        plans.append({"plan_id": "wait", "sells": [0.0] * (steps - 1) + [last], "rationale": "wait for a better price"})
        return plans


def phi_zero(q: float, steps_left: int) -> float:
    """Myopic terminal cost; only the deadline constraint q_T = 0 remains."""
    return 0.0 if steps_left > 0 or q <= TOL else -math.inf


def phi_almgren_chriss(q: float, steps_left: int) -> float:
    """Terminal cost from the AC value-to-go, -eta kappa q^2 coth(kappa tau), with the same deadline constraint."""
    return phi_zero(q, 0) if steps_left == 0 else -ETA * KAPPA_AC * q**2 / math.tanh(KAPPA_AC * steps_left)


def plan_value(env: AgenticFinancialSystem, plan: CandidatePlan, q: float, t: int, phi: Phi) -> float:
    """sum_k gamma^k r(x_{t+k}, u_{t+k}) + gamma^H phi(x_{t+H}); overselling or not fitting the window is infeasible."""
    if len(plan.sells) != min(H_WINDOW, T_DEADLINE - t):
        return -math.inf
    value = 0.0
    for k, a in enumerate(plan.sells):
        if a > q + TOL:
            return -math.inf
        value, q = value + env.gamma**k * env.reward(q, a), env.transition(q, a)
    return value + env.gamma ** len(plan.sells) * phi(q, T_DEADLINE - t - len(plan.sells))


def project(shield: DistributionalRiskShield, portfolio: PortfolioState, a: float, tol: float = 100.0) -> float:
    """Largest admissible SELL AAPL notional <= a, by bisection over evaluate() (the shield has no projection API)."""
    lo, hi = 0.0, a
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        probe = ProposedAction(symbol="AAPL", side="SELL", notional_value=mid, rationale="projection")
        lo, hi = (mid, hi) if shield.evaluate(probe, portfolio).status == "allow" else (lo, mid)
    return lo


def core_step(env: AgenticFinancialSystem, shield: DistributionalRiskShield, portfolio: PortfolioState,
              q: float, t: int, planner: MockLLMPlanner, phi: Phi) -> dict[str, Any]:
    """One receding-horizon step: argmax over plans, first action only, shield, optional projection.

    The row keeps the verdict on the proposed step and the verdict that authorises what executes. When no positive
    size is admissible the projection is the zero trade, so the step holds; escalation is reserved for the shield's
    own escalate and for inventory left at the deadline."""
    out: dict[str, Any] = {"plan_id": None, "proposed": 0.0, "proposed_status": "", "proposed_reason": "",
                           "proposal_hash": "", "executed": 0.0, "action_hash": "", "n_candidates": 0,
                           "status": "reject", "route": "hold"}
    if t == T_DEADLINE:  # anything left at the deadline is a human's call
        return {**out, "status": "escalate" if q > TOL else "allow", "route": "escalate" if q > TOL else "done",
                "reason": f"${q:,.0f} left at the deadline" if q > TOL else "target reached"}
    try:
        plans = []
        for raw in planner.propose(q, t):
            with suppress(ValidationError):  # a malformed plan never reaches the argmax
                plans.append(CandidatePlan(**raw))
        out["n_candidates"], values = len(plans), [plan_value(env, p, q, t, phi) for p in plans]
        if not plans or not math.isfinite(max(values)):
            return {**out, "reason": "no valid, feasible plan; holding"}
        best = plans[values.index(max(values))]
        proposal = ProposedAction(symbol="AAPL", side="SELL", notional_value=best.sells[0], rationale=best.rationale)
        verdict, proposal_hash = shield.evaluate(proposal, portfolio), content_hash(proposal.model_dump(mode="json"))
        out.update(plan_id=best.plan_id, proposed=best.sells[0], proposed_status=verdict.status, status=verdict.status,
                   proposed_reason=verdict.reason, reason=verdict.reason, proposal_hash=proposal_hash)
        if verdict.status == "escalate":  # a human decides; nothing executes autonomously
            return {**out, "route": "escalate"}
        if verdict.status == "allow":
            moves = best.sells[0] > TOL
            return {**out, "executed": best.sells[0], "action_hash": proposal_hash if moves else "",
                    "route": "execute" if moves else "hold"}
        a = project(shield, portfolio, best.sells[0])
        if a <= 0:
            return out
        rewritten = ProposedAction(symbol="AAPL", side="SELL", notional_value=a, rationale="projected onto A_safe")
        second = shield.evaluate(rewritten, portfolio)  # the rewrite goes back through evaluate()
        out.update(status=second.status, reason=second.reason)
        if second.status == "allow":
            return {**out, "executed": a, "action_hash": content_hash(rewritten.model_dump(mode="json")), "route": "project"}
        return {**out, "route": "escalate" if second.status == "escalate" else "hold"}
    except Exception as err:  # fail closed: a failing planner or check holds the position
        return {**out, "status": "reject", "route": "hold", "reason": f"failed closed on {type(err).__name__}: {err}"}


def run_episode(phi: Phi, planner: Optional[MockLLMPlanner] = None,
                n_simulations: int = DEFAULT_N_SIMS) -> list[dict[str, Any]]:
    """Plan, take the first safe step, observe, replan; returns the hash-chained audit rows."""
    policy = core_policy().model_copy(update={"desk_risk_limit": CHILD_LIMIT, "name": "Execution child-order policy"})
    env, planner = AgenticFinancialSystem(admissibility=policy), planner or MockLLMPlanner()
    shield = DistributionalRiskShield(policy, n_simulations=n_simulations, random_seed=DEFAULT_SEED)
    portfolio, prev, rows = make_base_portfolio(), GENESIS, []
    q = portfolio.current_exposure["AAPL"] - TARGET
    run_id = "rhc-" + content_hash({"phi": phi.__name__, "policy": policy_version(policy), "T": T_DEADLINE})[:12]
    for t in range(T_DEADLINE + 1):
        step = core_step(env, shield, portfolio, q, t, planner, phi)
        row = {"run_id": run_id, "t": t, "phi": phi.__name__, **step, "cost": -env.reward(q, step["executed"]),
               "inventory_after": env.transition(q, step["executed"]), "state_hash": state_hash(portfolio),
               "policy_version": policy_version(policy), "prev_hash": prev}
        q = env.observe(row["inventory_after"])
        portfolio = portfolio.model_copy(update={"current_exposure": dict(portfolio.current_exposure, AAPL=TARGET + q)})
        row["row_hash"] = prev = content_hash(row)
        rows.append(row)
    return rows


def main() -> None:
    """Print both episodes step by step, with the chain and replay checks."""
    for phi in (phi_zero, phi_almgren_chriss):
        rows = run_episode(phi)
        print(f"phi = {phi.__name__}: sell 600,000 AAPL in {T_DEADLINE} steps, H={H_WINDOW}, child limit {CHILD_LIMIT:,.0f},"
              " planner: mock LLM")
        for r in rows:
            print(f"  t={r['t']} best={str(r['plan_id']):8s} proposed={r['proposed']:9,.0f} {r['proposed_status']:6s}"
                  f" {r['route']:8s} executed={r['executed']:9,.0f} {r['status']:8s} left={r['inventory_after']:9,.0f}"
                  f"  {(r['proposed_reason'] or r['reason'])[:52]}")
        print(f"  cost={sum(r['cost'] for r in rows):,.0f}  chain verifies: {verify_chain(rows)}"
              f"  replay identical: {[r['row_hash'] for r in rows] == [r['row_hash'] for r in run_episode(phi)]}")


if __name__ == "__main__":
    main()
