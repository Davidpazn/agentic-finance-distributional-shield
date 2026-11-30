"""Chapter 2, Constraints, Shields, and Robustness: Theorem (Lagrangian duality) (thm:lagrangian).

A two-regime trading CMDP (Definition, CMDP) solved exactly as a linear program over discounted
occupancy measures: the risk constraint binds at the multiplier lambda*, with a randomised policy.
As Remark (Soft vs. hard) says, a penalty fixed in advance gives no feasibility guarantee. Extension:
dual ascent looks for lambda*, but each greedy policy is deterministic, so the iterates oscillate
between an infeasible and an over-cautious policy. The averaged cost and reward converge; the
averaged multiplier stays within about one step of lambda*, and the output says so.
Run: python -m chapters.ch02_foundations.ex06_soft_hard_constraints
"""
from __future__ import annotations

import itertools
from typing import Optional

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize_scalar

# illustrative, not from the text: two market regimes and three position sizes; expected P&L r and a
# tail-risk cost c per period ($k); regime transitions that larger trades push toward stress; the
# discount, the start state, the risk budget d, the soft penalties tried, and the dual-ascent step
STATES, ACTIONS = ("calm", "stressed"), ("small", "medium", "large")
REWARD = np.array([[1.0, 1.8, 2.4], [0.2, 0.1, -0.6]])
COST = np.array([[0.2, 0.6, 1.2], [0.5, 1.5, 3.0]])
TO_STRESSED, TO_CALM = np.array([0.10, 0.15, 0.25]), np.array([0.5, 0.4, 0.3])
GAMMA, MU0 = 0.9, np.array([1.0, 0.0])
BUDGET = 5.0
SOFT_LAMBDAS = (0.0, 1.0, 2.0)
STEP, N_ITERATES = 0.05, 3_000

P = np.zeros((2, 3, 2))  # P[s, a, s']
P[0, :, 1], P[0, :, 0] = TO_STRESSED, 1.0 - TO_STRESSED
P[1, :, 0], P[1, :, 1] = TO_CALM, 1.0 - TO_CALM


def occupancy(policy: np.ndarray) -> np.ndarray:
    """rho(s, a) = sum_t gamma^t P(s_t = s, a_t = a) for a stationary policy pi(a | s)."""
    p_pi = np.einsum("sa,sat->st", policy, P)
    state = np.linalg.solve((np.eye(2) - GAMMA * p_pi).T, MU0)
    return state[:, None] * policy


def reward_and_cost(rho: np.ndarray) -> tuple[float, float]:
    """E sum gamma^t r and E sum gamma^t c, both linear in the occupancy measure."""
    return float((rho * REWARD).sum()), float((rho * COST).sum())


def greedy(lam: float) -> np.ndarray:
    """A deterministic optimal policy for the penalised reward r - lambda c, by policy iteration."""
    policy = np.eye(3)[[0, 0]]
    for _ in range(100):
        p_pi = np.einsum("sa,sat->st", policy, P)
        v = np.linalg.solve(np.eye(2) - GAMMA * p_pi, ((REWARD - lam * COST) * policy).sum(axis=1))
        q = REWARD - lam * COST + GAMMA * P @ v
        current = policy.argmax(axis=1)
        keep = q[np.arange(2), current] >= q.max(axis=1) - 1e-12  # keep a tied action: no cycling
        new = np.eye(3)[np.where(keep, current, q.argmax(axis=1))]
        if np.array_equal(new, policy):
            return policy
        policy = new
    raise RuntimeError("policy iteration did not converge")


def solve_cmdp(budget: float = BUDGET) -> Optional[tuple[float, float, np.ndarray]]:
    """Exact CMDP: max sum rho r over occupancy measures with sum rho c <= d. Returns (V*, lambda*, rho*),
    or None when no policy meets the budget (fail closed: nothing is deployed)."""
    flow = np.zeros((2, 6))
    for s, a in itertools.product(range(2), range(3)):
        flow[s, 3 * s + a] += 1.0
        flow[:, 3 * s + a] -= GAMMA * P[s, a]
    result = linprog(-REWARD.ravel(), A_ub=COST.ravel()[None, :], b_ub=[budget], A_eq=flow, b_eq=MU0,
                     bounds=(0, None), method="highs")
    if result.status != 0:
        return None
    return float(-result.fun), float(-result.ineqlin.marginals[0]), result.x.reshape(2, 3)


def dual(lam: float, budget: float = BUDGET) -> float:
    """g(lambda) = max_pi [R(pi) - lambda C(pi)] + lambda d; strong duality makes min g = V*."""
    r, c = reward_and_cost(occupancy(greedy(lam)))
    return r - lam * c + lam * budget


def dual_ascent(budget: float = BUDGET, step: float = STEP, n: int = N_ITERATES) -> pd.DataFrame:
    """Extension: lambda <- max(0, lambda + step (C(pi_lambda) - d)), one row per iterate with its greedy policy."""
    lam, rows = 0.0, []
    for k in range(n):
        r, c = reward_and_cost(occupancy(greedy(lam)))
        rows.append({"k": k, "lambda": lam, "reward": r, "cost": c})
        lam = max(0.0, lam + step * (c - budget))
    return pd.DataFrame(rows)


def describe(policy: np.ndarray) -> str:
    """'calm: medium 0.75, small 0.25; stressed: small' style text for a policy."""
    return "; ".join(f"{s}: " + ", ".join(f"{a}" + (f" {p:.2f}" if p < 1 else "") for a, p in
                                         sorted(zip(ACTIONS, row), key=lambda x: -x[1]) if p > 1e-9)
                     for s, row in zip(STATES, policy))


def comparison(budget: float = BUDGET) -> pd.DataFrame:
    """Soft penalties, the best deterministic feasible policy, the exact LP, and averaged dual ascent."""
    rows = []
    for lam in SOFT_LAMBDAS:
        policy = greedy(lam)
        rows.append(("soft penalty, fixed lambda", lam, describe(policy), *reward_and_cost(occupancy(policy))))
    deterministic = [np.eye(3)[list(acts)] for acts in itertools.product(range(3), repeat=2)]
    feasible = [p for p in deterministic if reward_and_cost(occupancy(p))[1] <= budget]
    best = max(feasible, key=lambda p: reward_and_cost(occupancy(p))[0])
    rows.append(("best deterministic feasible", float("nan"), describe(best), *reward_and_cost(occupancy(best))))
    v_star, lam_star, rho = solve_cmdp(budget)
    rows.append(("hard: exact LP at lambda*", lam_star, describe(rho / rho.sum(axis=1, keepdims=True)),
                 *reward_and_cost(rho)))
    iterates = dual_ascent(budget)
    rows.append((f"hard: dual ascent, mean of {len(iterates):,} iterates", iterates["lambda"].mean(),
                 "mixture of the iterates' policies", iterates["reward"].mean(), iterates["cost"].mean()))
    table = pd.DataFrame(rows, columns=["method", "lambda", "policy", "reward", "cost"])
    table["feasible"] = table["cost"] <= budget + 1e-9
    return table


def main() -> None:
    v_star, lam_star, _ = solve_cmdp()
    print(f"CMDP: {len(STATES)} regimes x {len(ACTIONS)} sizes, gamma = {GAMMA}, discounted risk budget d = {BUDGET}")
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(comparison().to_string(index=False, float_format="{:.4f}".format))
    iterates = dual_ascent()
    tail = iterates.tail(8)
    print(f"Dual ascent does not settle: its last iterates are lambda = {', '.join(f'{x:.3f}' for x in tail['lambda'])},"
          f" with costs alternating between {tail['cost'].max():.3f} and {tail['cost'].min():.3f}. After"
          f" {len(iterates):,} iterates the mean cost is {iterates['cost'].mean() - BUDGET:+.3f} from d and the mean"
          f" reward {iterates['reward'].mean() - v_star:+.3f} from V*, both shrinking like 1/n; the mean lambda,"
          f" {iterates['lambda'].mean() - lam_star:+.3f} from lambda*, stays within about one step ({STEP}) of it.")
    best = minimize_scalar(dual, bounds=(0.0, 5.0), method="bounded", options={"xatol": 1e-10})
    print(f"Strong duality: min over lambda of g(lambda) = {best.fun:.4f} at lambda = {best.x:.4f}; "
          f"LP V* = {v_star:.4f} at lambda* = {lam_star:.4f}.")


if __name__ == "__main__":
    main()
