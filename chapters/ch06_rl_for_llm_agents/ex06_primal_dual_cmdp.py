"""Chapter 6, Constrained RL for Regulatory Compliance: Design Principle (Primal-Dual Training for CMDP-RL).

A Gaussian allocation policy is trained by policy-gradient steps on the Lagrangian reward R - nu c
and dual ascent on a CVaR budget, while position and turnover limits are enforced by the
projection Pi_K at every step. Notice that the iterates orbit the saddle point while their time
average meets the CVaR budget, that the risk-adjusted Lagrangian with its sign as printed ends
infeasible, and (an extension) that a multiplier on a pointwise position limit lets exploration
breach it while the projection never does. The principle names PPO or GRPO for the primal step;
this example uses a policy gradient with a group-mean baseline and no per-group standardisation,
which would reweight R against nu c across market paths.
Run: python -m chapters.ch06_rl_for_llm_agents.ex06_primal_dual_cmdp
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from agentic_spine import make_base_portfolio

ASSET = "NVDA"
_BOOK = make_base_portfolio()
_INDEX = _BOOK.symbols.index(ASSET)
SIGMA = float(np.sqrt(_BOOK.covariance_matrix[_INDEX][_INDEX]))  # daily volatility from the spine covariance
CVAR_ALPHA = 0.95  # the shield's 95% confidence level
# Illustrative, not from the text: drift, horizon, limits, budgets and training parameters.
MU = 0.004
HORIZON_DAYS = 5
TURNOVER_MAX = 0.5
COST_PER_TURNOVER = 0.0005
CVAR_BUDGET, LOOSE_CVAR_BUDGET = 0.05, 0.10
LOOSE_Q_MAX, TIGHT_Q_MAX = 1.0, 0.25
POLICY_STD = 0.1
N_GROUPS, GROUP_SIZE = 256, 16
ALPHA_THETA, ALPHA_NU, STEP_DECAY = 1.0, 1.0, 20.0
OUTER_ITERATIONS, INNER_STEPS = 300, 5  # results are time averages over the second half
N_EVAL = 20_000
SEED = 20260131

Sign = Literal["corrected", "as_printed"]


def cvar(losses: np.ndarray, alpha: float = CVAR_ALPHA) -> float:
    """CVaR_alpha as the spine's shield computes it: mean of losses at or above the alpha-quantile."""
    var = np.quantile(losses, alpha)
    return float(losses[losses >= var].mean())


def rockafellar_uryasev_cost(losses: np.ndarray, alpha: float = CVAR_ALPHA) -> np.ndarray:
    """Per-episode c = zeta + (L - zeta)^+ / (1 - alpha) at zeta = VaR; its mean is CVaR, an expectation."""
    zeta = np.quantile(losses, alpha)
    return zeta + np.maximum(losses - zeta, 0.0) / (1 - alpha)


def simulate(theta: float, noise: np.ndarray, returns: np.ndarray, q_max: float,
             project_position: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Episode return G, breach size sum (|w| - Q_max)^+ and breach-day count; turnover is always projected."""
    w_prev = np.zeros(len(noise))
    total, excess, breach_days = np.zeros(len(noise)), np.zeros(len(noise)), np.zeros(len(noise))
    for t in range(HORIZON_DAYS):
        low, high = w_prev - TURNOVER_MAX, w_prev + TURNOVER_MAX
        if project_position:
            low, high = np.maximum(low, -q_max), np.minimum(high, q_max)
        proposed = theta + POLICY_STD * noise[:, t]
        # a_t = Pi_K(a~_t), a box projection; a non-finite proposal fails closed to the previous position.
        w = np.where(np.isfinite(proposed), np.clip(proposed, low, high), w_prev)
        total += w * returns[:, t] - COST_PER_TURNOVER * np.abs(w - w_prev)
        excess += np.maximum(np.abs(w) - q_max, 0.0)
        breach_days += np.abs(w) > q_max + 1e-12
        w_prev = w
    return total, excess, breach_days


def dual_step(nu: float, g_hat: float, c_max: float, step_size: float, sign: Sign = "corrected") -> float:
    """nu <- [nu + alpha_nu (g_hat - c_max)]^+; the printed Lagrangian's inner minimization flips the sign."""
    if not all(math.isfinite(v) for v in (nu, g_hat, c_max, step_size)):
        raise ValueError("Non-finite input to the dual step; refusing to drop the constraint.")
    step = step_size * (g_hat - c_max)
    return max(0.0, nu + step if sign == "corrected" else nu - step)


@dataclass(frozen=True)
class CmdpRun:
    """Time averages over the second half of training, the CVaR range there, and position-limit breaches."""

    label: str
    c_max: float
    theta: float
    cvar: float
    cvar_low: float
    cvar_high: float
    nu: float
    nu_position: float
    expected_return: float
    training_breach_rate: float


def train_primal_dual(label: str, c_max: float, q_max: float, sign: Sign = "corrected",
                      position_limit: Literal["projection", "multiplier"] = "projection",
                      seed: int = SEED, outer_iterations: int = OUTER_ITERATIONS) -> CmdpRun:
    """princ:cmdp-rl with two timescales: alpha_nu / alpha_theta -> 0 as both step sizes decay."""
    rng = np.random.default_rng(seed)
    theta, nu, nu_position = 0.0, 0.0, 0.0
    project = position_limit == "projection"
    breach_days, steps = 0.0, 0
    history: list[tuple[float, float, float, float, float]] = []
    for m in range(outer_iterations):
        alpha_theta = ALPHA_THETA / (1 + m / STEP_DECAY) ** 0.6
        alpha_nu = ALPHA_NU / (1 + m / STEP_DECAY)
        for _ in range(INNER_STEPS):
            noise = rng.standard_normal((N_GROUPS * GROUP_SIZE, HORIZON_DAYS))
            path = MU + SIGMA * rng.standard_normal((N_GROUPS, HORIZON_DAYS))  # one market path per group
            g, excess, days = simulate(theta, noise, np.repeat(path, GROUP_SIZE, axis=0), q_max, project)
            breach_days, steps = breach_days + days.sum(), steps + days.size * HORIZON_DAYS
            cost = rockafellar_uryasev_cost(-g)
            reward = g - nu * cost if sign == "corrected" else g + nu * cost
            reward = (reward - nu_position * excess).reshape(N_GROUPS, GROUP_SIZE)
            # Group-mean baseline only: dividing by each group's std would reweight R and nu c across groups.
            adv = (reward - reward.mean(axis=1, keepdims=True)).ravel()
            theta += alpha_theta * float(np.mean(adv * noise.sum(axis=1))) / POLICY_STD
            if project:
                theta = float(np.clip(theta, -q_max, q_max))  # the policy mean is itself an admissible action
        g_eval, excess_eval, _ = simulate(theta, rng.standard_normal((N_EVAL, HORIZON_DAYS)),
                                          MU + SIGMA * rng.standard_normal((N_EVAL, HORIZON_DAYS)), q_max, project)
        g_hat = cvar(-g_eval)
        nu = dual_step(nu, g_hat, c_max, alpha_nu, sign)
        if not project:
            nu_position = dual_step(nu_position, float(excess_eval.mean()), 0.0, alpha_nu)
        history.append((theta, g_hat, nu, nu_position, float(g_eval.mean())))
    window = np.array(history[outer_iterations // 2:])
    means = window.mean(axis=0)
    return CmdpRun(label, c_max, theta=float(means[0]), cvar=float(means[1]), cvar_low=float(window[:, 1].min()),
                   cvar_high=float(window[:, 1].max()), nu=float(means[2]), nu_position=float(means[3]),
                   expected_return=float(means[4]), training_breach_rate=breach_days / steps)


def run(seed: int = SEED, outer_iterations: int = OUTER_ITERATIONS) -> list[CmdpRun]:
    """The CVaR budget binds (both signs); then a tight position limit binds (projection vs multiplier)."""
    settings = (("CVaR binds, sign corrected", CVAR_BUDGET, LOOSE_Q_MAX, "corrected", "projection"),
                ("CVaR binds, sign as printed", CVAR_BUDGET, LOOSE_Q_MAX, "as_printed", "projection"),
                ("position binds, projection", LOOSE_CVAR_BUDGET, TIGHT_Q_MAX, "corrected", "projection"),
                ("position binds, multiplier", LOOSE_CVAR_BUDGET, TIGHT_Q_MAX, "corrected", "multiplier"))
    return [train_primal_dual(label, c_max, q_max, sign, limit, seed, outer_iterations)
            for label, c_max, q_max, sign, limit in settings]


def main() -> None:
    print(f"Chapter 6 ex06: primal-dual CMDP training, {ASSET} daily vol {SIGMA:.3f} from the spine covariance")
    print(f"time averages over outer iterations {OUTER_ITERATIONS // 2}-{OUTER_ITERATIONS - 1}; "
          "CVaR range = lowest and highest iterate in that window")
    print(f"{'run':<30}{'theta':>7}{'CVaR95':>8}{'CVaR range':>13}{'c_max':>7}{'nu':>7}{'nu_pos':>8}{'E[G]':>8}"
          f"{'breaches':>9}")
    for r in run():
        print(f"{r.label:<30}{r.theta:>7.3f}{r.cvar:>8.3f}{r.cvar_low:>7.3f}-{r.cvar_high:.3f}{r.c_max:>7.2f}"
              f"{r.nu:>7.3f}{r.nu_position:>8.3f}{r.expected_return:>8.4f}{r.training_breach_rate:>9.3f}")


if __name__ == "__main__":
    main()
