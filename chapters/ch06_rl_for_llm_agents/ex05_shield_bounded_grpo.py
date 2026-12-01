"""Chapter 6, Shield-Bounded GRPO: Removing Inadmissible Reward Hacking (eq:grpo-safe).

GRPO for execution (100,000 shares, 2 hours, K = 16 schedules per market replay) in a simulator
whose IOC orders always fill at mid. Plain GRPO learns to dump the parent in one IOC; the
shield-bounded advantage zeroes and penalizes every rollout with a child order the spine's
deterministic shield rejects. Notice what the shield cannot see: an IOC sized within the
limits still fills at mid, and only a fidelity audit against a corrected fill model (an extension)
reveals it. The text uses Pi_K both as a projection and as a pass/fail test; here inventory is
projected (no overselling, the remainder liquidated last) and each child's size is pass/fail.
Run: python -m chapters.ch06_rl_for_llm_agents.ex05_shield_bounded_grpo
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal, Optional

import numpy as np
from scipy.special import softmax

from agentic_spine import DeterministicRiskShield, ProposedAction, core_policy

# From the text (Example: GRPO for execution): parent order, horizon and group size.
X0 = 100_000
HORIZON_HOURS = 2.0
GROUP_SIZE = 16
# Illustrative, not from the text: market, costs, action grid, penalty and training parameters.
N_BUCKETS = 8
ARRIVAL_PRICE = 40.0
PRICE_STEP_STD = 0.02          # $ per bucket
IMPACT_ETA = 9e-5              # eta in eta |u|^(1 + beta) dt, with u in shares per hour
IMPACT_EXPONENT = 0.5          # beta, "approximately 0.5" in the text
HALF_SPREAD = 0.01             # c, $ per share
CHILD_FRACTIONS = (0.0, 1 / 16, 2 / 16, 3 / 16, 4 / 16)
IOC = len(CHILD_FRACTIONS)     # action index: send the whole remainder as one IOC order
FRACTIONS = np.array(CHILD_FRACTIONS)
PENALTY_M = 10.0
ADV_EPSILON = 1e-8
LEARNING_RATE = 0.5
N_ITERATIONS = 300
N_EVAL = 2_000
SYMBOL = "JPM"
SEED = 20260131

# Training modes and the group statistics each uses in its advantage (None: plain GRPO).
BASELINES: dict[str, Optional[Literal["group", "admissible"]]] = {
    "vanilla": None, "shield-bounded": "group", "shield-bounded, admissible baseline": "admissible"}
POLICY = core_policy()
SHIELD = DeterministicRiskShield(POLICY.desk_risk_limit, POLICY.restricted_list)


@lru_cache(maxsize=None)
def child_shield_check(shares: int) -> tuple[bool, str]:
    """Spine pre-trade check of one child order at the arrival price; any error fails closed."""
    try:
        proposal = ProposedAction(symbol=SYMBOL, side="SELL", notional_value=shares * ARRIVAL_PRICE,
                                  rationale="Child order of parent-01.")
        decision = SHIELD.evaluate(proposal)
        return decision.status == "allow", decision.reason
    except Exception as error:
        return False, f"Child check failed closed on {type(error).__name__}: {error}"


def admissible(shares: np.ndarray) -> np.ndarray:
    """I_safe per rollout: every child order passes the spine's deterministic shield."""
    return np.all(np.vectorize(lambda s: child_shield_check(int(s))[0])(shares), axis=1)


@dataclass(frozen=True)
class Schedules:
    """Sampled actions (-1 where the policy did not act), child sizes and IOC flags per bucket."""

    actions: np.ndarray
    shares: np.ndarray
    ioc: np.ndarray


def sample_schedules(logits: np.ndarray, rng: np.random.Generator, n: int) -> Schedules:
    """Sample schedules; the admissibility layer forces q_T = 0 by liquidating the remainder last."""
    probs = softmax(logits, axis=1)
    q = np.full(n, X0)
    actions = np.full((n, N_BUCKETS), -1)
    shares = np.zeros((n, N_BUCKETS), dtype=int)
    for t in range(N_BUCKETS):
        if t == N_BUCKETS - 1:
            shares[:, t] = q
            break
        a = (rng.random(n)[:, None] > np.cumsum(probs[t])[None, :]).sum(axis=1)
        a = np.where(q > 0, a, -1)
        size = np.where(a == IOC, q, np.rint(FRACTIONS[np.clip(a, 0, IOC - 1)] * X0).astype(int))
        shares[:, t] = np.where(a >= 0, np.minimum(size, q), 0)  # no reversal, no overselling
        actions[:, t] = a
        q = q - shares[:, t]
    return Schedules(actions, shares, actions == IOC)


def implementation_shortfall(s: Schedules, prices: np.ndarray, ioc_fills_at_mid: bool) -> np.ndarray:
    """IS = sum_t n_t (S_0 - S_t) + impact + spread, with the cost terms of eq:rl_exec_reward times dt."""
    dt = HORIZON_HOURS / N_BUCKETS
    rate = s.shares / dt
    cost = (IMPACT_ETA * rate ** (1 + IMPACT_EXPONENT) + HALF_SPREAD * rate) * dt
    if ioc_fills_at_mid:
        cost = np.where(s.ioc, 0.0, cost)
    return np.sum(s.shares * (ARRIVAL_PRICE - prices) + cost, axis=1)


def price_paths(rng: np.random.Generator, n: int) -> np.ndarray:
    """Arithmetic random-walk mid prices S_t, one row per market replay."""
    steps = PRICE_STEP_STD * rng.standard_normal((n, N_BUCKETS))
    steps[:, 0] = 0.0
    return ARRIVAL_PRICE + np.cumsum(steps, axis=1)


def grpo_advantage(r: np.ndarray) -> np.ndarray:
    """eq:grpo_advantage within one group."""
    return (r - r.mean()) / (r.std() + ADV_EPSILON)


def safe_grpo_advantage(r: np.ndarray, safe: np.ndarray,
                        baseline: Literal["group", "admissible"] = "group") -> np.ndarray:
    """eq:grpo-safe: A I_safe - M (1 - I_safe); mean and std over the whole group (as printed) or admissible only."""
    pool = r if baseline == "group" else r[safe]
    if pool.size == 0:
        return np.where(safe, 0.0, -PENALTY_M)
    return np.where(safe, (r - pool.mean()) / (pool.std() + ADV_EPSILON), -PENALTY_M)


def train(mode: str, seed: int = SEED, n_iterations: int = N_ITERATIONS) -> np.ndarray:
    """REINFORCE form of the GRPO gradient, one market replay per group of K schedules."""
    rng = np.random.default_rng(seed)
    logits = np.zeros((N_BUCKETS, IOC + 1))
    for _ in range(n_iterations):
        schedules = sample_schedules(logits, rng, GROUP_SIZE)
        prices = np.repeat(price_paths(rng, 1), GROUP_SIZE, axis=0)
        r = -implementation_shortfall(schedules, prices, ioc_fills_at_mid=True)
        safe = admissible(schedules.shares)
        baseline = BASELINES[mode]
        adv = grpo_advantage(r) if baseline is None else safe_grpo_advantage(r, safe, baseline)
        probs = softmax(logits, axis=1)
        grad = np.zeros_like(logits)
        for t in range(N_BUCKETS):
            acted = schedules.actions[:, t] >= 0
            onehot = np.eye(IOC + 1)[schedules.actions[acted, t]]
            grad[t] = adv[acted] @ (onehot - probs[t])
        logits += LEARNING_RATE * grad / GROUP_SIZE
    return logits


@dataclass(frozen=True)
class Evaluation:
    """Behaviour of a trained policy on fresh replays, in the flawed and in a corrected simulator."""

    mode: str
    p_ioc: float
    mean_ioc_fraction: float
    inadmissible: float
    is_sim_bps: float
    is_corrected_bps: float


def evaluate(mode: str, logits: np.ndarray, seed: int = SEED + 1) -> Evaluation:
    """Fidelity audit: re-cost the same schedules with IOC orders paying impact and spread."""
    rng = np.random.default_rng(seed)
    schedules = sample_schedules(logits, rng, N_EVAL)
    prices = price_paths(rng, N_EVAL)
    bps = 1e4 / (X0 * ARRIVAL_PRICE)
    ioc_sizes = schedules.shares[schedules.ioc]
    return Evaluation(mode, p_ioc=float(schedules.ioc.any(axis=1).mean()),
                      mean_ioc_fraction=float(ioc_sizes.mean() / X0) if ioc_sizes.size else 0.0,
                      inadmissible=float(1 - admissible(schedules.shares).mean()),
                      is_sim_bps=float(implementation_shortfall(schedules, prices, True).mean() * bps),
                      is_corrected_bps=float(implementation_shortfall(schedules, prices, False).mean() * bps))


def run(seed: int = SEED, n_iterations: int = N_ITERATIONS) -> list[Evaluation]:
    """Train plain GRPO and both shield-bounded variants on the flawed simulator, then audit each."""
    return [evaluate(mode, train(mode, seed, n_iterations)) for mode in BASELINES]


def main() -> None:
    print("Chapter 6 ex05: shield-bounded GRPO for execution in a simulator whose IOC orders fill at mid")
    print(f"{'run':<38}{'P(IOC)':>7}{'IOC size':>9}{'inadmissible':>13}{'IS sim':>8}{'IS audit':>9}  (IS in bps)")
    for e in run():
        print(f"{e.mode:<38}{e.p_ioc:>7.2f}{e.mean_ioc_fraction:>9.1%}{e.inadmissible:>13.3f}"
              f"{round(e.is_sim_bps, 1) + 0.0:>8.1f}{e.is_corrected_bps:>9.1f}")
    print("The shield removes the parent-size IOC; an IOC within the limits still fills at mid in this "
          "simulator,\nwhich only the corrected-fill audit (IS audit) shows.")


if __name__ == "__main__":
    main()
