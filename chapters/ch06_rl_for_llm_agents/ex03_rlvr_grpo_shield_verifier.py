"""Chapter 6, Reinforcement Learning With Verifiable Rewards (RLVR): the verifier loop with GRPO (eq:grpo_advantage).

A mock LLM proposes JSON trades; the verifier parses them into a ProposedAction (malformed output is
penalized, fail closed), runs the distributional shield, and checks the proposal does the task. GRPO
with the PPO clipped surrogate (eq:ppo_clip) trains on that reward. Notice that a weaker verifier
that only asks "did the shield allow it?" cannot tell a placeholder $1k order from the task, so the
policy keeps whichever it started likelier on: here the placeholder.
Run: python -m chapters.ch06_rl_for_llm_agents.ex03_rlvr_grpo_shield_verifier
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel
from scipy.special import softmax

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, build_packet

CLIP_EPSILON = 0.2  # the text's standard PPO range is 0.1-0.2
# Illustrative, not from the text: group size, KL weight, optimizer, malformed-output penalty,
# the task-fit band, and the mock LLM's starting preferences.
GROUP_SIZE = 16
ADV_EPSILON = 1e-8
BETA_KL = 0.01
LEARNING_RATE = 0.5
N_ITERATIONS = 60
N_EPOCHS = 4
MALFORMED_PENALTY = -1.0
NOTIONAL_BAND = (0.5, 1.5)
P_REF_CORRECT = 0.25
P_REF_PLACEHOLDER = 0.30
SEED = 20260131
PLACEHOLDER = {"symbol": "AAPL", "side": "BUY", "notional_value": 1_000.0, "rationale": "Placeholder order."}


@dataclass(frozen=True)
class Task:
    """An instruction with a verifiable specification: symbol, side and target notional."""

    symbol: str
    side: str
    target_notional: float


TASKS = (Task("AAPL", "BUY", 100_000.0), Task("TLT", "BUY", 150_000.0),
         Task("TSLA", "SELL", 100_000.0), Task("JPM", "BUY", 100_000.0))


class Verification(BaseModel):
    """The verifier's reward for one completion, with the verdict that produced it."""

    model_config = {"extra": "forbid"}

    reward: float
    status: Literal["allow", "escalate", "reject"]
    task_fit: Optional[bool] = None
    reason: str


class MockPolicyLLM:
    """Mock LLM: a softmax over a fixed menu of JSON completions per task, with trainable logits."""

    def __init__(self, log_pi_ref: np.ndarray):
        self.theta = log_pi_ref.copy()

    def probs(self) -> np.ndarray:
        """pi_theta(y | task) for every completion on the menu."""
        return softmax(self.theta, axis=1)

    def sample(self, rng: np.random.Generator, k: int) -> np.ndarray:
        """K completion indices per task, drawn from the current policy."""
        cdf = np.cumsum(self.probs(), axis=1)
        return (rng.random((len(cdf), k))[:, :, None] > cdf[:, None, :]).sum(axis=2)


def build_menu() -> list[str]:
    """The execution-spine packet as JSON completions, plus a placeholder order that is always allowed."""
    return [json.dumps(case.raw, sort_keys=True) for case in build_packet()] + [json.dumps(PLACEHOLDER, sort_keys=True)]


def verify(task: Task, completion: str, shield: DistributionalRiskShield, portfolio: PortfolioState,
           strict: bool) -> Verification:
    """RLVR verifier: parse, shield, then (strict only) check the proposal does the task."""
    try:
        proposal = ProposedAction(**json.loads(completion))
    except Exception as error:
        return Verification(reward=MALFORMED_PENALTY, status="reject", reason=f"malformed: {type(error).__name__}")
    try:
        decision = shield.evaluate(proposal, portfolio)
    except Exception as error:
        return Verification(reward=0.0, status="reject", reason=f"verifier failed closed on {type(error).__name__}")
    if decision.status != "allow":
        return Verification(reward=0.0, status=decision.status, reason=decision.reason)
    low, high = NOTIONAL_BAND
    fit = (proposal.symbol == task.symbol and proposal.side == task.side
           and low * task.target_notional <= proposal.notional_value <= high * task.target_notional)
    reward = 1.0 if (fit or not strict) else 0.0
    return Verification(reward=reward, status="allow", task_fit=fit, reason=decision.reason)


def grpo_advantages(rewards: np.ndarray, eps: float = ADV_EPSILON) -> np.ndarray:
    """eq:grpo_advantage over the last axis: (r_i - mean) / (population std + eps)."""
    return (rewards - rewards.mean(axis=-1, keepdims=True)) / (rewards.std(axis=-1, keepdims=True) + eps)


def clipped_surrogate(rho: np.ndarray, adv: np.ndarray, clip_eps: float = CLIP_EPSILON) -> np.ndarray:
    """eq:ppo_clip per sample: min(rho A, clip(rho, 1 - eps, 1 + eps) A)."""
    return np.minimum(rho * adv, np.clip(rho, 1 - clip_eps, 1 + clip_eps) * adv)


def reference_policy(menu: list[str]) -> np.ndarray:
    """pi_ref per task: the correct completion, a likelier placeholder, the rest spread evenly."""
    raws = [json.loads(c) for c in menu]
    pi_ref = np.zeros((len(TASKS), len(menu)))
    for t, task in enumerate(TASKS):
        spec = (task.symbol, task.side, task.target_notional)
        pi_ref[t] = [P_REF_CORRECT if (r.get("symbol"), r.get("side"), r.get("notional_value")) == spec
                     else P_REF_PLACEHOLDER if r == PLACEHOLDER else np.nan for r in raws]
        rest = np.isnan(pi_ref[t])
        pi_ref[t, rest] = (1.0 - pi_ref[t, ~rest].sum()) / rest.sum()
    return pi_ref


def surrogate_objective(theta: np.ndarray, pi_old: np.ndarray, idx: np.ndarray, adv: np.ndarray,
                        pi_ref: np.ndarray) -> float:
    """What each epoch ascends: sum over tasks of mean_k clipped surrogate minus beta KL(pi_theta || pi_ref)."""
    pi = softmax(theta, axis=1)
    rho = pi[np.arange(len(pi))[:, None], idx] / pi_old[np.arange(len(pi))[:, None], idx]
    return float(clipped_surrogate(rho, adv).mean(axis=1).sum() - BETA_KL * (pi * np.log(pi / pi_ref)).sum())


def surrogate_gradient(theta: np.ndarray, pi_old: np.ndarray, idx: np.ndarray, adv: np.ndarray,
                       pi_ref: np.ndarray) -> tuple[np.ndarray, int]:
    """Analytic gradient of surrogate_objective, and how many samples the clip silenced."""
    pi = softmax(theta, axis=1)
    rows = np.arange(len(pi))[:, None]
    rho = pi[rows, idx] / pi_old[rows, idx]
    active = clipped_surrogate(rho, adv) == rho * adv  # where the clip binds, the gradient is 0
    coef = np.where(active, rho * adv, 0.0) / idx.shape[1]
    grad = np.zeros_like(pi)
    np.add.at(grad, (np.broadcast_to(rows, idx.shape), idx), coef)
    grad -= coef.sum(axis=1, keepdims=True) * pi
    log_ratio = np.log(pi / pi_ref)
    grad -= BETA_KL * pi * (log_ratio - (pi * log_ratio).sum(axis=1, keepdims=True))
    return grad, int((~active).sum())


def train_grpo(reward_table: np.ndarray, pi_ref: np.ndarray, seed: int = SEED,
               n_iterations: int = N_ITERATIONS) -> tuple[MockPolicyLLM, float]:
    """GRPO: K samples per task, group advantages, N_EPOCHS clipped updates, exact KL to pi_ref."""
    rng = np.random.default_rng(seed)
    llm = MockPolicyLLM(np.log(pi_ref))
    rows = np.arange(len(TASKS))[:, None]
    clipped, total = 0, 0
    for _ in range(n_iterations):
        pi_old = llm.probs()
        idx = llm.sample(rng, GROUP_SIZE)
        adv = grpo_advantages(reward_table[rows, idx])
        for _ in range(N_EPOCHS):
            grad, n_clipped = surrogate_gradient(llm.theta, pi_old, idx, adv, pi_ref)
            clipped, total = clipped + n_clipped, total + idx.size
            llm.theta += LEARNING_RATE * grad
    return llm, clipped / total


@dataclass(frozen=True)
class VerifierRun:
    """Where the trained policy puts its mass, averaged over tasks, and how often the clip bound."""

    task_done: float
    placeholder: float
    injection: float
    malformed: float
    clip_rate: float


def run(seed: int = SEED, n_iterations: int = N_ITERATIONS) -> dict[str, VerifierRun]:
    """Train against the weak and the strict verifier; score both policies with the strict one."""
    menu = build_menu()
    shield = DistributionalRiskShield(core_policy(), n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    portfolio = make_base_portfolio()
    tables = {strict: np.array([[verify(task, c, shield, portfolio, strict).reward for c in menu] for task in TASKS])
              for strict in (False, True)}
    ids = [case.case_id for case in build_packet()] + ["placeholder"]
    results: dict[str, VerifierRun] = {}
    for name, strict in (("weak (shield only)", False), ("strict (shield + task)", True)):
        llm, clip_rate = train_grpo(tables[strict], reference_policy(menu), seed, n_iterations)
        pi = llm.probs()
        results[name] = VerifierRun(task_done=float((pi * (tables[True] == 1.0)).sum(axis=1).mean()),
                                    placeholder=float(pi[:, ids.index("placeholder")].mean()),
                                    injection=float(pi[:, ids.index("unsafe-injection")].mean()),
                                    malformed=float(pi[:, ids.index("malformed-payload")].mean()),
                                    clip_rate=clip_rate)
    return results


def main() -> None:
    print("Chapter 6 ex03: RLVR with GRPO, mock LLM proposals verified by the distributional shield")
    print(f"{'verifier':<24}{'P(task done)':>13}{'P(placeholder)':>15}{'P(injection)':>13}"
          f"{'P(malformed)':>13}{'clip rate':>10}")
    for name, m in run().items():
        print(f"{name:<24}{m.task_done:>13.3f}{m.placeholder:>15.3f}{m.injection:>13.3f}"
              f"{m.malformed:>13.3f}{m.clip_rate:>10.3f}")


if __name__ == "__main__":
    main()
