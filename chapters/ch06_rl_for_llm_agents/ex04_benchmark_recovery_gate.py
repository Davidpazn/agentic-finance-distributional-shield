"""Chapter 6, Reward Design for Financial Objectives: Design Principle (Benchmark-Recovery Gate) (princ:ac-recovery).

Trains a stochastic execution policy by policy gradient in the simplified simulator of the gate
(linear impact, no alpha, constant volatility, no spread) and measures its mean deviation from the
Almgren-Chriss schedule. Notice that the time-step-consistent reward passes the 2% gate while the
reward as printed converges to a different schedule and is halted (here dt = 1/12 hour; the two
forms coincide only when dt = 1).
Run: python -m chapters.ch06_rl_for_llm_agents.ex04_benchmark_recovery_gate
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from pydantic import BaseModel

# From the text: the gate's tolerances, and the parent order and horizon of the GRPO-for-execution example.
GATE_MAX_DEVIATION = 0.02
CONVERGENCE_TOL = 1e-3
CONVERGENCE_CHECKPOINTS = 5
X0 = 100_000.0
HORIZON_HOURS = 2.0
# Illustrative, not from the text: grid, market, risk aversion and training parameters.
N_STEPS = 24
SIGMA = 0.40           # price volatility, $ per sqrt(hour)
ETA = 1e-7             # linear temporary impact, $ per (share per hour) per share
RISK_AVERSION = 1e-6   # lambda in the holding-risk penalty, per $
GROUP_SIZE = 64
NOISE_STD = 0.05       # policy noise, in units of the TWAP rate
LEARNING_RATE = 0.02
CHECKPOINT_EVERY = 25
MAX_ITERATIONS = 4_000
SEED = 20260131

RewardFn = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


def ac_schedule(x0: float, kappa: float, horizon: float, t: np.ndarray) -> np.ndarray:
    """Almgren-Chriss inventory x*(t) = X0 sinh(kappa (T - t)) / sinh(kappa T)."""
    return x0 * np.sinh(kappa * (horizon - t)) / np.sinh(kappa * horizon)


def exec_reward_as_printed(u: np.ndarray, q: np.ndarray, dt: float) -> np.ndarray:
    """eq:rl_exec_reward as printed, gate case (beta = 1, mu = 0, c = 0): only the risk term carries dt."""
    return -ETA * np.abs(u) ** 2 - RISK_AVERSION * q ** 2 * SIGMA ** 2 * dt


def exec_reward(u: np.ndarray, q: np.ndarray, dt: float) -> np.ndarray:
    """eq:rl_exec_reward with every term scaled by dt, because u_t is a rate (shares per hour)."""
    return -(ETA * np.abs(u) ** 2 + RISK_AVERSION * q ** 2 * SIGMA ** 2) * dt


def rollout(theta: np.ndarray, noise: np.ndarray, reward_fn: RewardFn) -> tuple[np.ndarray, np.ndarray]:
    """Simulate schedules for a batch of noisy actions; returns (total reward, inventory path)."""
    dt = HORIZON_HOURS / N_STEPS
    twap_rate = X0 / HORIZON_HOURS
    q = np.full(noise.shape[0], X0)
    path, total = [q.copy()], np.zeros(noise.shape[0])
    for t in range(N_STEPS):
        proposed = twap_rate * (theta[t] + noise[:, t]) if t < N_STEPS - 1 else q / dt
        u = np.clip(proposed, 0.0, q / dt)  # admissibility layer: no reversal, no overselling, q_T = 0
        total += reward_fn(u, q, dt)
        q = q - u * dt
        path.append(q.copy())
    return total, np.array(path).T


def grid_optimum(reward_fn: RewardFn) -> np.ndarray:
    """Exact optimal inventory on the grid for a reward quadratic in (u, q): a tridiagonal solve."""
    dt = HORIZON_HOURS / N_STEPS
    a = -float(reward_fn(np.array(1.0), np.array(0.0), dt)) / dt ** 2  # cost per (shares traded)^2
    b = -float(reward_fn(np.array(0.0), np.array(1.0), dt))            # cost per (shares held)^2
    n = N_STEPS - 1
    system = (2 * a + b) * np.eye(n) - a * (np.eye(n, k=1) + np.eye(n, k=-1))
    interior = np.linalg.solve(system, np.r_[a * X0, np.zeros(n - 1)])
    return np.r_[X0, interior, 0.0]


def deviation_over_x0(inventory: np.ndarray, kappa: float) -> float:
    """D / X0 with D = (1/T) integral |E[x_t] - x*(t)| dt, by the trapezoid rule on the grid."""
    t = np.linspace(0.0, HORIZON_HOURS, N_STEPS + 1)
    gap = np.abs(inventory - ac_schedule(X0, kappa, HORIZON_HOURS, t))
    return float(np.sum((gap[1:] + gap[:-1]) / 2) * (t[1] - t[0]) / HORIZON_HOURS / X0)


@dataclass(frozen=True)
class TrainingResult:
    """Learned mean rates, convergence bookkeeping, and the policy's expected inventory path."""

    theta: np.ndarray
    converged: bool
    iterations: int
    expected_inventory: np.ndarray


def train(reward_fn: RewardFn, seed: int = SEED, max_iterations: int = MAX_ITERATIONS) -> TrainingResult:
    """Group-baseline policy gradient (Adam) until validation reward moves < 1e-3 over 5 checkpoints."""
    rng = np.random.default_rng(seed)
    theta = np.ones(N_STEPS - 1)
    m, v = np.zeros_like(theta), np.zeros_like(theta)
    previous, streak, iteration = None, 0, 0
    while iteration < max_iterations and streak < CONVERGENCE_CHECKPOINTS:
        noise = NOISE_STD * rng.standard_normal((GROUP_SIZE, N_STEPS - 1))
        rewards, _ = rollout(theta, noise, reward_fn)
        adv = (rewards - rewards.mean()) / (rewards.std() + 1e-12)
        grad = adv @ noise / (GROUP_SIZE * NOISE_STD ** 2)
        iteration += 1
        m, v = 0.9 * m + 0.1 * grad, 0.999 * v + 0.001 * grad ** 2
        theta = theta + LEARNING_RATE * (m / (1 - 0.9 ** iteration)) / (np.sqrt(v / (1 - 0.999 ** iteration)) + 1e-8)
        if iteration % CHECKPOINT_EVERY == 0:
            validation = float(rollout(theta, np.zeros((1, N_STEPS - 1)), reward_fn)[0][0])
            stable = previous is not None and abs(validation - previous) / abs(previous) < CONVERGENCE_TOL
            streak, previous = (streak + 1 if stable else 0), validation
    _, paths = rollout(theta, NOISE_STD * rng.standard_normal((4_000, N_STEPS - 1)), reward_fn)
    return TrainingResult(theta, streak >= CONVERGENCE_CHECKPOINTS, iteration, paths.mean(axis=0))


class GateVerdict(BaseModel):
    """Audit row for the Benchmark-Recovery Gate; `row_id` is a hash of the row's content."""

    model_config = {"extra": "forbid"}

    row_id: str
    reward_form: str
    converged: bool
    iterations: int
    deviation_over_x0: float
    status: Literal["allow", "reject"]
    action: Literal["proceed_to_richer_simulator", "halt_and_audit"]
    reason: str


def benchmark_recovery_gate(reward_form: str, training: TrainingResult, kappa: float) -> GateVerdict:
    """D/X0 <= 2% proceeds; anything else, including no convergence or an error, halts."""
    row: dict[str, object] = {"reward_form": reward_form, "converged": training.converged,
                              "iterations": training.iterations, "deviation_over_x0": float("nan")}
    try:
        deviation = deviation_over_x0(training.expected_inventory, kappa)
        row["deviation_over_x0"] = deviation
        if not training.converged:
            row.update(status="reject", reason="Training did not meet the convergence rule; gate cannot pass.")
        elif not np.isfinite(deviation) or deviation > GATE_MAX_DEVIATION:
            row.update(status="reject", reason=f"D/X0 = {deviation:.2%} exceeds {GATE_MAX_DEVIATION:.0%}.")
        else:
            row.update(status="allow", reason=f"D/X0 = {deviation:.2%} within {GATE_MAX_DEVIATION:.0%}.")
    except Exception as error:
        row.update(status="reject", reason=f"Gate failed closed on {type(error).__name__}: {error}")
    row["action"] = "proceed_to_richer_simulator" if row["status"] == "allow" else "halt_and_audit"
    payload = json.dumps(row, sort_keys=True, default=str, separators=(",", ":"))
    return GateVerdict(row_id=hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], **row)


KAPPA = float(np.sqrt(RISK_AVERSION * SIGMA ** 2 / ETA))  # kappa = sqrt(lambda sigma^2 / eta)
REWARD_FORMS: dict[str, RewardFn] = {"time-step consistent": exec_reward, "as printed": exec_reward_as_printed}


def run(seed: int = SEED, max_iterations: int = MAX_ITERATIONS) -> list[GateVerdict]:
    """Train under both reward forms and gate each against the closed-form schedule."""
    return [benchmark_recovery_gate(name, train(fn, seed, max_iterations), KAPPA) for name, fn in REWARD_FORMS.items()]


def main() -> None:
    print("Chapter 6 ex04: Benchmark-Recovery Gate against Almgren-Chriss")
    print(f"kappa = {KAPPA:.4f} per hour, kappa T = {KAPPA * HORIZON_HOURS:.3f}, "
          f"dt = {HORIZON_HOURS / N_STEPS:.4f} hour; TWAP start D/X0 = "
          f"{deviation_over_x0(X0 * (1 - np.linspace(0, 1, N_STEPS + 1)), KAPPA):.2%}")
    print(f"{'reward form':<22}{'grid optimum':>13}{'converged':>10}{'iters':>7}{'learned':>9}  gate")
    for verdict in run():
        exact = deviation_over_x0(grid_optimum(REWARD_FORMS[verdict.reward_form]), KAPPA)
        print(f"{verdict.reward_form:<22}{exact:>13.2%}{str(verdict.converged):>10}{verdict.iterations:>7}"
              f"{verdict.deviation_over_x0:>9.2%}  {verdict.status} -> {verdict.action}")


if __name__ == "__main__":
    main()
