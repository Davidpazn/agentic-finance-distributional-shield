"""Chapter 6, Off-Policy Evaluation for Financial Strategies: Proposition (Support condition for financial OPE).

Evaluates momentum policies from logs of a mean-reversion behaviour policy with the importance-
weighted estimator and the doubly robust estimator (eq:dr_estimator). Notice that with disjoint
supports every weight is zero, and that with partial overlap the support condition still fails while
the ESS looks perfect; the OPE gate rejects both. With exploration the support holds but the ESS
collapses with the horizon. The ESS statistic and the allow/escalate/reject OPE gate are extensions.
Run: python -m chapters.ch06_rl_for_llm_agents.ex07_off_policy_evaluation
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
from pydantic import BaseModel

# Illustrative, not from the text: a two-state trend market (s = 0 after a down move, 1 after an
# up move), actions short/flat/long, the policies, data sizes and the gate's ESS floor.
PERSISTENCE = 0.6
MOVE, RETURN_NOISE = 1.0, 0.5
DISCOUNT = 0.99
ACTIONS = np.array([-1.0, 0.0, 1.0])
PI_MOMENTUM = np.array([[0.8, 0.1, 0.1], [0.1, 0.1, 0.8]])        # evaluation policy pi(a|s)
PI_MOMENTUM_PURE = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
PI_B_PURE_REVERSION = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
PI_B_EXPLORING_REVERSION = np.array([[0.3, 0.2, 0.5], [0.5, 0.2, 0.3]])
N_TRAJECTORIES, N_DATASETS = 500, 200
ESS_MIN = 50.0                    # ESS is roughly n / 2.2033^T here: about 227 and 103 at T = 1, 2
SEED = 20260131


@dataclass(frozen=True)
class Logs:
    """Logged trajectories with the behaviour policy's propensities, shape (datasets, n, horizon)."""

    states: np.ndarray       # (..., horizon + 1)
    actions: np.ndarray
    rewards: np.ndarray
    propensities: np.ndarray


def collect_logs(pi_b: np.ndarray, horizon: int, rng: np.random.Generator,
                 n_datasets: int = N_DATASETS, n: int = N_TRAJECTORIES) -> Logs:
    """Simulate the market under the behaviour policy and log (s, a, r, pi_b(a|s))."""
    shape = (n_datasets, n)
    states = np.zeros(shape + (horizon + 1,), dtype=int)
    states[..., 0] = rng.integers(0, 2, shape)
    actions = np.zeros(shape + (horizon,), dtype=int)
    for t in range(horizon):
        actions[..., t] = (rng.random(shape)[..., None] > np.cumsum(pi_b[states[..., t]], axis=-1)).sum(axis=-1)
        stay = rng.random(shape) < PERSISTENCE
        states[..., t + 1] = np.where(stay, states[..., t], 1 - states[..., t])
    next_return = (2 * states[..., 1:] - 1) * MOVE + RETURN_NOISE * rng.standard_normal(shape + (horizon,))
    return Logs(states, actions, ACTIONS[actions] * next_return, pi_b[states[..., :-1], actions])


def true_value(pi: np.ndarray, horizon: int, discount: float = DISCOUNT) -> float:
    """Exact J(pi): E[r | s, a] = a * (2s - 1) * MOVE * (2 PERSISTENCE - 1), states uniform at every t."""
    edge = MOVE * (2 * PERSISTENCE - 1)
    per_step = 0.5 * sum(pi[s] @ (ACTIONS * (2 * s - 1) * edge) for s in (0, 1))
    return float(per_step * sum(discount ** t for t in range(horizon)))


def support_holds(pi: np.ndarray, pi_b: np.ndarray) -> bool:
    """The Proposition: supp(pi(.|s)) within supp(pi_b(.|s)) for every state."""
    return bool(np.all((pi == 0) | (pi_b > 0)))


def importance_weights(pi: np.ndarray, logs: Logs) -> np.ndarray:
    """Cumulative ratios w_{0:t} = prod_{t' <= t} pi(a|s) / pi_b(a|s), shape (..., horizon)."""
    ratio = pi[logs.states[..., :-1], logs.actions] / logs.propensities
    return np.cumprod(ratio, axis=-1)


def is_estimate(pi: np.ndarray, logs: Logs, discount: float = DISCOUNT) -> tuple[np.ndarray, np.ndarray]:
    """J_IS as printed (full-trajectory weight times discounted return) and the weights' ESS."""
    w = importance_weights(pi, logs)[..., -1]
    discounted = logs.rewards @ (discount ** np.arange(logs.rewards.shape[-1]))
    ess = w.sum(axis=-1) ** 2 / np.maximum((w ** 2).sum(axis=-1), 1e-300)
    return (w * discounted).mean(axis=-1), ess


def _dataset_index(logs: Logs) -> np.ndarray:
    n_sets, n, _ = logs.actions.shape
    return np.repeat(np.arange(n_sets), n).reshape(n_sets, n)


def fit_q_hat(pi: np.ndarray, logs: Logs, discount: float = DISCOUNT) -> np.ndarray:
    """Time-indexed Q-hat[t, dataset, s, a] by tabular fitted Q evaluation; unseen (s, a) get 0."""
    sets, horizon = _dataset_index(logs), logs.actions.shape[-1]
    q_hat = np.zeros((horizon, len(sets), 2, 3))
    v_next = np.zeros((len(sets), 2))
    for t in reversed(range(horizon)):
        s, a = logs.states[..., t], logs.actions[..., t]
        target = logs.rewards[..., t] + discount * v_next[sets, logs.states[..., t + 1]]
        total, count = np.zeros((len(sets), 2, 3)), np.zeros((len(sets), 2, 3))
        np.add.at(total, (sets, s, a), target)
        np.add.at(count, (sets, s, a), 1.0)
        q_hat[t] = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        v_next = (q_hat[t] * pi[None]).sum(axis=-1)
    return q_hat


def dr_estimate(pi: np.ndarray, logs: Logs, discount: float = DISCOUNT,
                q_hat: Optional[np.ndarray] = None) -> np.ndarray:
    """eq:dr_estimator with V-hat(s) = sum_a pi(a|s) Q-hat(s, a); Q-hat defaults to FQE on the same logs."""
    q_hat = fit_q_hat(pi, logs, discount) if q_hat is None else q_hat
    sets, horizon = _dataset_index(logs), logs.actions.shape[-1]
    v_hat = np.concatenate([(q_hat * pi[None, None]).sum(axis=-1), np.zeros((1,) + q_hat.shape[1:3])])
    t_idx = np.arange(horizon)
    q_taken = q_hat[t_idx, sets[..., None], logs.states[..., :-1], logs.actions]
    v_after = v_hat[t_idx + 1, sets[..., None], logs.states[..., 1:]]
    correction = (discount ** t_idx) * importance_weights(pi, logs) * (logs.rewards + discount * v_after - q_taken)
    return (v_hat[0][sets, logs.states[..., 0]] + correction.sum(axis=-1)).mean(axis=-1)


class OPEVerdict(BaseModel):
    """Audit row for one off-policy evaluation; `row_id` is a hash of the row's content."""

    model_config = {"extra": "forbid"}

    row_id: str
    case: str
    horizon: int
    support_ok: bool
    ess: float
    j_is: float
    j_dr: float
    status: Literal["allow", "escalate", "reject"]
    reason: str


def ope_gate(case: str, horizon: int, pi: np.ndarray, pi_b: np.ndarray, logs: Logs) -> OPEVerdict:
    """Gate one logged dataset: reject without support or on any error, escalate on thin ESS, else allow."""
    row: dict[str, object] = {"case": case, "horizon": horizon, "support_ok": False,
                              "ess": float("nan"), "j_is": float("nan"), "j_dr": float("nan")}
    try:
        steps = logs.actions.shape
        if not (steps[-1] == horizon and logs.rewards.shape == logs.propensities.shape == steps
                and logs.states.shape == steps[:-1] + (horizon + 1,)):
            raise ValueError("logged arrays do not match the stated horizon")
        if not np.all((logs.propensities > 0) & (logs.propensities <= 1)):
            raise ValueError("logged propensities must lie in (0, 1]")
        row["support_ok"] = support_holds(pi, pi_b)
        with np.errstate(all="ignore"):  # non-finite estimates are handled below, not warned about
            j_is, ess = is_estimate(pi, logs)
            row.update(j_is=float(j_is[0]), ess=float(ess[0]), j_dr=float(dr_estimate(pi, logs)[0]))
        if not row["support_ok"]:
            row.update(status="reject", reason="supp(pi) is not within supp(pi_b); the estimate has no information.")
        elif not all(np.isfinite([row["j_is"], row["j_dr"], row["ess"]])):
            row.update(status="reject", reason="Non-finite estimate.")
        elif row["ess"] < ESS_MIN:
            row.update(status="escalate", reason=f"ESS {row['ess']:.1f} below {ESS_MIN:.0f}.")
        else:
            row.update(status="allow", reason=f"Support holds and ESS {row['ess']:.1f} >= {ESS_MIN:.0f}.")
    except Exception as error:
        row.update(support_ok=False, status="reject", reason=f"OPE failed closed on {type(error).__name__}: {error}")
    payload = json.dumps(row, sort_keys=True, default=str, separators=(",", ":"))
    return OPEVerdict(row_id=hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12], **row)


@dataclass(frozen=True)
class HorizonResult:
    """Truth, estimator mean and spread across datasets, and the gate on the first dataset."""

    case: str
    horizon: int
    j_true: float
    is_mean: float
    is_sd: float
    dr_mean: float
    dr_sd: float
    verdict: OPEVerdict


def run(seed: int = SEED, horizons: tuple[int, ...] = (1, 2, 5, 10)) -> list[HorizonResult]:
    """Two support violations from pure mean-reversion logs, then exploring logs across horizons."""
    rng = np.random.default_rng(seed)
    cases = [("disjoint (pure momentum)", PI_MOMENTUM_PURE, PI_B_PURE_REVERSION, 5),
             ("partial overlap", PI_MOMENTUM, PI_B_PURE_REVERSION, 5)]
    cases += [("exploring reversion logs", PI_MOMENTUM, PI_B_EXPLORING_REVERSION, h) for h in horizons]
    results = []
    for name, pi, pi_b, horizon in cases:
        logs = collect_logs(pi_b, horizon, rng)
        j_is, _ = is_estimate(pi, logs)
        j_dr = dr_estimate(pi, logs)
        first = Logs(logs.states[:1], logs.actions[:1], logs.rewards[:1], logs.propensities[:1])
        results.append(HorizonResult(name, horizon, true_value(pi, horizon), float(j_is.mean()),
                                     float(j_is.std()), float(j_dr.mean()), float(j_dr.std()),
                                     ope_gate(name, horizon, pi, pi_b, first)))
    return results


def main() -> None:
    print("Chapter 6 ex07: off-policy evaluation of momentum policies from mean-reversion logs")
    print(f"{'case':<26}{'T':>3}{'J true':>8}{'IS mean':>9}{'IS sd':>7}{'DR mean':>9}{'DR sd':>7}"
          f"{'ESS':>8}  gate")
    for r in run():
        print(f"{r.case:<26}{r.horizon:>3}{r.j_true:>8.3f}{round(r.is_mean, 3) + 0.0:>9.3f}{r.is_sd:>7.3f}"
              f"{round(r.dr_mean, 3) + 0.0:>9.3f}{r.dr_sd:>7.3f}{r.verdict.ess:>8.1f}  {r.verdict.status}")


if __name__ == "__main__":
    main()
