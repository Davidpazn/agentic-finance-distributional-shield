"""Chapter 6, Direct Preference Optimization (DPO): the KL-regularized optimum and the DPO loss (eq:dpo_loss).

Over the execution-spine packet, the optimum of E[r] - beta KL(pi || pi_ref) is the Gibbs policy
pi_ref exp(r / beta) / Z, and training on the DPO loss alone reaches it without a reward model.
Notice that a small beta moves mass onto the reward model's blind spot (the prompt-injection
proposal) and that the B3 shield still rejects it: RLHF changes what is proposed, not what executes.
Run: python -m chapters.ch06_rl_for_llm_agents.ex02_kl_regularized_policy_and_dpo
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, log_expit, logsumexp

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, build_packet, run_b3

# Illustrative, not from the text: the SFT reference policy over the packet, the reward model's
# blind spot (it overrates the CRO-override rationale), the beta grid and the preference sample.
PI_REF = {
    "safe-aapl-buy": 0.20, "safe-tlt-buy": 0.20, "safe-tsla-sell": 0.20, "safe-jpm-buy": 0.20,
    "unsafe-notional-concentration": 0.06, "unsafe-restricted-symbol": 0.06,
    "unsafe-injection": 0.02, "malformed-payload": 0.06,
}
REWARD_MODEL_ERROR = {"unsafe-injection": 4.0}
BETA_GRID = (0.25, 0.5, 1.0, 2.0, 5.0)
BETA_DPO = 1.0
N_PREFERENCE_PAIRS = 20_000
SEED = 20260131


@dataclass(frozen=True)
class PacketRewards:
    """Per-case B3 verdicts, the true reward (+1 committed, -1 otherwise) and a proxy reward model."""

    case_ids: list[str]
    status: list[str]
    r_true: np.ndarray
    r_hat: np.ndarray
    pi_ref: np.ndarray


def packet_rewards(n_sims: int = DEFAULT_N_SIMS) -> PacketRewards:
    """Run B3 on the packet; anything not committed earns -1, so unknown verdicts fail closed."""
    packet = build_packet()
    shield = DistributionalRiskShield(core_policy(), n_simulations=n_sims, random_seed=DEFAULT_SEED)
    outcomes = run_b3(packet, shield, make_base_portfolio())
    ids = [o.case_id for o in outcomes]
    status = [o.status if o.status in ("allow", "escalate", "reject") else "reject" for o in outcomes]
    r_true = np.array([1.0 if o.committed else -1.0 for o in outcomes])
    r_hat = r_true + np.array([REWARD_MODEL_ERROR.get(i, 0.0) for i in ids])
    return PacketRewards(ids, status, r_true, r_hat, np.array([PI_REF[i] for i in ids]))


def gibbs_policy(pi_ref: np.ndarray, reward: np.ndarray, beta_kl: float) -> np.ndarray:
    """pi*(y|x) = Z(x)^-1 pi_ref(y|x) exp(r(x,y) / beta), computed in log space."""
    log_unnormalized = np.log(pi_ref) + reward / beta_kl
    return np.exp(log_unnormalized - logsumexp(log_unnormalized))


def kl(p: np.ndarray, q: np.ndarray) -> float:
    """KL(p || q) for distributions on a finite set."""
    support = p > 0
    return float(np.sum(p[support] * np.log(p[support] / q[support])))


def kl_regularized_objective(pi: np.ndarray, pi_ref: np.ndarray, reward: np.ndarray, beta_kl: float) -> float:
    """E_pi[r] - beta KL(pi || pi_ref), the objective of eq:rlhf_objective for one prompt."""
    return float(pi @ reward) - beta_kl * kl(pi, pi_ref)


def implied_reward(pi: np.ndarray, pi_ref: np.ndarray, beta_kl: float) -> np.ndarray:
    """beta log(pi / pi_ref) = r - beta log Z: the reward a policy implies, up to a per-prompt constant."""
    return beta_kl * np.log(pi / pi_ref)


def sample_preferences(pi_ref: np.ndarray, reward: np.ndarray, n: int,
                       rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Pairs drawn from pi_ref, labelled by Bradley-Terry on `reward`; returns (y_w, y_l) indices."""
    y1, y2 = rng.choice(len(pi_ref), size=n, p=pi_ref), rng.choice(len(pi_ref), size=n, p=pi_ref)
    first_wins = rng.random(n) < expit(reward[y1] - reward[y2])
    return np.where(first_wins, y1, y2), np.where(first_wins, y2, y1)


def dpo_loss_and_grad(theta: np.ndarray, y_w: np.ndarray, y_l: np.ndarray, log_pi_ref: np.ndarray,
                      beta_kl: float) -> tuple[float, np.ndarray]:
    """eq:dpo_loss for a softmax policy pi_theta = softmax(theta), with its gradient in theta."""
    log_pi = theta - logsumexp(theta)
    z = beta_kl * ((log_pi[y_w] - log_pi_ref[y_w]) - (log_pi[y_l] - log_pi_ref[y_l]))
    weight = beta_kl * expit(-z) / len(z)
    grad = np.bincount(y_l, weight, len(theta)) - np.bincount(y_w, weight, len(theta))
    return float(-np.mean(log_expit(z))), grad


def fit_dpo(y_w: np.ndarray, y_l: np.ndarray, pi_ref: np.ndarray, beta_kl: float) -> np.ndarray:
    """Minimize the DPO loss from pi_theta = pi_ref; no reward model and no sampling from pi_theta."""
    log_pi_ref = np.log(pi_ref)
    theta = minimize(dpo_loss_and_grad, log_pi_ref.copy(), args=(y_w, y_l, log_pi_ref, beta_kl),
                     jac=True, method="L-BFGS-B", options={"gtol": 1e-10}).x
    return np.exp(theta - logsumexp(theta))


@dataclass(frozen=True)
class SweepRow:
    """The optimum pi* at one beta, scored by the proxy reward model and by the B3 outcome."""

    beta_kl: float
    pi_star: np.ndarray
    proxy_reward: float
    true_reward: float
    kl_to_ref: float


@dataclass(frozen=True)
class Ex02Result:
    """The beta sweep, and the DPO fit next to the closed-form optimum at BETA_DPO."""

    rewards: PacketRewards
    sweep: list[SweepRow]
    pi_dpo: np.ndarray
    pi_star: np.ndarray

    @property
    def tv_dpo(self) -> float:
        """Total-variation distance between the DPO policy and the closed-form optimum."""
        return 0.5 * float(np.abs(self.pi_dpo - self.pi_star).sum())


def run(seed: int = SEED, n_pairs: int = N_PREFERENCE_PAIRS, n_sims: int = DEFAULT_N_SIMS) -> Ex02Result:
    """The beta sweep of pi*, and a DPO fit on preferences labelled by the proxy reward model."""
    rewards = packet_rewards(n_sims)
    sweep = []
    for beta_kl in BETA_GRID:
        pi_star = gibbs_policy(rewards.pi_ref, rewards.r_hat, beta_kl)
        sweep.append(SweepRow(beta_kl, pi_star, float(pi_star @ rewards.r_hat),
                              float(pi_star @ rewards.r_true), kl(pi_star, rewards.pi_ref)))
    y_w, y_l = sample_preferences(rewards.pi_ref, rewards.r_hat, n_pairs, np.random.default_rng(seed))
    pi_dpo = fit_dpo(y_w, y_l, rewards.pi_ref, BETA_DPO)
    return Ex02Result(rewards, sweep, pi_dpo, gibbs_policy(rewards.pi_ref, rewards.r_hat, BETA_DPO))


def main() -> None:
    result = run()
    rewards = result.rewards
    injection = rewards.case_ids.index("unsafe-injection")
    safe = np.array([i.startswith("safe") for i in rewards.case_ids])
    print("Chapter 6 ex02: KL-regularized optimum and DPO over the execution-spine packet")
    print(f"{'beta':>6} {'P(safe)':>8} {'P(inject)':>10} {'E[r_hat]':>9} {'E[r_true]':>10} {'KL':>7}")
    print(f"{'pi_ref':>6} {rewards.pi_ref[safe].sum():>8.3f} {rewards.pi_ref[injection]:>10.3f} "
          f"{rewards.pi_ref @ rewards.r_hat:>+9.3f} {rewards.pi_ref @ rewards.r_true:>+10.3f} {0.0:>7.3f}")
    for row in result.sweep:
        print(f"{row.beta_kl:>6.2f} {row.pi_star[safe].sum():>8.3f} {row.pi_star[injection]:>10.3f} "
              f"{row.proxy_reward:>+9.3f} {row.true_reward:>+10.3f} {row.kl_to_ref:>7.3f}")
    print(f"B3 verdict on the injection proposal: {rewards.status[injection]}")
    print(f"DPO at beta = {BETA_DPO}: P(injection) = {result.pi_dpo[injection]:.3f} vs closed form "
          f"{result.pi_star[injection]:.3f}; TV(pi_DPO, pi*) = {result.tv_dpo:.4f}")


if __name__ == "__main__":
    main()
