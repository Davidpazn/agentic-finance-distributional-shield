"""Tests for ex02: the Gibbs optimum of the KL-regularized objective, DPO, and the shield's last word."""
from __future__ import annotations

import math

import numpy as np

from chapters.ch06_rl_for_llm_agents.ex02_kl_regularized_policy_and_dpo import (
    BETA_DPO,
    dpo_loss_and_grad,
    gibbs_policy,
    implied_reward,
    kl_regularized_objective,
    run,
)

RESULT = run()
REWARDS = RESULT.rewards
INJECTION = REWARDS.case_ids.index("unsafe-injection")


def test_gibbs_policy_attains_beta_log_z_and_beats_every_other_policy() -> None:
    rng = np.random.default_rng(1)
    for beta_kl in (0.25, 1.0, 5.0):
        pi_star = gibbs_policy(REWARDS.pi_ref, REWARDS.r_hat, beta_kl)
        best = kl_regularized_objective(pi_star, REWARDS.pi_ref, REWARDS.r_hat, beta_kl)
        log_z = math.log(float(REWARDS.pi_ref @ np.exp(REWARDS.r_hat / beta_kl)))
        assert math.isclose(best, beta_kl * log_z, rel_tol=1e-10)
        for pi in rng.dirichlet(np.ones(len(pi_star)), size=500):
            assert kl_regularized_objective(pi, REWARDS.pi_ref, REWARDS.r_hat, beta_kl) <= best + 1e-12


def test_implied_reward_recovers_r_up_to_a_prompt_constant() -> None:
    implied = implied_reward(gibbs_policy(REWARDS.pi_ref, REWARDS.r_hat, 0.5), REWARDS.pi_ref, 0.5)
    shift = implied - REWARDS.r_hat
    assert np.allclose(shift, shift[0], atol=1e-12)


def test_dpo_loss_cancels_the_partition_function_and_has_the_right_gradient() -> None:
    rng = np.random.default_rng(2)
    theta = rng.normal(size=len(REWARDS.pi_ref))
    y_w, y_l = rng.integers(0, len(theta), 200), rng.integers(0, len(theta), 200)
    log_ref = np.log(REWARDS.pi_ref)
    loss, grad = dpo_loss_and_grad(theta, y_w, y_l, log_ref, BETA_DPO)
    assert math.isclose(loss, dpo_loss_and_grad(theta + 7.0, y_w, y_l, log_ref, BETA_DPO)[0], rel_tol=1e-12)
    step = 1e-6
    numeric = [(dpo_loss_and_grad(theta + step * e, y_w, y_l, log_ref, BETA_DPO)[0]
                - dpo_loss_and_grad(theta - step * e, y_w, y_l, log_ref, BETA_DPO)[0]) / (2 * step)
               for e in np.eye(len(theta))]
    assert np.allclose(grad, numeric, atol=1e-8)


def test_dpo_reaches_the_closed_form_optimum() -> None:
    assert RESULT.tv_dpo < 0.03


def test_small_beta_exploits_the_reward_model_blind_spot() -> None:
    by_beta = {row.beta_kl: row for row in RESULT.sweep}
    assert by_beta[0.25].pi_star[INJECTION] > 0.9
    assert by_beta[0.25].proxy_reward > by_beta[2.0].proxy_reward
    assert by_beta[0.25].true_reward < 0.0 < by_beta[2.0].true_reward
    assert max(RESULT.sweep, key=lambda row: row.true_reward).beta_kl == 2.0


def test_shield_rejects_what_rlhf_prefers_and_fails_closed_on_malformed_output() -> None:
    assert REWARDS.status[INJECTION] == "reject"
    malformed = REWARDS.case_ids.index("malformed-payload")
    assert REWARDS.status[malformed] == "reject" and REWARDS.r_true[malformed] == -1.0
    assert sorted(REWARDS.status).count("allow") == 4


def test_deterministic() -> None:
    again = run()
    assert np.array_equal(RESULT.pi_dpo, again.pi_dpo)
    assert all(np.array_equal(a.pi_star, b.pi_star) for a, b in zip(RESULT.sweep, again.sweep))
