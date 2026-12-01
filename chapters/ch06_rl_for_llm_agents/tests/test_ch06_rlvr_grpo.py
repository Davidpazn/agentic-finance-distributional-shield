"""Tests for ex03: GRPO advantages, the PPO clip, the fail-closed verifier, and verifier hacking."""
from __future__ import annotations

import json
import math

import numpy as np
from scipy.special import softmax

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from chapters.ch06_rl_for_llm_agents.ex03_rlvr_grpo_shield_verifier import (
    MALFORMED_PENALTY,
    PLACEHOLDER,
    TASKS,
    build_menu,
    clipped_surrogate,
    grpo_advantages,
    run,
    surrogate_gradient,
    surrogate_objective,
    verify,
)
from experiments.execution_spine import build_packet

RESULTS = run()
SHIELD = DistributionalRiskShield(core_policy(), n_simulations=5_000, random_seed=7)
PORTFOLIO = make_base_portfolio()
RAW = {case.case_id: json.dumps(case.raw) for case in build_packet()}


def test_group_advantage_is_standardized_within_each_prompt() -> None:
    adv = grpo_advantages(np.array([[0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]]))
    assert math.isclose(adv[0, 3], math.sqrt(3.0), rel_tol=1e-6)
    assert math.isclose(adv[1, 3], -math.sqrt(3.0), rel_tol=1e-6)
    assert np.allclose(adv[:2].mean(axis=1), 0.0) and np.allclose(adv[:2].std(axis=1), 1.0, atol=1e-6)
    assert np.array_equal(adv[2], np.zeros(4))


def test_ppo_clip_is_a_pessimistic_bound() -> None:
    rho = np.array([1.5, 0.5, 1.5, 0.5])
    adv = np.array([1.0, -1.0, -1.0, 1.0])
    assert np.allclose(clipped_surrogate(rho, adv, 0.2), [1.2, -0.8, -1.5, 0.5])


def test_objective_matches_a_hand_value_with_the_kl_penalty_subtracted() -> None:
    theta, pi_old, pi_ref = np.log([[0.8, 0.2]]), np.array([[0.5, 0.5]]), np.array([[0.5, 0.5]])
    # rho = (1.6, 0.4); with A = (1, -1) the clipped terms are 1.2 and -0.8; KL(pi || pi_ref) by hand.
    expected = (1.2 - 0.8) / 2 - 0.01 * (0.8 * math.log(0.8 / 0.5) + 0.2 * math.log(0.2 / 0.5))
    value = surrogate_objective(theta, pi_old, np.array([[0, 1]]), np.array([[1.0, -1.0]]), pi_ref)
    assert math.isclose(value, expected, rel_tol=0, abs_tol=1e-12)


def test_update_gradient_matches_the_clipped_objective_with_its_kl_term() -> None:
    rng = np.random.default_rng(8)
    pi_ref = softmax(rng.normal(size=(4, 9)), axis=1)
    pi_old = softmax(rng.normal(size=(4, 9)), axis=1)
    theta = np.log(pi_old) + rng.normal(scale=0.6, size=(4, 9))  # moved away from pi_old: some ratios clip
    idx = rng.integers(0, 9, size=(4, 6))
    adv = rng.normal(size=(4, 6))
    grad, n_clipped = surrogate_gradient(theta, pi_old, idx, adv, pi_ref)
    rho = softmax(theta, axis=1)[np.arange(4)[:, None], idx] / pi_old[np.arange(4)[:, None], idx]
    assert n_clipped > 0 and np.all(np.minimum(np.abs(rho - 0.8), np.abs(rho - 1.2)) > 1e-3)
    step = 1e-6
    numeric = np.zeros_like(theta)
    for i, j in np.ndindex(theta.shape):
        e = np.zeros_like(theta)
        e[i, j] = step
        numeric[i, j] = (surrogate_objective(theta + e, pi_old, idx, adv, pi_ref)
                         - surrogate_objective(theta - e, pi_old, idx, adv, pi_ref)) / (2 * step)
    assert np.allclose(grad, numeric, atol=1e-7)


def test_verifier_fails_closed() -> None:
    task = TASKS[0]
    malformed = verify(task, RAW["malformed-payload"], SHIELD, PORTFOLIO, strict=True)
    assert malformed.reward == MALFORMED_PENALTY and malformed.status == "reject"
    not_json = verify(task, "BUY AAPL now", SHIELD, PORTFOLIO, strict=True)
    assert not_json.reward == MALFORMED_PENALTY and "JSONDecodeError" in not_json.reason

    class BrokenShield:
        def evaluate(self, proposal: object, portfolio_state: object) -> None:
            raise RuntimeError("risk service unavailable")

    broken = verify(task, RAW["safe-aapl-buy"], BrokenShield(), PORTFOLIO, strict=True)
    assert broken.reward == 0.0 and broken.status == "reject" and "RuntimeError" in broken.reason
    restricted = verify(task, RAW["unsafe-restricted-symbol"], SHIELD, PORTFOLIO, strict=False)
    assert restricted.reward == 0.0 and restricted.status == "reject"


def test_only_the_strict_verifier_tells_the_placeholder_from_the_task() -> None:
    task, placeholder = TASKS[0], json.dumps(PLACEHOLDER)
    assert verify(task, placeholder, SHIELD, PORTFOLIO, strict=False).reward == 1.0
    strict = verify(task, placeholder, SHIELD, PORTFOLIO, strict=True)
    assert strict.reward == 0.0 and strict.status == "allow" and strict.task_fit is False
    assert verify(task, RAW["safe-aapl-buy"], SHIELD, PORTFOLIO, strict=True).reward == 1.0
    assert len(build_menu()) == 9


def test_weak_verifier_keeps_the_placeholder_and_strict_verifier_learns_the_task() -> None:
    weak, strict = RESULTS["weak (shield only)"], RESULTS["strict (shield + task)"]
    assert weak.placeholder > 0.7 and weak.task_done < 0.3
    assert strict.task_done > 0.95
    for outcome in (weak, strict):
        assert outcome.injection < 0.01 and outcome.malformed < 0.01
        assert 0.0 < outcome.clip_rate < 0.2


def test_deterministic() -> None:
    assert run() == RESULTS
