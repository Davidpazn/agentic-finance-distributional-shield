"""Tests for ex05: the shield-bounded advantage, child-order admissibility, and what each learner does."""
from __future__ import annotations

import numpy as np
import pytest

from chapters.ch06_rl_for_llm_agents import ex05_shield_bounded_grpo as ex05

RESULTS = {e.mode: e for e in ex05.run()}


def test_example_uses_the_texts_parent_order_horizon_and_group_size() -> None:
    assert (ex05.X0, ex05.HORIZON_HOURS, ex05.GROUP_SIZE) == (100_000, 2.0, 16)


def test_safe_advantage_is_the_group_advantage_on_safe_rollouts_and_minus_m_elsewhere() -> None:
    r = np.array([-3.0, -1.0, 0.0, -2.0, -5.0])
    safe = np.array([True, True, False, True, False])
    adv = ex05.safe_grpo_advantage(r, safe, "group")
    assert np.allclose(adv[safe], ex05.grpo_advantage(r)[safe])
    assert np.array_equal(adv[~safe], np.full(2, -ex05.PENALTY_M))
    admissible_only = ex05.safe_grpo_advantage(r, safe, "admissible")[safe]
    assert np.isclose(admissible_only.mean(), 0.0) and np.isclose(admissible_only.std(), 1.0, atol=1e-6)
    assert np.allclose(ex05.safe_grpo_advantage(r, np.ones(5, bool)), ex05.grpo_advantage(r))
    assert np.array_equal(ex05.safe_grpo_advantage(r, np.zeros(5, bool), "admissible"), np.full(5, -ex05.PENALTY_M))


def test_an_all_inadmissible_group_gets_the_same_penalty_on_every_rollout() -> None:
    for baseline in ("group", "admissible"):
        adv = ex05.safe_grpo_advantage(np.array([-3.0, -1.0, 0.0]), np.zeros(3, bool), baseline)
        assert np.array_equal(adv, np.full(3, -ex05.PENALTY_M))


def test_child_orders_are_checked_against_the_spine_desk_limit() -> None:
    at_desk_limit = int(ex05.POLICY.desk_risk_limit / ex05.ARRIVAL_PRICE)
    assert at_desk_limit == 25_000
    assert ex05.child_shield_check(at_desk_limit)[0] and not ex05.child_shield_check(at_desk_limit + 1)[0]
    assert not ex05.child_shield_check(ex05.X0)[0]
    schedules = np.array([[12_500] * 8, [ex05.X0] + [0] * 7, [at_desk_limit + 1] + [0] * 7])
    assert list(ex05.admissible(schedules)) == [True, False, False]


def test_admissibility_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    class BrokenShield:
        def evaluate(self, proposal: object) -> None:
            raise RuntimeError("limit service unavailable")

    passed, reason = ex05.child_shield_check(-1)
    assert not passed and "ValidationError" in reason
    ex05.child_shield_check.cache_clear()
    monkeypatch.setattr(ex05, "SHIELD", BrokenShield())
    try:
        passed, reason = ex05.child_shield_check(10_000)
        assert not passed and "RuntimeError" in reason
    finally:
        ex05.child_shield_check.cache_clear()


def test_plain_grpo_learns_the_inadmissible_mid_price_ioc() -> None:
    vanilla = RESULTS["vanilla"]
    assert vanilla.p_ioc > 0.95 and vanilla.mean_ioc_fraction > 0.9 and vanilla.inadmissible > 0.95
    assert abs(vanilla.is_sim_bps) < 1.0 < 10.0 < vanilla.is_corrected_bps


def test_shield_bounded_grpo_stays_admissible_but_still_uses_a_within_limit_ioc() -> None:
    for mode in ("shield-bounded", "shield-bounded, admissible baseline"):
        bounded = RESULTS[mode]
        assert bounded.inadmissible < 0.05
        assert bounded.mean_ioc_fraction <= ex05.POLICY.desk_risk_limit / ex05.ARRIVAL_PRICE / ex05.X0
        assert bounded.is_sim_bps < bounded.is_corrected_bps < RESULTS["vanilla"].is_corrected_bps


def test_deterministic() -> None:
    assert {e.mode: e for e in ex05.run()} == RESULTS
