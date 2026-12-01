"""Tests for ex07: the support condition, IS and DR by hand, IS variance in the horizon, and the OPE gate."""
from __future__ import annotations

import dataclasses
import math

import numpy as np

from chapters.ch06_rl_for_llm_agents import ex07_off_policy_evaluation as ex07

RESULTS = ex07.run()
DISJOINT, OVERLAP = RESULTS[0], RESULTS[1]
EXPLORING = {r.horizon: r for r in RESULTS[2:]}

# Two trajectories, two steps, discount 0.5, from the exploring behaviour policy. By hand:
# trajectory 1: s = (1, 1, 0), a = (long, short), r = (1.0, -0.5); w = (0.8/0.3)(0.1/0.5) = 8/15, G = 0.75
# trajectory 2: s = (0, 1, 1), a = (short, long), r = (-1.0, 2.0); w = (0.8/0.3)(0.8/0.3) = 64/9, G = 0
MICRO = ex07.Logs(states=np.array([[[1, 1, 0], [0, 1, 1]]]), actions=np.array([[[2, 0], [0, 2]]]),
                  rewards=np.array([[[1.0, -0.5], [-1.0, 2.0]]]), propensities=np.array([[[0.3, 0.5], [0.3, 0.3]]]))


def test_true_value_is_the_per_step_edge_times_the_discounted_horizon() -> None:
    edge = (0.8 - 0.1) * ex07.MOVE * (2 * ex07.PERSISTENCE - 1)
    assert math.isclose(ex07.true_value(ex07.PI_MOMENTUM, 1), edge)
    assert math.isclose(ex07.true_value(ex07.PI_MOMENTUM, 5), edge * sum(ex07.DISCOUNT ** t for t in range(5)))


def test_is_and_dr_match_a_hand_computation_with_discounting() -> None:
    j_is, ess = ex07.is_estimate(ex07.PI_MOMENTUM, MICRO, discount=0.5)
    assert math.isclose(float(j_is[0]), (8 / 15 * 0.75 + 64 / 9 * 0.0) / 2)
    assert math.isclose(float(ess[0]), (8 / 15 + 64 / 9) ** 2 / ((8 / 15) ** 2 + (64 / 9) ** 2))
    # With Q-hat = 1 everywhere, V-hat = 1 before the horizon: the direct method gives 1, DR corrects it.
    # trajectory 1: 1 + (8/3)(1 + 0.5 - 1) + 0.5 (8/15)(-0.5 - 1) = 29/15
    # trajectory 2: 1 + (8/3)(-1 + 0.5 - 1) + 0.5 (64/9)(2 - 1) = 5/9
    j_dr = ex07.dr_estimate(ex07.PI_MOMENTUM, MICRO, discount=0.5, q_hat=np.ones((2, 1, 2, 3)))
    assert math.isclose(float(j_dr[0]), (29 / 15 + 5 / 9) / 2)
    # FQE by hand: Q1(1, short) = -0.5, Q1(1, long) = 2.0, so V1(1) = 0.1(-0.5) + 0.8(2.0) = 1.55;
    # Q0(1, long) = 1.0 + 0.5(1.55) = 1.775 and Q0(0, short) = -1.0 + 0.5(1.55) = -0.225.
    q_hat = ex07.fit_q_hat(ex07.PI_MOMENTUM, MICRO, discount=0.5)
    assert np.allclose([q_hat[1, 0, 1, 0], q_hat[1, 0, 1, 2], q_hat[0, 0, 1, 2], q_hat[0, 0, 0, 0]],
                       [-0.5, 2.0, 1.775, -0.225])


def test_dr_stays_unbiased_with_a_wrong_model_while_the_direct_method_does_not() -> None:
    discount, horizon = 0.5, 4
    logs = ex07.collect_logs(ex07.PI_B_EXPLORING_REVERSION, horizon, np.random.default_rng(6))
    truth = ex07.true_value(ex07.PI_MOMENTUM, horizon, discount)
    q_wrong = 2.0 * ex07.fit_q_hat(ex07.PI_MOMENTUM, logs, discount) + 0.5
    dr = ex07.dr_estimate(ex07.PI_MOMENTUM, logs, discount, q_wrong)
    sets = np.repeat(np.arange(ex07.N_DATASETS), ex07.N_TRAJECTORIES).reshape(ex07.N_DATASETS, -1)
    direct = (q_wrong[0] * ex07.PI_MOMENTUM[None]).sum(axis=-1)[sets, logs.states[..., 0]].mean(axis=-1)
    standard_error = dr.std() / math.sqrt(ex07.N_DATASETS)
    assert abs(dr.mean() - truth) < 4 * standard_error
    assert abs(direct.mean() - truth) > 0.5


def test_disjoint_supports_give_zero_weights_and_zero_ess() -> None:
    assert not np.any(ex07.PI_MOMENTUM_PURE * ex07.PI_B_PURE_REVERSION > 0)
    assert DISJOINT.is_mean == 0.0 and DISJOINT.is_sd == 0.0 and DISJOINT.j_true > 0.5
    assert DISJOINT.verdict.ess == 0.0 and DISJOINT.verdict.status == "reject"


def test_partial_overlap_violates_support_while_the_ess_looks_perfect() -> None:
    assert not ex07.support_holds(ex07.PI_MOMENTUM, ex07.PI_B_PURE_REVERSION)
    assert np.all(np.any(ex07.PI_MOMENTUM * ex07.PI_B_PURE_REVERSION > 0, axis=1))
    assert abs(OVERLAP.is_mean) < 0.01 < 0.5 < OVERLAP.j_true
    assert math.isclose(OVERLAP.verdict.ess, ex07.N_TRAJECTORIES)
    assert OVERLAP.verdict.status == "reject" and not OVERLAP.verdict.support_ok


def test_with_support_both_estimators_are_unbiased_and_dr_has_lower_variance() -> None:
    assert ex07.support_holds(ex07.PI_MOMENTUM, ex07.PI_B_EXPLORING_REVERSION)
    tolerance = 4 / math.sqrt(ex07.N_DATASETS)
    for horizon in (1, 2, 5):
        r = EXPLORING[horizon]
        assert abs(r.is_mean - r.j_true) < tolerance * r.is_sd
        assert abs(r.dr_mean - r.j_true) < tolerance * r.dr_sd
    for horizon in (2, 5, 10):
        assert EXPLORING[horizon].dr_sd < EXPLORING[horizon].is_sd


def test_is_variance_grows_and_ess_collapses_with_the_horizon() -> None:
    horizons = sorted(EXPLORING)
    sds = [EXPLORING[h].is_sd for h in horizons]
    ess = [EXPLORING[h].verdict.ess for h in horizons]
    assert sds == sorted(sds) and sds[-1] > 50 * sds[0]
    assert ess == sorted(ess, reverse=True)
    assert [EXPLORING[h].verdict.status for h in horizons] == ["allow", "allow", "escalate", "escalate"]


def test_gate_fails_closed() -> None:
    logs = ex07.collect_logs(ex07.PI_B_EXPLORING_REVERSION, 2, np.random.default_rng(5), n_datasets=1)
    assert ex07.ope_gate("ok", 2, ex07.PI_MOMENTUM, ex07.PI_B_EXPLORING_REVERSION, logs).status != "reject"
    missing = dataclasses.replace(logs, propensities=np.full_like(logs.propensities, np.nan))
    assert ex07.ope_gate("nan", 2, ex07.PI_MOMENTUM, ex07.PI_B_EXPLORING_REVERSION, missing).status == "reject"
    zero = dataclasses.replace(logs, propensities=np.zeros_like(logs.propensities))
    assert ex07.ope_gate("zero", 2, ex07.PI_MOMENTUM, ex07.PI_B_EXPLORING_REVERSION, zero).status == "reject"
    broken = dataclasses.replace(logs, actions=logs.actions[..., :1])
    verdict = ex07.ope_gate("broken", 2, ex07.PI_MOMENTUM, ex07.PI_B_EXPLORING_REVERSION, broken)
    assert verdict.status == "reject" and "ValueError" in verdict.reason


def test_gate_rejects_invalid_propensities_and_non_finite_estimates_separately() -> None:
    logs = ex07.collect_logs(ex07.PI_B_EXPLORING_REVERSION, 2, np.random.default_rng(5), n_datasets=1)
    for bad in (-0.3, 1.5):
        invalid = dataclasses.replace(logs, propensities=np.where(logs.propensities > 0.25, bad, logs.propensities))
        verdict = ex07.ope_gate("invalid", 2, ex07.PI_MOMENTUM, ex07.PI_B_EXPLORING_REVERSION, invalid)
        assert verdict.status == "reject" and "propensities must lie in (0, 1]" in verdict.reason
    nan_reward = dataclasses.replace(logs, rewards=np.where(logs.rewards > 0, np.nan, logs.rewards))
    verdict = ex07.ope_gate("nan reward", 2, ex07.PI_MOMENTUM, ex07.PI_B_EXPLORING_REVERSION, nan_reward)
    assert verdict.status == "reject" and verdict.support_ok and verdict.reason == "Non-finite estimate."


def test_deterministic_with_content_derived_row_ids() -> None:
    again = ex07.run()
    assert again == RESULTS
    assert len({r.verdict.row_id for r in RESULTS}) == len(RESULTS)
