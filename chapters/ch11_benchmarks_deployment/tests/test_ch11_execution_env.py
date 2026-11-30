"""Tests for the shared worked-example environment and the projection onto A_safe."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pytest

from chapters.ch11_benchmarks_deployment import execution_env as env
from chapters.ch11_benchmarks_deployment.ex01_classical_priors import ac_schedule


@dataclass(frozen=True)
class _ConstantPolicy:
    value: float

    def propose(self, k: int, q: np.ndarray, belief: env.Belief) -> np.ndarray:
        return np.full_like(q, self.value)


def test_sigma_per_interval_matches_the_text():
    assert env.SIGMA == pytest.approx(env.SIGMA_TEXT, abs=5e-4)


def test_ac_policy_reproduces_the_closed_form_schedule_in_regime_1():
    ep = env.simulate(env.ACPolicy(), env.REGIME_1, 4, seed=0)
    expected = ac_schedule(env.X0, env.KAPPA, float(env.N_INTERVALS), np.arange(env.N_INTERVALS + 1))
    assert np.allclose(ep.q, expected[None, :], atol=1e-6)


def test_stand_in_agent_is_exactly_ac_when_alpha_hat_is_zero_and_volume_is_v0():
    ac = env.simulate(env.ACPolicy(), env.REGIME_1, 8, seed=1)
    tilted = env.simulate(env.TiltedACPolicy(), env.REGIME_1, 8, seed=1)
    assert np.allclose(ac.v, tilted.v)


@pytest.mark.parametrize("value", [0.0, 1e9, float("nan")])
def test_projection_keeps_every_episode_inside_a_safe(value):
    ep = env.simulate(_ConstantPolicy(value), env.REGIME_2, 16, seed=2)
    assert np.all(ep.v >= 0) and np.all(ep.v <= env.V_BAR + 1e-9)
    assert np.allclose(ep.q[:, -1], 0.0, atol=1e-6), "q_T = 0 is enforced by projection, not by reward"


def test_non_finite_proposal_fails_closed_to_the_minimum_feasible_trade():
    q = np.array([2 * env.V_BAR, 1.5 * env.V_BAR])
    v = env.project_safe(np.array([np.nan, np.inf]), q, env.N_INTERVALS - 2)
    assert v[0] == pytest.approx(env.V_BAR) and v[1] == pytest.approx(0.5 * env.V_BAR)
    assert env.project_safe(np.array([np.nan]), np.array([10.0]), 0)[0] == 0.0


def test_participation_cap_never_overrides_the_terminal_constraint():
    q = np.array([2 * env.V_BAR])
    v = env.project_safe(np.array([0.0]), q, env.N_INTERVALS - 2, participation_cap=np.array([1.0]))
    assert v[0] == pytest.approx(env.V_BAR)


def test_simulation_is_deterministic_under_a_seed():
    a = env.simulate(env.TiltedACPolicy(), env.REGIME_3, 32, seed=5)
    b = env.simulate(env.TiltedACPolicy(), env.REGIME_3, 32, seed=5)
    assert np.array_equal(a.is_bps, b.is_bps) and np.array_equal(a.v, b.v)


@pytest.mark.parametrize("market", [
    env.REGIME_1, env.REGIME_2, env.REGIME_3,
    env.REGIME_3.model_copy(update={"alpha0_mean": -env.SIGMA_ALPHA, "alpha_sign": -1.0})])
def test_analytic_expected_shortfall_matches_monte_carlo(market):
    ep = env.simulate(env.ACPolicy(), market, 20_000, seed=4)
    se = ep.is_bps.std(ddof=1) / np.sqrt(len(ep.is_bps))
    assert abs(ep.is_bps.mean() - env.expected_is_bps(ep.v[0], market)) < 4 * se


def test_regime_1_ac_shortfall_is_three_bps_of_temporary_impact():
    ep = env.simulate(env.ACPolicy(), env.REGIME_1, 1, seed=0)
    assert env.expected_is_bps(ep.v[0], env.REGIME_1) == pytest.approx(3.027, abs=1e-3)
