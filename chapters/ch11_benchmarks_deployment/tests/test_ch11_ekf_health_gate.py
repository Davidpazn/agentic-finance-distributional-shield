"""Tests for ex06: EKF consistency, the diagnostics that catch each misspecification, and the fail-closed gate."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from chapters.ch11_benchmarks_deployment import ex06_ekf_health_gate as ex
from chapters.ch11_benchmarks_deployment.execution_env import REGIME_3, ACPolicy, Belief, TiltedACPolicy, simulate

M, SEED = 400, 5


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return ex.run_variants(m=M, seed=SEED).set_index("variant")


def test_correctly_specified_filter_is_consistent(table):
    correct = table.loc["correct"]
    assert correct["NEES"] == pytest.approx(ex.STATE_DIM, abs=0.15)
    assert correct["NIS"] == pytest.approx(ex.OBS_DIM, abs=0.15)
    assert correct["var/S"] == pytest.approx(1.0, abs=0.1)
    for lag in ex.LB_LAGS:
        assert 0.02 <= correct[f"LB{lag}"] <= 0.10
    assert correct["KS"] < 0.02
    assert correct["NEES_gate"] == "pass"


def test_printed_innovation_variance_omits_the_observation_noise(table):
    assert table.loc["correct", "var/text"] > 10


def test_posterior_variance_drift_is_caught_by_nees_only(table):
    drift, correct = table.loc["F3: posterior-variance drift"], table.loc["correct"]
    assert drift["NEES"] > 2 * ex.STATE_DIM and drift["NEES_gate"] == "suspend"
    assert drift["NIS"] < 2 * ex.OBS_DIM and drift["KS"] < 0.02
    assert drift["agent_share"] > correct["agent_share"], "a shrinking P widens autonomy under u_t <= u_bar"


def test_understated_observation_noise_passes_the_printed_nees_gate_but_trips_nis(table):
    row = table.loc["R understated x0.2"]
    assert row["NEES"] < 2 * ex.STATE_DIM and row["NEES_gate"] == "pass"
    assert row["NIS"] > 2 * ex.OBS_DIM and row["KS"] > 0.05
    assert row["agent_share"] < 0.1


def test_invalid_configuration_fails_closed_to_almgren_chriss(table):
    row = table.loc["rho +20% (invalid)"]
    assert row["error"].startswith("ValueError") and row["agent_share"] == 0.0
    assert row["IS_gated"] == pytest.approx(row["IS_AC"]) and row["NEES_gate"] == "suspend"


def test_filter_errors_and_non_finite_observations_suspend_the_controller():
    ekf = ex.ExtendedKalmanFilter()
    belief = ekf.prior(3)
    ekf.step(belief, np.zeros(3), np.array([0.0, np.nan, 0.0]), np.full(3, math.log(ex.V0)))
    assert ekf.suspended.tolist() == [False, True, False]
    ekf.step(belief, np.zeros(5), np.zeros(3), np.zeros(3))
    assert ekf.error.startswith("ValueError") and ekf.suspended.all()
    assert ex.nees_gate_as_printed(math.nan)


def test_gate_routes_to_fallback_until_warm_up_and_on_non_finite_uncertainty():
    ekf = ex.ExtendedKalmanFilter()
    ekf.prior(2)
    gate = ex.GatedPolicy(TiltedACPolicy(), ekf)
    belief = Belief(np.array([-0.05, -0.05]), np.full(2, math.log(ex.V0)), np.array([0.0, np.nan]))
    q = np.full(2, 50_000.0)
    assert np.allclose(gate.propose(0, q, belief), ACPolicy().propose(0, q, belief))
    ekf.n_obs = ex.WARMUP
    v = gate.propose(0, q, belief)
    assert v[0] > ACPolicy().propose(0, q, belief)[0] and gate.on_agent[-1].tolist() == [True, False]


class _RaisingAgent:
    def propose(self, k, q, belief):
        raise RuntimeError("policy server unavailable")


class _NanAgent:
    def propose(self, k, q, belief):
        return np.full_like(q, np.nan)


class _WrongShapeAgent:
    def propose(self, k, q, belief):
        return np.zeros(len(q) + 1)


@pytest.mark.parametrize("agent", [_RaisingAgent(), _NanAgent(), _WrongShapeAgent()])
def test_a_failing_agent_falls_back_to_almgren_chriss(agent):
    ekf = ex.ExtendedKalmanFilter()
    gate = ex.GatedPolicy(agent, ekf)
    ep = simulate(gate, REGIME_3, 50, seed=2, belief_filter=ekf)
    assert np.allclose(ep.v, simulate(ACPolicy(), REGIME_3, 50, seed=2).v)
    assert not np.any(gate.on_agent)
    expected = {_RaisingAgent: "RuntimeError", _WrongShapeAgent: "ValueError"}.get(type(agent), "")
    assert gate.agent_error.split(":")[0] == expected


def test_closed_form_inverse_matches_numpy_and_flags_singular_matrices():
    a = np.array([[[2.0, 0.3], [0.3, 1.0]], [[1.0, 2.0], [2.0, 4.0]]])
    assert np.allclose(ex.inv2(a[:1]), np.linalg.inv(a[:1]))
    assert not np.all(np.isfinite(ex.inv2(a[1:])))


def test_variants_are_deterministic(table):
    pd.testing.assert_frame_equal(table, ex.run_variants(m=M, seed=SEED).set_index("variant"))


def test_gated_agent_never_leaves_the_safe_set():
    ekf = ex.ExtendedKalmanFilter(r_scale=0.2)
    ep = simulate(ex.GatedPolicy(TiltedACPolicy(), ekf), REGIME_3, 100, seed=1, belief_filter=ekf)
    assert np.allclose(ep.q[:, -1], 0.0) and np.all(ep.v >= 0)
