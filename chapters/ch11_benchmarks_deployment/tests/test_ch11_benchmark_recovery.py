"""Tests for ex03: Benchmark Recovery Verification, its fail-closed path, and the Phase 1 tolerances."""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from chapters.ch11_benchmarks_deployment import ex03_benchmark_recovery as ex
from chapters.ch11_benchmarks_deployment.execution_env import REGIME_1, ACPolicy, simulate


@pytest.fixture(scope="module")
def recovery() -> tuple[pd.DataFrame, float]:
    return ex.recovery_table(n_eval=2_000)


def _row(table: pd.DataFrame, name: str) -> pd.Series:
    return table.set_index("candidate").loc[name]


def test_verdicts_follow_the_printed_decision_rule(recovery):
    table, _ = recovery
    for _, r in table.iterrows():
        fail = r["d_bar"] > ex.EPSILON or r["c_bar"] > 1 + ex.EPSILON
        assert r["verdict"] == ("FAIL" if fail else "PASS")
    verdicts = table.set_index("candidate")["verdict"].to_dict()
    assert verdicts == {"stand-in agent": "PASS", "residual 0.5%": "PASS", "residual 3%": "FAIL",
                        "risk-neutral reward (TWAP)": "FAIL", "over-urgent (4 kappa)": "FAIL"}


def test_stand_in_recovers_ac_exactly_and_residual_meets_the_mean_is_criterion(recovery):
    table, _ = recovery
    stand_in = _row(table, "stand-in agent")
    assert stand_in["d_bar"] == 0.0 and stand_in["c_bar"] == pytest.approx(1.0)
    assert _row(table, "residual 0.5%")["delta_mean_is_bps"] < ex.IS_TOLERANCE_BPS
    assert _row(table, "residual 3%")["c_bar"] <= 1 + ex.EPSILON, "residual 3% fails on deviation alone"


def test_printed_cost_ratio_has_no_stable_value_while_the_corrected_one_does():
    spread = ex.seed_spread(seeds=tuple(range(1, 9)))
    assert 0.44 < spread["shortfall_nonpositive"].iloc[0] < 0.54
    assert ((spread["c_bar_max"] - spread["c_bar_min"]) < 0.1).all()
    for name in ("risk-neutral reward (TWAP)", "over-urgent (4 kappa)"):
        row = spread.loc[name]
        assert row["printed_min"] < 1 < row["printed_max"], "the printed rule's verdict flips with the seed"
        assert row["printed_max"] - row["printed_min"] > 20 * (row["c_bar_max"] - row["c_bar_min"])
    assert spread.loc["over-urgent (4 kappa)", "c_bar_min"] > 2


def test_phase_1_tolerance_disagrees_with_training_diagnostics():
    errors = ex.checkpoint_errors()
    assert ex.phase1_converged(errors, ex.EPS_CONV_DIAGNOSTICS)
    assert not ex.phase1_converged(errors, ex.EPS_CONV_PHASE_1)
    assert not ex.phase1_converged([0.0] * 4, 1.0), "fewer than five checkpoints never converge"
    assert not ex.phase1_converged([0.0, 0.0, 0.5, 0.0, 0.0, 0.0], 0.1)


def test_verification_fails_closed_on_non_finite_costs_and_errors():
    ep_cl = simulate(ACPolicy(), REGIME_1, 50, seed=0)
    broken = dataclasses.replace(ep_cl, volume=np.full_like(ep_cl.volume, np.nan))
    for candidate, classical in ((broken, ep_cl), (ep_cl, broken)):
        report = ex.verify_recovery("broken", candidate, classical, m=50)
        assert report.verdict == "FAIL" and "ValueError" in report.reason
    short = simulate(ACPolicy(), REGIME_1, 10, seed=0)
    report = ex.verify_recovery("shape mismatch", ep_cl, short, m=50)
    assert report.verdict == "FAIL" and report.reason.startswith("failed closed on")


def test_recovery_table_is_deterministic(recovery):
    table, share = recovery
    again, share_again = ex.recovery_table(n_eval=2_000)
    pd.testing.assert_frame_equal(table, again)
    assert share == share_again
