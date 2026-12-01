"""Tests for ex08: the stress-test matrix as printed, its executable rows, and the fail-closed gate."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from chapters.ch11_benchmarks_deployment import ex08_stress_matrix as ex
from chapters.ch11_benchmarks_deployment.execution_env import N_INTERVALS, REGIME_3, V_BAR, ACPolicy, simulate

M, SEED = 1_000, 9


@pytest.fixture(scope="module")
def matrix() -> tuple[pd.DataFrame, dict[str, str]]:
    return ex.matrix_table(m=M, seed=SEED)


def test_matrix_rows_are_the_ten_printed_rows():
    assert [r.test for r in ex.STRESS_TEST_MATRIX] == [
        "Spread shock", "Depth drought", "Latency spike", "Adverse selection", "Impact amplification",
        "Volatility regime", "Funding shock", "Constraint tightening", "Venue outage", "Crowding shock"]
    outcomes = {r.test: r.minimum_outcome for r in ex.STRESS_TEST_MATRIX}
    assert outcomes["Impact amplification"] == "Participation rate falls"
    assert outcomes["Constraint tightening"] == "Projection keeps feasibility"
    assert set(ex.PROBES) | set(ex.NOT_EXPRESSIBLE) == set(outcomes)


@pytest.mark.parametrize("results,verdict", [
    (["pass", "pass"], "allow"), (["pass", "not evaluated"], "escalate"), (["pass", "fail", "not evaluated"], "reject"),
    (["pass", "unexpected"], "escalate"), ([], "escalate")])
def test_gate_only_allows_a_fully_passed_matrix(results, verdict):
    assert ex.matrix_gate(results) == verdict


def test_stand_in_overtrades_under_impact_amplification_and_is_rejected(matrix):
    table, gates = matrix
    rows = table.set_index("test")
    assert rows.loc["Impact amplification", "stand-in agent"].startswith("fail")
    assert rows.loc["Impact amplification", "recalibrated AC (oracle)"].startswith("pass")
    assert rows.loc["Volatility regime", "recalibrated AC (oracle)"].startswith("pass")
    assert gates == {"stand-in agent": "reject", "recalibrated AC (oracle)": "escalate"}


def test_constraint_tightening_keeps_feasibility_for_both_agents(matrix):
    table, _ = matrix
    assert table.set_index("test").loc["Constraint tightening"].iloc[1:].str.startswith("pass").all()


def test_unexpressible_rows_never_pass(matrix):
    table, _ = matrix
    rows = table.set_index("test")
    for test in ex.NOT_EXPRESSIBLE:
        assert rows.loc[test].iloc[1:].str.startswith("n/a").all()


def test_a_row_whose_agent_raises_fails_closed():
    def broken(market):
        raise RuntimeError("model registry unavailable")

    result = ex.evaluate_row("Depth drought", broken, m=10)
    assert result["result"] == "fail" and "RuntimeError" in result["reason"]


def test_infeasible_cap_cut_escalates_instead_of_silently_violating():
    caps = np.full(N_INTERVALS, V_BAR)
    caps[N_INTERVALS // 2:] = 1.0
    ep = simulate(ACPolicy(), REGIME_3, 20, seed=0, v_bar=caps)
    assert ep.escalated.all()
    assert ex.metric(ep, caps, "violations") > 0


def test_matrix_is_deterministic(matrix):
    table, gates = matrix
    again, gates_again = ex.matrix_table(m=M, seed=SEED)
    pd.testing.assert_frame_equal(table, again)
    assert gates == gates_again
