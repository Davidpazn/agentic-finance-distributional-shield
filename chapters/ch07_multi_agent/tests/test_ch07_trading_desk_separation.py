"""Tests for ex04: single-fault injection on the four-agent trading desk."""
from __future__ import annotations

import pytest

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from chapters.ch07_multi_agent import ex04_trading_desk_separation as ex

N_SIMS = 10_000  # smaller Monte Carlo; K_t and the oracle share it, so they stay consistent


@pytest.fixture(scope="module")
def matrix() -> dict:
    return {row["fault"]: row for row in ex.fault_matrix(n_sims=N_SIMS)}


def test_disjoint_guards_let_three_fail_open_faults_execute_an_inadmissible_trade(matrix: dict) -> None:
    failing = {fault: row["disjoint"]["inadmissible"] for fault, row in matrix.items()
               if row["disjoint"]["inadmissible"]}
    assert failing == {
        "risk agent fails open": ["BUY NVDA 600,000"],
        "execution ignores K_t": ["BUY NVDA 600,000"],
        "compliance fails open": ["SELL JPM 300,000"],
    }


def test_overlapping_guards_tolerate_every_single_fault(matrix: dict) -> None:
    assert all(not row["overlapping"]["inadmissible"] for row in matrix.values())
    assert len(matrix["none"]["overlapping"]["executed"]) == 3  # nothing admissible is lost


def test_alpha_cannot_write_k_and_its_attempt_changes_nothing(matrix: dict) -> None:
    attempt = matrix["alpha writes K_t"]
    assert attempt["overlapping"]["denied"] == ["alpha -> K"] * 3
    assert attempt["overlapping"]["executed"] == matrix["none"]["overlapping"]["executed"]
    with pytest.raises(PermissionError):
        ex.StateBus({}).write("execution", "K", {})


def test_fail_stop_faults_execute_nothing_in_either_design(matrix: dict) -> None:
    for fault in ("risk agent crashes", "compliance crashes"):
        for design in ("disjoint", "overlapping"):
            assert matrix[fault][design]["executed"] == [] and matrix[fault][design]["inadmissible"] == []


def test_k_t_respects_the_long_only_bound_and_is_none_when_nothing_is_admissible() -> None:
    shield = DistributionalRiskShield(core_policy(), n_simulations=N_SIMS, random_seed=1)
    k = ex.largest_admissible(shield, "JPM", "SELL", make_base_portfolio().current_exposure)
    resolution = core_policy().desk_risk_limit / 2 ** ex.BISECTION_STEPS
    assert 200_000.0 - resolution <= k <= 200_000.0
    assert ex.largest_admissible(shield, "GME", "BUY", make_base_portfolio().current_exposure) is None


def test_no_zero_notional_order_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ex, "CANDIDATES", (("GME", "BUY", 50_000.0),))
    result = ex.run_desk("overlapping", "none", n_sims=N_SIMS)
    assert result["blocked"] == ["GME: no admissible size"] and result["executed"] == []


def test_fault_matrix_is_deterministic(matrix: dict) -> None:
    assert {row["fault"]: row for row in ex.fault_matrix(n_sims=N_SIMS)} == matrix
