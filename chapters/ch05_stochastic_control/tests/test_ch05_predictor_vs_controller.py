"""Tests for ex01: Definition (Predictor), Definition (Controller), Example (Mean-preserving spread)."""
from __future__ import annotations

import numpy as np
import pytest

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from chapters.ch05_stochastic_control.ex01_predictor_vs_controller import (
    GAMMA_MV,
    LAMBDA_MV,
    controller,
    predictor,
    predictor_signal_as_order,
    run_scenarios,
    synthetic_history,
)

N_SIMS = 5_000


@pytest.fixture(scope="module")
def rows() -> dict[str, dict]:
    return {row["case"].split(":")[0]: row for row in run_scenarios(n_simulations=N_SIMS)}


def test_same_mean_different_variance_gives_the_example_optimizer(rows: dict[str, dict]) -> None:
    calm, spread = predictor("AAPL", synthetic_history(0.001, 0.01)), predictor("AAPL", synthetic_history(0.001, 0.03))
    assert calm["mean"] == pytest.approx(spread["mean"], abs=1e-15)
    # a* = E[X] / (gamma + lambda Var X), Example (Mean-preserving spread)
    assert rows["calm"]["a_star"] == pytest.approx(0.001 / (GAMMA_MV + LAMBDA_MV * 0.01**2), abs=0.01)
    assert rows["spread"]["a_star"] == pytest.approx(0.001 / (GAMMA_MV + LAMBDA_MV * 0.03**2), abs=0.01)
    a_grid = np.linspace(0, 1e6, 100_001)
    j_calm = a_grid * 0.001 - 0.5 * a_grid**2 * (GAMMA_MV + LAMBDA_MV * 0.01**2)
    assert a_grid[np.argmax(j_calm)] == pytest.approx(rows["calm"]["a_star"], abs=10.0)


def test_controller_respects_feasibility_and_defers_to_shield(rows: dict[str, dict]) -> None:
    assert rows["confident"]["proposal"]["notional_value"] == pytest.approx(475_000.0)  # 45% of 2.5M minus 650k
    assert rows["confident"]["status"] == "allow"
    assert rows["vol under-forecast"]["status"] == "reject"
    assert rows["vol under-forecast"]["reason"].startswith("Tail-loss probability")


def test_bare_signal_is_not_an_action() -> None:
    assert predictor_signal_as_order("AAPL", "BUY") == ["notional_value", "rationale"]


def test_fail_closed_paths(rows: dict[str, dict]) -> None:
    assert rows["predictor failed"]["status"] == "reject"
    assert "ValueError" in rows["predictor failed"]["reason"]
    assert rows["malformed belief"]["status"] == "reject"
    assert rows["malformed belief"]["reason"] == "failed closed on ValidationError: invalid variance"


def test_shield_exception_fails_closed() -> None:
    class BrokenShield(DistributionalRiskShield):
        def evaluate(self, proposal, portfolio_state):  # type: ignore[override]
            raise TimeoutError("risk engine timed out")

    decision = controller({"symbol": "AAPL", "mean": 0.001, "variance": 1e-4}, make_base_portfolio(),
                          core_policy(), BrokenShield(core_policy()))
    assert decision.status == "reject"
    assert "TimeoutError" in decision.reason


def test_deterministic_rows() -> None:
    first, second = run_scenarios(n_simulations=N_SIMS), run_scenarios(n_simulations=N_SIMS)
    assert [r["row_id"] for r in first] == [r["row_id"] for r in second]
