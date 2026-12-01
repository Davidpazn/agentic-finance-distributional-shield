"""Tests for ex05: projection onto K_t and the venue-split sub-problem."""
from __future__ import annotations

import numpy as np
import pytest

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from chapters.ch07_multi_agent import ex05_hierarchical_coordination as ex


@pytest.fixture(scope="module")
def inputs() -> dict:
    return ex.desk_inputs()


@pytest.fixture(scope="module")
def targets(inputs: dict) -> dict:
    return ex.targets(inputs)


def test_position_reading_is_admissible_and_equals_the_trade_set_projection(inputs: dict, targets: dict) -> None:
    assert np.clip(targets["q_star"], inputs["lo"], inputs["hi"]).sum() > float(inputs["budget"])  # budget binds
    assert ex.violation(inputs["q_prev"] + targets["u_position_reading"], inputs) == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(targets["u_trade_set"], targets["u_position_reading"], atol=1e-6)


def test_targets_respect_the_desk_limit(targets: dict) -> None:
    assert np.abs(targets["u_position_reading"]).max() <= core_policy().desk_risk_limit


def test_trade_on_position_box_cannot_sell_and_breaches_k(inputs: dict, targets: dict) -> None:
    printed, q_prev = targets["u_trade_on_position_box"], inputs["q_prev"]
    assert printed.min() >= 0.0 and targets["u_position_reading"].min() < 0.0
    breach = ex.violation(q_prev + printed, inputs)
    assert breach == pytest.approx((q_prev + printed).sum() - float(inputs["budget"]))
    assert breach > 0.0


def test_projection_is_the_closest_admissible_point(inputs: dict) -> None:
    y = np.array([2.0e6, -1.0e5, 3.0e6, 5.0e5])
    lo, hi, budget = np.zeros(4), np.full(4, 1.5e6), 2.5e6
    x = ex.project_box_budget(y, lo, hi, budget)
    assert x.sum() == pytest.approx(budget) and np.all(x >= lo) and np.all(x <= hi)
    rng = np.random.default_rng(0)
    for _ in range(200):
        z = ex.project_box_budget(rng.uniform(0, 1.5e6, 4), lo, hi, budget)
        assert np.linalg.norm(y - x) <= np.linalg.norm(y - z) + 1e-6


def test_empty_admissible_set_fails_closed() -> None:
    with pytest.raises(ValueError, match="empty"):
        ex.project_box_budget(np.ones(2), np.array([1.0, 1.0]), np.array([2.0, 2.0]), budget=1.0)


@pytest.mark.parametrize("u_target", [1_125_000.0, -400_000.0, 2_000.0])
def test_venue_split_equalises_marginal_cost_and_matches_slsqp(u_target: float) -> None:
    split = ex.split_across_venues(u_target)
    assert split.sum() == pytest.approx(u_target) and np.all(np.sign(split[split != 0]) == np.sign(u_target))
    active = np.abs(split) > 1e-6
    marginal = (1 + ex.BETA) * ex.ETA * np.abs(split) ** ex.BETA + ex.FEE
    np.testing.assert_allclose(marginal[active], marginal[active][0], rtol=1e-6)
    assert np.all(marginal[~active] >= marginal[active][0] - 1e-12)  # idle venues are not cheaper at the margin
    numeric = ex.split_numerically(u_target)
    assert ex.venue_cost(split) <= ex.venue_cost(numeric) * (1 + 1e-9)
    np.testing.assert_allclose(split, numeric, rtol=1e-3, atol=1.0)


def test_small_orders_skip_the_expensive_venue() -> None:
    assert ex.split_across_venues(2_000.0)[0] == 0.0


def test_only_legs_the_shield_allows_on_the_running_book_are_filled(targets: dict) -> None:
    symbols = make_base_portfolio().symbols
    reports = ex.execute(symbols, targets["u_position_reading"])
    shield, book = DistributionalRiskShield(core_policy(), random_seed=ex.DEFAULT_SEED,
                                            n_simulations=ex.DEFAULT_N_SIMS), make_base_portfolio()
    for r in reports:
        leg = ProposedAction(symbol=r.symbol, side="BUY" if r.u_target > 0 else "SELL",
                             notional_value=abs(r.u_target), rationale="independent re-check")
        assert shield.evaluate(leg, book).status == r.status
        if r.status == "allow":
            assert r.u_realized == pytest.approx(r.u_target)
            exposure = {**book.current_exposure, r.symbol: book.current_exposure[r.symbol] + r.u_target}
            book = book.model_copy(update={"current_exposure": exposure})
        else:
            assert r.u_realized == 0.0 and r.cost == 0.0
    assert [r.symbol for r in reports if r.status != "allow"] == ["NVDA"]


def test_targets_and_reports_are_deterministic(inputs: dict, targets: dict) -> None:
    again = ex.targets(ex.desk_inputs())
    assert all(np.array_equal(again[k], targets[k]) for k in targets)
    symbols = ["AAPL", "NVDA"]
    assert ex.execute(symbols, np.array([1e5, -2e5])) == ex.execute(symbols, np.array([1e5, -2e5]))
