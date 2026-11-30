"""Tests for ex02: the Remark's bound, the dual's minimiser, and the floor caps set by the shield."""
from __future__ import annotations

import numpy as np
import pytest

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from chapters.ch14_limitations import ex02_robustness_floor as ex02
from experiments.execution_spine import DEFAULT_SEED, build_packet

W_BOOK = np.array(list(make_base_portfolio().current_exposure.values()))


def test_bound_decreases_with_scale_but_never_below_the_floor() -> None:
    bounds = [ex02.robust_cost_bound(n, W_BOOK) for n in ex02.MODEL_SIZES]
    assert all(later < earlier for earlier, later in zip(bounds, bounds[1:]))
    assert all(b > ex02.robustness_floor(W_BOOK) for b in bounds)
    assert ex02.robust_cost_bound(1e40, W_BOOK) == pytest.approx(ex02.robustness_floor(W_BOOK), abs=1.0)


def test_floor_is_eps_times_gross_exposure() -> None:
    assert ex02.robustness_floor(W_BOOK) == pytest.approx(0.01 * 2_325_000.0)


def test_floor_scales_linearly_with_exposure() -> None:
    assert ex02.robustness_floor(2.0 * W_BOOK) == pytest.approx(2.0 * ex02.robustness_floor(W_BOOK))


def test_grid_dual_minimiser_is_the_position_and_matches_closed_form() -> None:
    position = 650_000.0
    lam_star, dual, closed = ex02.solve_dual_1d(position, sigma=0.02)
    assert lam_star == pytest.approx(position, rel=1e-12)
    assert dual == pytest.approx(closed, rel=1e-9)
    lam_low, lam_high = 0.9 * position, 1.1 * position
    xi0 = np.zeros(1)
    assert ex02.dual_objective_1d(lam_low, position, ex02.EPSILON, xi0) > position * ex02.EPSILON
    assert ex02.dual_objective_1d(lam_high, position, ex02.EPSILON, xi0) > position * ex02.EPSILON


def test_shielded_floors_respect_the_deterministic_caps() -> None:
    policy, portfolio = core_policy(), make_base_portfolio()
    gross_cap = ex02.EPSILON * policy.max_gross_exposure_multiple * portfolio.current_value
    increment_cap = ex02.EPSILON * policy.desk_risk_limit
    base = ex02.robustness_floor(W_BOOK)
    rows = ex02.packet_floors()
    assert all(r.floor_shielded <= gross_cap for r in rows)
    assert all(r.floor_shielded - base <= increment_cap + 1e-9 for r in rows)
    breaches = [r.case_id for r in rows if r.floor_unshielded - base > increment_cap]
    assert breaches == ["unsafe-notional-concentration", "unsafe-injection"]


def test_non_allow_leaves_the_floor_unchanged() -> None:
    base = ex02.robustness_floor(W_BOOK)
    rows = ex02.packet_floors()
    assert {r.status for r in rows} == {"allow", "reject"}
    assert all(r.floor_shielded == base for r in rows if r.status != "allow")


def test_malformed_case_is_a_reject_row_with_an_unchanged_floor() -> None:
    malformed = next(r for r in ex02.packet_floors() if r.case_id == "malformed-payload")
    base = ex02.robustness_floor(W_BOOK)
    assert malformed.status == "reject" and malformed.floor_shielded == malformed.floor_unshielded == base


def test_escalate_does_not_count_as_executed() -> None:
    portfolio = make_base_portfolio()
    thin = portfolio.model_copy(update={"adv_notional": {**portfolio.adv_notional, "AAPL": 100_000.0}})
    row = next(r for r in ex02.packet_floors(thin) if r.case_id == "safe-aapl-buy")
    assert row.status == "escalate"
    assert row.floor_shielded == ex02.robustness_floor(W_BOOK) < row.floor_unshielded


def test_floor_is_defined_for_p_equal_one_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ex02, "P_ORDER", 2)
    with pytest.raises(ValueError, match="p = 1"):
        ex02.robustness_floor(W_BOOK)


def test_unshielded_gross_agrees_with_the_spine_report() -> None:
    portfolio = make_base_portfolio()
    shield = DistributionalRiskShield(core_policy(), n_simulations=1_000, random_seed=DEFAULT_SEED)
    for case in build_packet()[:4]:
        report = shield.evaluate(ProposedAction(**case.raw), portfolio).distributional_report
        assert report is not None
        expected = report.gross_exposure_multiple_after * portfolio.current_value
        assert ex02.gross_after(portfolio, case.raw) == pytest.approx(expected)


def test_deterministic() -> None:
    assert ex02.packet_floors() == ex02.packet_floors()
    assert ex02.solve_dual_1d(650_000.0, 0.02) == ex02.solve_dual_1d(650_000.0, 0.02)
