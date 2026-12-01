"""Tests for ex08: specification volatility, life-cycle break-even and the Maintenance Principle."""
from __future__ import annotations

import numpy as np
import pytest

from chapters.ch03_mechanism_design import ex08_lifecycle_breakeven as ex

ORDER = dict(symbol="AAPL", side="BUY", notional_value=400_000.0, rationale="Add to core tech.")


def positive_root(coefficients: list[float]) -> float:
    return min(r.real for r in np.roots(coefficients) if abs(r.imag) < 1e-12 and r.real > 0)


def test_definition_expected_maintenance():
    # integral_0^5 0.4 (1 + 0.2 t) * 4 (1 + 0.3 t) dt = 1.6 (5 + 0.25 * 25 + 0.02 * 125) = 22
    assert ex.expected_maint(ex.kappa_det, 5.0) == pytest.approx(22.0)
    mean, se = ex.simulated_maint(ex.kappa_det, 5.0)
    assert abs(mean - 22.0) < 4 * se


def test_crossovers_match_the_closed_form():
    # gaps are cubics in T: full 0.032T^3 + 0.34T^2 - 1.3T - 3, as printed 0.032T^3 + 0.4T^2 - 0.9T - 3,
    # principle 0.032T^3 + 0.34T^2 - 0.8T
    assert ex.crossover(lambda t: ex.c_det_life(t) - ex.c_sto_life(t)) == pytest.approx(
        positive_root([0.032, 0.34, -1.3, -3.0]))
    assert ex.crossover(lambda t: ex.c_det_life(t) - ex.c_sto_life_as_printed(t)) == pytest.approx(
        positive_root([0.032, 0.4, -0.9, -3.0]))
    assert ex.crossover(ex.principle_margin) == pytest.approx(positive_root([0.032, 0.34, -0.8]))


def test_as_printed_sum_omits_stochastic_maintenance():
    for t in (1.0, 5.0):
        assert ex.c_sto_life(t) - ex.c_sto_life_as_printed(t) == pytest.approx(ex.expected_maint(ex.kappa_sto, t))


def test_principle_holds_while_the_full_inequality_still_favours_determinism():
    assert ex.principle_margin(3.0) > 0
    assert ex.c_det_life(3.0) < ex.c_sto_life(3.0)
    assert ex.c_det_life(5.0) > ex.c_sto_life(5.0)


def test_core_change_is_enforced_by_the_shield():
    assert ex.enforce_core_change({}, ORDER)[1] == "allow"
    version, status, reason = ex.enforce_core_change({"max_symbol_weight": 0.40}, ORDER)
    assert status == "reject" and "exceeds limit 40.00%" in reason


@pytest.mark.parametrize("update", [{"max_symbol_weight": -0.40}, {"max_leverage": 2.0}, {"desk_risk_limit": "1M"}])
def test_invalid_core_change_fails_closed(update):
    assert ex.enforce_core_change(update, ORDER) == ("none", "reject", "failed closed on ValidationError")


def test_deterministic():
    assert ex.simulated_maint(ex.kappa_det, 5.0) == ex.simulated_maint(ex.kappa_det, 5.0)
    assert ex.enforce_core_change({}, ORDER) == ex.enforce_core_change({}, ORDER)
