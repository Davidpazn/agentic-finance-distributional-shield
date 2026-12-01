"""Tests for ex09: the encoded feasible set, its projection, and the convex committee aggregate."""
from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.optimize import minimize_scalar

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from chapters.appA_technical_appendices.ex09_feasible_set_committee import (
    COMMITTEE, DEFAULT_ACTION, SpecialistProposal, committee_action, committee_objective, feasible_interval,
    project, shield_route)

ENCODED_RULES = {"NOTIONAL_LIMIT_CHECK", "LONG_ONLY_CHECK", "GROSS_EXPOSURE_CHECK", "CONCENTRATION_CHECK"}


@pytest.fixture(scope="module")
def setting():
    book, policy = make_base_portfolio(), core_policy()
    shield = DistributionalRiskShield(policy, n_simulations=20_000, random_seed=20260131)
    return book, policy, shield, feasible_interval("NVDA", book, policy)


def test_gamma_endpoints_are_the_binding_limits(setting):
    book, policy, _, gamma = setting
    assert gamma == (-book.current_exposure["NVDA"],
                     policy.max_symbol_weight * book.current_value - book.current_exposure["NVDA"])
    assert gamma == (-200_000.0, 925_000.0)


def gate_reject(shield, book, symbol, a):
    """The last rule a rejecting shield evaluated for a signed trade, or None if it did not reject."""
    decision = shield.evaluate(ProposedAction(symbol=symbol, side="BUY" if a > 0 else "SELL",
                                              notional_value=abs(a), rationale="test"), book)
    return decision.deterministic_rules[-1] if decision.status == "reject" else None


def test_desk_limit_binds_for_us10y(setting):
    book, policy, shield, _ = setting
    assert feasible_interval("US10Y", book, policy) == (0.0, policy.desk_risk_limit)
    assert gate_reject(shield, book, "US10Y", policy.desk_risk_limit + 1.0) == "NOTIONAL_LIMIT_CHECK"


def test_gross_limit_binds_near_the_gross_cap(setting):
    book, policy, shield, _ = setting
    crowded = book.model_copy(update={"current_exposure": {**book.current_exposure, "TLT": 1_100_000.0}})
    low, high = feasible_interval("NVDA", crowded, policy)
    assert (low, high) == pytest.approx((-200_000.0, 875_000.0))
    assert gate_reject(shield, crowded, "NVDA", high + 1.0) == "GROSS_EXPOSURE_CHECK"
    assert gate_reject(shield, crowded, "NVDA", high) not in ENCODED_RULES


def test_gamma_can_exclude_hold_when_the_book_already_breaches_a_limit(setting):
    book, policy, shield, _ = setting
    gamma = feasible_interval("HY_CDS", book, policy)  # short 100,000 under a long-only policy
    assert gamma == (100_000.0, policy.desk_risk_limit) and not gamma[0] <= 0.0 <= gamma[1]
    assert project(0.0, gamma) == 100_000.0  # projection forces a trade
    assert shield_route(0.0, shield, book) == ("no trade", "no order for the shield to evaluate", None)


def test_projection_is_idempotent_and_non_expansive(setting):
    gamma = setting[3]
    grid = np.linspace(-2e6, 3e6, 101)
    for a in grid:
        assert project(project(a, gamma), gamma) == project(a, gamma)
        assert gamma[0] <= project(a, gamma) <= gamma[1]
    for a, b in zip(grid[:-1], grid[1:]):
        assert abs(project(a, gamma) - project(b, gamma)) <= abs(a - b)


def test_projected_actions_never_fail_an_encoded_gate(setting):
    book, _, shield, gamma = setting
    for a_raw in np.linspace(-1e6, 3e6, 21):
        a = project(a_raw, gamma)
        if a == 0.0:
            continue
        decision = shield.evaluate(ProposedAction(symbol="NVDA", side="BUY" if a > 0 else "SELL",
                                                  notional_value=abs(a), rationale="test"), book)
        if decision.status == "reject":
            assert decision.deterministic_rules[-1] not in ENCODED_RULES


def test_projection_is_not_complete_tail_risk_is_not_encoded(setting):
    book, _, shield, gamma = setting
    status, reason, fallback = shield_route(project(1_500_000.0, gamma), shield, book)
    assert (status, fallback) == ("reject", DEFAULT_ACTION) and "Tail-loss probability" in reason


def test_closed_form_committee_action_is_the_unique_minimiser(setting):
    book, _, _, gamma = setting
    a_com = committee_action(COMMITTEE, gamma, book)
    numeric = minimize_scalar(lambda a: committee_objective(a, COMMITTEE, book), bounds=gamma, method="bounded",
                              options={"xatol": 1e-3})
    assert a_com == pytest.approx(numeric.x, abs=1.0)
    grid = np.linspace(*gamma, 2001)
    values = [committee_objective(a, COMMITTEE, book) for a in grid]
    assert abs(grid[int(np.argmin(values))] - a_com) <= grid[1] - grid[0]
    # strict convexity: every chord lies above the curve
    for x, y in zip(grid[:-2:100], grid[2::100]):
        assert committee_objective(0.5 * (x + y), COMMITTEE, book) < 0.5 * (
            committee_objective(x, COMMITTEE, book) + committee_objective(y, COMMITTEE, book))


def test_committee_aggregate_lands_on_the_boundary_when_the_free_optimum_is_outside(setting):
    book, _, _, gamma = setting
    bullish = [p.model_copy(update={"proposed_signed_notional": 5e6}) for p in COMMITTEE]
    assert committee_action(bullish, gamma, book) == gamma[1]


def test_committee_is_shielded_after_aggregation(setting):
    book, _, shield, gamma = setting
    status, _, fallback = shield_route(committee_action(COMMITTEE, gamma, book), shield, book)
    assert status == "reject" and fallback == DEFAULT_ACTION


def test_empty_gamma_and_degenerate_objective_fail_closed(setting):
    book, policy, _, gamma = setting
    with pytest.raises(ValueError):
        feasible_interval("GME", book, policy)
    with pytest.raises(ValueError):
        feasible_interval("ZZZZ", book, policy)
    crowded = book.model_copy(update={"current_exposure": {**book.current_exposure, "AAPL": 1_200_000.0}})
    with pytest.raises(ValueError):
        feasible_interval("NVDA", crowded, policy)
    over_gross = book.model_copy(update={"current_exposure": {  # every name under the cap, gross above it
        **book.current_exposure, "AAPL": 1_100_000.0, "MSFT": 1_100_000.0, "TSLA": 1_100_000.0, "JPM": 1_100_000.0}})
    with pytest.raises(ValueError, match="no admissible trade"):
        feasible_interval("NVDA", over_gross, policy)
    silent = [p.model_copy(update={"confidence": 0.0}) for p in COMMITTEE]
    with pytest.raises(ValueError):
        committee_action(silent, gamma, book, lam=0.0, eta=0.0)
    with pytest.raises(ValidationError):
        SpecialistProposal(role="risk", agent_name="risk-09", confidence=1.5, proposed_signed_notional=0.0,
                           reason="x")


def test_deterministic(setting):
    book, _, _, gamma = setting
    assert committee_action(COMMITTEE, gamma, book) == committee_action(COMMITTEE, gamma, book)
