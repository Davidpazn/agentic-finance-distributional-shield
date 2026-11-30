"""Tests for ex08: Shapley efficiency, attribution's blind spot, and counterfactuals that go back to the shield."""
from __future__ import annotations

import math

import numpy as np
import pytest

from agentic_spine import ProposedAction, make_base_portfolio
from chapters.ch10_interpretability_safety.ex08_attribution_counterfactual import (
    BASELINE, CLEAN, CORRUPTED, REJECTED, SEARCH_STEP, SHIELD, agent_delta_w, counterfactuals, explain_rejection,
    lineage_flags, route_agent, shapley,
)


@pytest.fixture(scope="module")
def book():
    return make_base_portfolio()


@pytest.fixture(scope="module")
def report(book):
    return explain_rejection(*REJECTED, book)


def test_shapley_values_sum_to_delta_w():
    for x in (CLEAN, CORRUPTED):
        phi_0, phi = shapley(agent_delta_w, x, BASELINE)
        assert math.isclose(phi_0 + phi.sum(), agent_delta_w(x), abs_tol=1e-12)


def test_shapley_symmetry_and_dummy_axioms():
    phi_0, phi = shapley(lambda z: z[0] * z[1] + 0.0 * z[2], np.array([2.0, 2.0, 5.0]), np.zeros(3))
    assert math.isclose(phi[0], phi[1]) and phi[2] == 0.0 and math.isclose(phi_0 + phi.sum(), 4.0)


def test_shapley_weights_differ_from_banzhaf_on_a_three_way_interaction():
    _, phi = shapley(lambda z: z[0] * z[1] * z[2], np.array([1.0, 2.0, 3.0]), np.zeros(3))
    assert np.allclose(phi, [2.0, 2.0, 2.0])  # Banzhaf weights would give 1.5 each and miss f(x) = 6


def test_attribution_is_faithful_but_cannot_certify_the_input(book):
    _, phi = shapley(agent_delta_w, CORRUPTED, BASELINE)
    assert int(np.argmax(np.abs(phi))) == 4  # news_sentiment dominates
    delta_w, shield_status, route = route_agent(CORRUPTED, book)
    assert shield_status == "allow" and route == "escalate" and lineage_flags(CORRUPTED) == ["news_sentiment"]
    assert route_agent(CLEAN, book)[1:] == ("allow", "allow")


def test_counterfactuals_on_the_companion_policy(report, book):
    assert report["decision"].status == "reject"
    cf = report["counterfactuals"]
    assert cf == {"notional": 475_000.0, "existing_exposure": 525_000.0}
    assert math.isclose(cf["existing_exposure"] / book.current_value, 0.21)
    assert report["implied_sell"] == (125_000.0, "allow")


def test_counterfactual_is_minimal_and_only_a_resubmission(report, book):
    symbol, _ = REJECTED
    n_cf = report["counterfactuals"]["notional"]

    def status(n: float) -> str:
        return SHIELD.evaluate(ProposedAction(symbol=symbol, side="BUY", notional_value=n, rationale="cf"), book).status

    assert status(n_cf) == "allow" and status(n_cf + SEARCH_STEP) != "allow"


def test_no_counterfactual_for_a_restricted_symbol_and_bad_inputs_are_flagged(book):
    assert counterfactuals("GME", 250_000.0, book) == {"notional": None, "existing_exposure": None}
    assert lineage_flags(np.array([0.0, np.nan, 0.0, 0.0, 0.0])) == ["value"]


def test_lineage_flag_never_loosens_a_reject_and_nan_rejects(book):
    flagged_and_rejected = np.array([50.0, 0.0, 0.0, 0.0, 0.0])  # out of range; Delta w caps at 0.4, a 1M TSLA buy
    assert lineage_flags(flagged_and_rejected) == ["momentum"]
    assert route_agent(flagged_and_rejected, book)[1:] == ("reject", "reject")
    delta_w, status, route = route_agent(np.array([1.0, np.nan, 0.5, 0.3, 0.2]), book)
    assert math.isnan(delta_w) and status == "not evaluated (ValueError)" and route == "reject"


def test_rejection_report_is_deterministic(report, book):
    again = explain_rejection(*REJECTED, book)
    first, second = report["decision"], again["decision"]  # audit_id is random by design; compare the verdict
    assert (second.status, second.reason) == (first.status, first.reason)
    assert {k: v for k, v in again.items() if k != "decision"} == {k: v for k, v in report.items() if k != "decision"}
