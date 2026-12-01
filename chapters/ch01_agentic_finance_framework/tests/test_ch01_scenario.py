"""Pins the book-scale NVDA scenario to the text's numbers, and NAV to the value they imply."""
from __future__ import annotations

import pytest

from agentic_spine import DistributionalRiskShield
from chapters.ch01_agentic_finance_framework.scenario import (
    COUNTEROFFER_NOTIONAL,
    NAV,
    NVDA_WEIGHT_AFTER_TEXT,
    ORDER_NOTIONAL,
    nvda_buy,
    nvda_scenario,
    post_action_weight,
)
from experiments.execution_spine import DEFAULT_SEED

N_SIMS = 20_000


def test_numbers_from_the_text():
    book, policy = nvda_scenario()
    # NAV is implied by the printed weights under cash funding: 75M / (14.2% - 8.1%) = USD 1.2295B.
    assert book.current_value == pytest.approx(75e6 / (0.142 - 0.081), rel=0.001)
    assert book.current_exposure["NVDA"] / NAV == pytest.approx(0.081)
    assert round(post_action_weight(book, nvda_buy(ORDER_NOTIONAL)), 3) == NVDA_WEIGHT_AFTER_TEXT
    assert policy.max_symbol_weight == 0.10
    assert policy.max_var_95 == pytest.approx(0.025 * NAV)


def test_no_holding_above_cap_before_trading():
    book, policy = nvda_scenario()
    assert max(abs(x) for x in book.current_exposure.values()) / NAV <= policy.max_symbol_weight


def test_order_rejected_on_concentration():
    book, policy = nvda_scenario()
    decision = DistributionalRiskShield(policy, n_simulations=N_SIMS, random_seed=DEFAULT_SEED).evaluate(
        nvda_buy(ORDER_NOTIONAL), book)
    assert decision.status == "reject"
    assert decision.deterministic_rules[-1] == "CONCENTRATION_CHECK"


@pytest.mark.parametrize("seed", [DEFAULT_SEED, 1, 2])
def test_counteroffer_allowed(seed: int):
    book, policy = nvda_scenario()
    decision = DistributionalRiskShield(policy, n_simulations=N_SIMS, random_seed=seed).evaluate(
        nvda_buy(COUNTEROFFER_NOTIONAL), book)
    assert decision.status == "allow"
    assert decision.distributional_report.var_95 < policy.max_var_95


def test_deterministic():
    assert nvda_scenario() == nvda_scenario()
