"""Tests for ex07: latency-adjusted value of information, fallback dominance, and the tool-card gate."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import norm

from chapters.appA_technical_appendices import ex07_tool_option_fallback as ex07
from chapters.appA_technical_appendices.ex07_tool_option_fallback import (
    MAX_TOOL_FAILURE_PROBABILITY, decide, fallback_value, informed_value, pending_authority_gate, quote_tool, sup_q)


def test_sup_q_is_the_clipped_quadratic_optimum():
    assert float(sup_q(np.array(1.0))) == pytest.approx(1.0)  # a* = 2, Q = 2 - 1
    assert float(sup_q(np.array(-1.0))) == 0.0  # Gamma starts at zero: do not trade
    assert float(sup_q(np.array(10.0))) == pytest.approx(ex07.A_MAX * 10.0 - 0.5 * ex07.ETA * ex07.A_MAX**2)


def test_informed_value_matches_closed_form_without_latency_costs(monkeypatch):
    # beta = rho = 1 and no position cap: E[sup Q] = E[(theta^+)^2] / (2 eta) for theta ~ N(mu, s^2)
    monkeypatch.setattr(ex07, "BETA", 1.0)
    monkeypatch.setattr(ex07, "RHO", 1.0)
    monkeypatch.setattr(ex07, "A_MAX", math.inf)
    mu, s = ex07.MU_0, ex07.S_0
    positive_second_moment = (mu**2 + s**2) * norm.cdf(mu / s) + mu * s * norm.pdf(mu / s)
    assert informed_value(2.0) == pytest.approx(positive_second_moment / (2 * ex07.ETA), rel=0.02)


def test_informed_value_matches_a_deterministic_sum_over_latency():
    # E[beta^tau sup Q(rho^tau theta)] = sum_tau P(tau) beta^tau integral sup Q(rho^tau theta) phi(theta) dtheta
    q = 1.0 / ex07.MEAN_LATENCY_STEPS
    expected = 0.0
    for tau in range(1, 80):
        edge_integral, _ = integrate.quad(
            lambda th: float(sup_q(np.array(ex07.RHO**tau * th))) * norm.pdf(th, ex07.MU_0, ex07.S_0),
            ex07.MU_0 - 10 * ex07.S_0, ex07.MU_0 + 10 * ex07.S_0, limit=200)
        expected += (1 - q) ** (tau - 1) * q * ex07.BETA**tau * edge_integral
    assert informed_value(ex07.MEAN_LATENCY_STEPS) == pytest.approx(expected, rel=0.005)


def test_latency_lowers_the_value_of_information():
    assert informed_value(1.0) > informed_value(2.0) > informed_value(6.0)


def test_lvoi_is_the_printed_difference():
    decision = decide(quote_tool())
    assert decision.lvoi == pytest.approx(decision.v_success - decision.v_no_tool - ex07.TOOL_COST)
    assert decision.lvoi > 0


def test_dominance_flips_at_the_break_even_failure_probability():
    p_star = decide(quote_tool(fallback="act-on-stale-quote")).break_even_failure_probability
    assert 0 < p_star < MAX_TOOL_FAILURE_PROBABILITY
    for p_f, expected in ((p_star - 0.01, True), (p_star + 0.01, False)):
        d = decide(quote_tool(fallback="act-on-stale-quote", failure_probability=p_f))
        option_value = (1 - p_f) * d.v_success + p_f * d.v_fallback - ex07.TOOL_COST
        assert (option_value >= d.v_no_tool) is expected and d.call_tool is expected
    above = decide(quote_tool(fallback="act-on-stale-quote", failure_probability=p_star + 0.01))
    assert above.lvoi > 0 and above.reasons == ["fallback dominance fails"]  # informative, still not worth it


def test_better_fallback_raises_the_break_even():
    p_star = {f: decide(quote_tool(fallback=f)).break_even_failure_probability
              for f in ("act-on-stale-quote", "hold", "act-on-prior")}
    assert p_star["act-on-stale-quote"] < p_star["hold"] < p_star["act-on-prior"]
    assert fallback_value("hold") == 0.0


@pytest.mark.parametrize("changes, reason", [
    ({"fallback": None}, "no pre-approved admissible fallback"),
    ({"fallback": "liquidate"}, "no pre-approved admissible fallback"),
    ({"failure_probability": 0.40}, "failure probability 40% above the budget 30%"),
    ({"admissible_fallbacks": ["page-a-human"], "fallback": "page-a-human"}, "valuation failed: KeyError"),
])
def test_tool_card_gate_fails_closed(changes, reason):
    decision = decide(quote_tool(**changes))
    assert not decision.call_tool and decision.reasons == [reason]


def test_nan_budget_fails_closed():
    decision = decide(quote_tool(), max_failure_probability=float("nan"))
    assert not decision.call_tool and decision.reasons[0].startswith("failure probability")


def test_an_uninformative_tool_is_skipped_even_when_dominance_holds(monkeypatch):
    monkeypatch.setattr(ex07, "fallback_value", lambda fallback: 1e6)  # a fallback far better than any success
    decision = decide(quote_tool(cost=10.0))
    assert decision.lvoi <= 0 and decision.reasons == ["LVoI is not positive"]


def test_no_authority_above_the_pending_limit():
    card = quote_tool()
    assert pending_authority_gate(card, 1.0) == "pass"  # on to the shield, not an execution
    assert pending_authority_gate(card, 3.0) == "reject"


def test_deterministic():
    assert decide(quote_tool()) == decide(quote_tool())
    assert informed_value(2.0, n_draws=1_000, seed=4) == informed_value(2.0, n_draws=1_000, seed=4)
