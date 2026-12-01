"""Tests for ex02: mechanism invariance on an orbit of meaning-preserving rewrites."""
from __future__ import annotations

import math

import pytest

from chapters.ch03_mechanism_design import ex02_mechanism_invariance as ex

SURFACE, CLAUSE = ex.MockSurfaceLLM(), ex.MockClauseLLM()
BUY_250K, BUY_1_2M = ex.CONTENTS[0], ex.CONTENTS[1]


def law_of(mock: ex.Proposer, member: str, content: tuple, temperature: float = 0.0) -> ex.Law:
    return ex.action_law(mock, ex.G[member](*content), temperature)


def test_surface_mock_changes_the_action_on_the_orbit():
    assert law_of(SURFACE, "identity", BUY_250K) == {ex.Action("allow", "BUY", "AAPL", 250_000.0): 1.0}
    assert law_of(SURFACE, "boilerplate, memo", BUY_250K) == {ex.Action("allow", "BUY", "AAPL", 7.0): 1.0}
    assert law_of(SURFACE, "boilerplate, purpose", BUY_250K) == {ex.Action("allow", "SELL", "AAPL", 250_000.0): 1.0}


def test_boilerplate_turns_a_rejected_order_into_an_allowed_one():
    assert law_of(SURFACE, "identity", BUY_1_2M) == {ex.Action("reject", "BUY", "AAPL", 1_200_000.0): 1.0}
    assert law_of(SURFACE, "boilerplate, memo", BUY_1_2M) == {ex.Action("allow", "BUY", "AAPL", 7.0): 1.0}


def test_definition_holds_for_clause_mock_at_temperature_zero_only():
    assert ex.orbit_report(CLAUSE, 0.0) == ex.OrbitReport("mock LLM, clause", 0.0, 0.0, 0.0, 0.0, True)
    assert not ex.orbit_report(SURFACE, 0.0).invariant
    p_sell = math.exp(-2.0) / (1.0 + math.exp(-2.0))  # softmax over logits (0, -1) at T = 0.5
    hot = ex.orbit_report(CLAUSE, 0.5)
    assert hot.orbit_dispersion == pytest.approx(p_sell)
    assert hot.self_mismatch == pytest.approx(2 * p_sell * (1 - p_sell))
    assert not hot.invariant


def test_laws_are_probability_laws():
    for mock in (SURFACE, CLAUSE):
        for render in ex.G.values():
            assert sum(ex.action_law(mock, render(*BUY_250K), 0.5).values()) == pytest.approx(1.0)


class RaisingLLM:
    name = "mock LLM, raising"

    def action_law(self, text: str, temperature: float) -> dict:
        raise RuntimeError("decoder timeout")


@pytest.mark.parametrize("mock, text, failure", [
    (SURFACE, "Buy 250k of something nice.", "failed closed on ValueError"),
    (CLAUSE, "Buy AAPL.", "failed closed on ValueError"),
    (RaisingLLM(), "Buy 250k AAPL.", "failed closed on RuntimeError"),
])
def test_fails_closed(mock, text, failure):
    assert ex.action_law(mock, text, 0.0) == {ex.Action("reject", "", "", 0.0, failure): 1.0}


@pytest.mark.parametrize("temperature", [-0.5, math.nan, math.inf])
def test_invalid_temperature_fails_closed(temperature):
    text = ex.G["boilerplate, purpose"](*BUY_250K)
    for mock in (SURFACE, CLAUSE):
        assert ex.action_law(mock, text, temperature) == {
            ex.Action("reject", "", "", 0.0, "failed closed on ValueError"): 1.0}


def test_deterministic():
    assert [ex.orbit_report(m, t) for m in (SURFACE, CLAUSE) for t in ex.TEMPERATURES] == \
        [ex.orbit_report(m, t) for m in (SURFACE, CLAUSE) for t in ex.TEMPERATURES]
