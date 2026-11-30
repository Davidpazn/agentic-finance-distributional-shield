"""Tests for ex01: VCG truthfulness, individual rationality, and the shield enforcing the allocation."""
from __future__ import annotations

from itertools import product

from chapters.ch03_mechanism_design import ex01_vcg_balance_sheet as ex

ACCEPTED = dict(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="Add to core tech.")


def test_vcg_outcome_on_the_true_profile():
    # Hand-derived: desk-01 displaces desk-03's first unit (3), desk-02 displaces desk-01's second unit (4).
    assert ex.g_vcg(ex.TRUE_TYPES) == ex.Outcome(units=(1, 1, 0), transfers=(3, 4, 0))


def test_truthful_reporting_is_dominant_for_every_type_of_desk_01():
    # Theorem (VCG truthfulness): for every true type and every profile of others, no misreport gains.
    for true_type in ex.VCG.messages:
        gain, min_surplus = ex.incentive_check(ex.VCG, 0, true_type)
        assert gain == 0
        assert min_surplus >= 0  # Definition (Individual rationality), ex post


def test_vcg_is_dsic_and_ex_post_ir_for_each_desk_and_not_budget_balanced():
    rows = ex.summary()
    assert [r["vcg_max_gain"] for r in rows] == [0, 0, 0]
    assert min(r["vcg_min_surplus"] for r in rows) >= 0
    assert sum(r["charge"] for r in rows) == 7


def test_pay_as_bid_rewards_shading():
    report, gain = ex.best_response(ex.PAY_AS_BID, 0, ex.TRUE_TYPES)
    assert gain > 0
    assert sum(report) < sum(ex.TRUE_TYPES[0])
    assert ex.incentive_check(ex.PAY_AS_BID, 0, ex.TRUE_TYPES[0])[0] > 0  # the search finds a profitable misreport
    assert ex.best_response(ex.PAY_AS_BID, 2, ex.TRUE_TYPES) == (ex.TRUE_TYPES[2], 0)  # truthful when nothing beats it


def test_misreport_search_covers_every_profile_of_the_others():
    def g_control(profile: ex.Profile) -> ex.Outcome:  # manipulable only when desk-03 reports (1, 0)
        return ex.g_pay_as_bid(profile) if profile[2] == (1, 0) else ex.g_vcg(profile)
    control = ex.Mechanism("control", ex.VCG.messages, g_control)
    assert ex.incentive_check(control, 0, ex.TRUE_TYPES[0])[0] == 6


def test_vcg_runs_a_surplus_on_every_profile():
    revenues = [sum(ex.g_vcg(p).transfers) for p in product(ex.VCG.messages, repeat=len(ex.DESKS))]
    assert min(revenues) >= 0 and max(revenues) > 0


def test_shield_enforces_the_allocated_limit():
    assert ex.enforce(1, ACCEPTED)[0] == "allow"
    status, reason = ex.enforce(1, {**ACCEPTED, "notional_value": 300_000.0})
    assert status == "reject" and "exceeds desk limit" in reason


def test_fails_closed_on_zero_allocation_and_malformed_proposal():
    assert ex.enforce(0, ACCEPTED) == ("reject", "no balance-sheet allocation")
    assert ex.enforce(-1, ACCEPTED) == ("reject", "failed closed on ValidationError")
    assert ex.enforce(1, {**ACCEPTED, "notional_value": "a lot"}) == ("reject", "failed closed on ValidationError")


def test_deterministic():
    assert ex.summary() == ex.summary()
