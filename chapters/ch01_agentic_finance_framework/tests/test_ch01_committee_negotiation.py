"""Pins the committee rule (no vote bypasses Pi_t) and the monotone negotiation rule."""
from __future__ import annotations

import pytest

from agentic_spine import DistributionalRiskShield
from chapters.ch01_agentic_finance_framework import ex08_committee_negotiation as ex08
from chapters.ch01_agentic_finance_framework.scenario import (
    COUNTEROFFER_NOTIONAL,
    ORDER_NOTIONAL,
    nvda_buy,
    nvda_scenario,
)
from experiments.execution_spine import DEFAULT_SEED

N_SIMS = 20_000


@pytest.fixture(scope="module")
def session():
    return ex08.run_session()


def test_unanimous_committee_does_not_bypass_the_shield(session):
    assert all(o.vote == ex08.AgentVote.SUPPORT for o in session["opinions"]) and len(session["opinions"]) == 4
    assert session["proposal"].notional_value == ORDER_NOTIONAL
    assert session["verdict"].status == "reject"
    assert session["verdict"].deterministic_rules[-1] == "CONCENTRATION_CHECK"


def test_confidence_does_not_change_the_verdict(session):
    book, policy = nvda_scenario()
    shield = DistributionalRiskShield(policy, n_simulations=N_SIMS, random_seed=DEFAULT_SEED)
    certain = [o.model_copy(update={"confidence": 1.0}) for o in session["opinions"]]
    assert shield.evaluate(ex08.aggregate(certain, nvda_buy(ORDER_NOTIONAL)), book).status == "reject"


def test_committee_without_majority_forwards_nothing_and_negotiates_nothing():
    dissent = [ex08.MockSpecialist(ex08.AgentRole.RISK, "RiskAgent", ex08.AgentVote.REJECT, 0.9, "Breaches the cap.")] * 2
    session = ex08.run_session(committee=dissent + ex08.MOCK_COMMITTEE[2:])
    assert session["proposal"] is None and session["rounds"] == [] and session["final"] is None


def test_accepted_steps_are_monotone_in_every_hard_risk(session):
    accepted = [r for r in session["rounds"] if r.step in ("original", "monotone")]
    for before, after in zip(accepted, accepted[1:]):
        assert all(after.risks[k] <= before.risks[k] for k in before.risks)


def test_refusals(session):
    steps = {r.round_index: r.step for r in session["rounds"]}
    assert steps[2].startswith("refused: raises") and "weight" in steps[2]
    assert steps[3] == "refused: not a negotiable field (max_symbol_weight)"


def test_final_counteroffer_is_the_texts_and_passes_the_same_shield(session):
    assert session["accepted"].proposed_notional_value == COUNTEROFFER_NOTIONAL
    assert session["accepted"].binding_terms["execution"] == "staged VWAP"
    assert session["final"].status == "allow"
    assert [r.shield_status for r in session["rounds"]] == ["reject", "reject", "-", "-", "allow"]


def test_risk_computation_failure_fails_closed(monkeypatch):
    real = ex08.hard_risks

    def flaky(notional, book, shield):
        if notional != ORDER_NOTIONAL:
            raise TimeoutError("risk engine did not answer")
        return real(notional, book, shield)

    monkeypatch.setattr(ex08, "hard_risks", flaky)
    session = ex08.run_session()
    assert all(r.step == "refused: failed closed on TimeoutError" for r in session["rounds"][1:] if r.round_index != 3)
    assert session["accepted"] is None and session["final"].status == "reject"


def test_deterministic(session):
    again = ex08.run_session()
    assert again["rounds"] == session["rounds"] and again["final"].status == session["final"].status



class _Scripted:
    def __init__(self, raw_offers):
        self.raw_offers = raw_offers

    def offers(self, order, verdict):
        return self.raw_offers


def test_malformed_offers_are_refused_not_raised():
    good = dict(ex08.MOCK_OFFERS[-1])
    session = ex08.run_session(negotiator=_Scripted([{**good, "round_index": "x"}, "not an offer", good]))
    steps = [r.step for r in session["rounds"][1:]]
    assert steps == ["refused: failed closed on ValueError", "refused: failed closed on TypeError", "monotone"]
    assert session["final"].status == "allow"


def test_non_finite_risk_fails_the_monotone_rule(monkeypatch):
    real = ex08.hard_risks

    def nan_cvar(notional, book, shield):
        risks = real(notional, book, shield)
        return risks if notional == ORDER_NOTIONAL else {**risks, "CVaR95": float("nan")}

    monkeypatch.setattr(ex08, "hard_risks", nan_cvar)
    session = ex08.run_session()
    assert all(r.step in ("refused: a risk is not finite", "refused: not a negotiable field (max_symbol_weight)")
               for r in session["rounds"][1:])
    assert session["accepted"] is None and session["final"].status == "reject"


def test_mocks_sit_behind_typed_interfaces():
    order = nvda_buy(ORDER_NOTIONAL)
    assert all(isinstance(m.opine(order), ex08.AgentOpinion) for m in ex08.MOCK_COMMITTEE)
    assert ex08.MockNegotiator().offers(order, None) == ex08.MOCK_OFFERS


def test_non_finite_baseline_fails_the_monotone_rule(monkeypatch):
    real = ex08.hard_risks

    def nan_baseline(notional, book, shield):
        risks = real(notional, book, shield)
        return {**risks, "VaR95": float("nan")} if notional == ORDER_NOTIONAL else risks

    monkeypatch.setattr(ex08, "hard_risks", nan_baseline)
    session = ex08.run_session()
    assert "monotone" not in [r.step for r in session["rounds"]]
    assert session["accepted"] is None and session["final"].status == "reject"


class _Raising:
    def offers(self, order, verdict):
        raise TimeoutError("negotiator did not answer")


@pytest.mark.parametrize("negotiator", [_Scripted(None), _Scripted([]), _Raising()])
def test_no_offers_ends_negotiation_without_a_counteroffer(negotiator):
    session = ex08.run_session(negotiator=negotiator)
    assert [r.step for r in session["rounds"]] == ["original"]
    assert session["accepted"] is None and session["final"].status == "reject"


def test_every_hard_risk_counts_not_just_weight(monkeypatch):
    real = ex08.hard_risks
    baseline_var = real(ORDER_NOTIONAL, *_book_and_shield())["VaR95"]

    def var_rises(notional, book, shield):
        risks = real(notional, book, shield)
        return {**risks, "VaR95": baseline_var + 0.001} if notional == 37_500_000.0 else risks

    monkeypatch.setattr(ex08, "hard_risks", var_rises)
    rounds = {r.round_index: r for r in ex08.run_session()["rounds"]}
    assert rounds[1].step == "refused: raises VaR95" and rounds[1].risks["weight"] < rounds[0].risks["weight"]


def _book_and_shield():
    book, policy = nvda_scenario()
    return book, DistributionalRiskShield(policy, n_simulations=ex08.DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
