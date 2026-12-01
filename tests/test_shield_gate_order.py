"""The shield returns a hard reject before any soft escalation.

A liquidity breach that only escalates used to return at the liquidity check,
before the distributional checks ran, so a proposal could reach a human as an
escalation although its tail-loss probability breached the hard limit. These
tests pin the corrected order.
"""
from __future__ import annotations

import pytest

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio

SEED, N_SIMS = 20260131, 20_000


def _shield(**policy_changes: object) -> DistributionalRiskShield:
    return DistributionalRiskShield(policy=core_policy().model_copy(update=policy_changes),
                                    n_simulations=N_SIMS, random_seed=SEED)


def _book_without_adv(symbol: str):
    book = make_base_portfolio()
    return book.model_copy(update={"adv_notional": {k: v for k, v in book.adv_notional.items() if k != symbol}})


def _book_with_adv(symbol: str, adv: float):
    book = make_base_portfolio()
    return book.model_copy(update={"adv_notional": {**book.adv_notional, symbol: adv}})


def test_a_missing_adv_estimate_no_longer_hides_a_tail_probability_reject():
    proposal = ProposedAction(symbol="TSLA", side="BUY", notional_value=800_000.0, rationale="r")
    with_adv = _shield().evaluate(proposal, make_base_portfolio())
    assert with_adv.status == "reject" and with_adv.reason.startswith("Tail-loss probability")
    without_adv = _shield().evaluate(proposal, _book_without_adv("TSLA"))
    assert without_adv.status == "reject" and without_adv.reason.startswith("Tail-loss probability")
    assert without_adv.distributional_report is not None
    assert "LIQUIDITY_ADV_CHECK" in without_adv.deterministic_rules


@pytest.mark.parametrize("book", [_book_without_adv("NVDA"), _book_with_adv("NVDA", 500_000.0)])
def test_a_liquidity_breach_without_a_hard_breach_still_escalates_and_now_carries_the_risk_report(book):
    proposal = ProposedAction(symbol="NVDA", side="BUY", notional_value=100_000.0, rationale="r")
    decision = _shield().evaluate(proposal, book)
    assert decision.status == "escalate"
    assert decision.reason.startswith(("No usable ADV estimate", "Trade consumes"))
    report = decision.distributional_report
    assert report is not None and report.probability_loss_exceeds_limit <= core_policy().max_probability_loss_exceeds_limit
    assert decision.deterministic_rules[-1] == "METRIC_SANITY_CHECK"


def test_an_exceeded_adv_with_a_tail_breach_rejects():
    proposal = ProposedAction(symbol="TSLA", side="BUY", notional_value=800_000.0, rationale="r")
    decision = _shield().evaluate(proposal, _book_with_adv("TSLA", 1_000_000.0))
    assert decision.status == "reject" and decision.reason.startswith("Tail-loss probability")


def test_a_simulation_error_after_a_liquidity_breach_fails_closed(monkeypatch):
    shield = _shield()

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("simulation unavailable")

    monkeypatch.setattr(shield, "_simulate_loss_distribution", broken)
    proposal = ProposedAction(symbol="NVDA", side="BUY", notional_value=100_000.0, rationale="r")
    decision = shield.evaluate(proposal, _book_with_adv("NVDA", 500_000.0))
    assert decision.status == "reject" and decision.reason.startswith("Shield failed closed on RuntimeError")


def test_a_liquidity_breach_still_rejects_at_once_when_the_policy_does_not_escalate_it():
    proposal = ProposedAction(symbol="NVDA", side="BUY", notional_value=100_000.0, rationale="r")
    decision = _shield(escalate_on_liquidity=False).evaluate(proposal, _book_with_adv("NVDA", 500_000.0))
    assert decision.status == "reject" and decision.reason.startswith("Trade consumes")
    assert decision.distributional_report is None
    assert decision.deterministic_rules[-1] == "LIQUIDITY_ADV_CHECK"
