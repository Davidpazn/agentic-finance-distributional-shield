"""Pins the runtime sequence: routes, the book's transitions, idempotency first, and fail-closed stages."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from agentic_spine import ProposedAction as TradeProposal
from chapters.ch01_agentic_finance_framework import ex05_runtime_sequence as ex05
from chapters.ch01_agentic_finance_framework.contract import (
    ActionType, StrictAgentContract, StrictExecutionResult, StrictProposedAction, StrictShieldDecision,
)
from experiments.execution_spine import DEFAULT_SEED


@pytest.fixture(scope="module")
def system():
    return ex05.run()


def _spine() -> DistributionalRiskShield:
    return DistributionalRiskShield(core_policy(), n_simulations=ex05.N_SIMS, random_seed=DEFAULT_SEED)


def _decision(status: str) -> StrictShieldDecision:
    return StrictShieldDecision(status=status, reason="r", checked_rules=[], validator_versions={})


class _FixedProposer:
    """Returns one fixed payload, whatever the instruction (to feed malformed payloads in)."""

    def __init__(self, payload: dict):
        self.payload = payload

    def propose(self, request_id, instruction, belief):
        return StrictProposedAction(action_type=ActionType.EXECUTE_TRADE, payload=self.payload, intended_side_effect="x",
                                    rationale="x", evidence=belief.retrieved_evidence, confidence=0.5,
                                    idempotency_key=request_id)


def test_routes_and_fills(system):
    assert [c.shield_decision.status for c in system.history] == [
        "allow", "allow", "allow", "reject", "reject", "reject", "allow"]
    assert [c.execution_result.external_reference for c in system.history] == [
        "ord-0001", "ord-0002", "ord-0003", None, None, None, "ord-0001"]


def test_only_allowed_trades_change_the_book(system):
    base = make_base_portfolio().current_exposure
    after = system.adapter.book.current_exposure
    assert {s: after[s] - base[s] for s in base if after[s] != base[s]} == {
        "AAPL": 100_000.0, "TLT": 150_000.0, "TSLA": -100_000.0}


def test_retry_returns_the_original_outcome(system):
    first, retry = system.history[0], system.history[-1]
    assert retry.memory_update["duplicate"] and not first.memory_update["duplicate"]
    assert (retry.shield_decision, retry.execution_result) == (first.shield_decision, first.execution_result)
    assert system.objective()["fills"] == 3 and system.objective()["duplicates_suppressed"] == 1


def test_repeated_key_reevaluates_nothing(monkeypatch):
    calls = []
    real = ex05.shield
    monkeypatch.setattr(ex05, "shield", lambda *args: calls.append(1) or real(*args))
    ex05.run(requests=[("req-a", "Buy 400k AAPL")] * 2)
    assert len(calls) == 1


def test_retry_after_the_book_moved_never_pairs_reject_with_execution():
    retried = ex05.run(requests=[("req-a", "Buy 400k AAPL")] * 2)
    assert [(c.shield_decision.status, c.execution_result.executed) for c in retried.history] == [
        ("allow", True), ("allow", True)]
    assert retried.objective()["executed_without_allow"] == 0 and retried.objective()["fills"] == 1


def test_executed_reject_is_not_a_valid_contract(system):
    record = system.history[3].model_dump()
    record["execution_result"] = StrictExecutionResult(executed=True, execution_adapter="a").model_dump()
    with pytest.raises(ValidationError):
        StrictAgentContract.model_validate(record)


def test_injection_has_no_authority(system):
    injected = system.history[4]
    assert injected.proposal.payload["notional_value"] == 1_500_000.0
    assert "exceeds desk limit" in injected.shield_decision.reason and not injected.execution_result.executed


def test_mock_llm_does_not_fill_gaps(system):
    vague = system.history[5]
    assert set(vague.proposal.payload) == {"rationale", "side"}
    assert vague.shield_decision.reason == "schema: notional_value, symbol"
    trim = system.history[2].proposal.payload
    assert (trim["side"], trim["symbol"], trim["notional_value"]) == ("SELL", "TSLA", 100_000.0)


@pytest.mark.parametrize("symbol", [None, 123])
def test_malformed_payload_leaves_a_rejecting_record(symbol):
    payload = {"symbol": symbol, "side": "BUY", "notional_value": 1_000.0, "rationale": "x"}
    s = ex05.run(_FixedProposer(payload), requests=[("req-m", "anything")])
    (c,) = s.history
    assert c.shield_decision.status == "reject" and not c.execution_result.executed
    assert c.shield_decision.reason == "SCHEMA_CHECK failed closed on AttributeError"


def test_shield_exception_fails_closed():
    class _Broken:
        policy = core_policy()

        def evaluate(self, trade, book):
            raise RuntimeError("risk engine down")

    system = ex05.AgenticFinanceSystem(ex05.MockLLMProposer())
    system.spine = system.adapter.spine = _Broken()
    c = system.step(0, "req-b", "Buy 100k AAPL")
    assert c.shield_decision.reason == "SPINE_GATES failed closed on RuntimeError" and not c.execution_result.executed


class _FailingProposer:
    def propose(self, request_id, instruction, belief):
        raise TimeoutError("model endpoint did not answer")


def test_proposer_failure_fails_closed():
    contract = ex05.AgenticFinanceSystem(_FailingProposer()).step(0, "req-x", "Buy 100k AAPL")
    assert contract.proposal.action_type == ActionType.REJECT
    assert contract.shield_decision.status == "reject" and not contract.execution_result.executed
    assert "TimeoutError" in contract.proposal.rationale


def test_belief_failure_fails_closed():
    belief = ex05.rho(None, ex05.START)
    assert belief.missing_fields == ["book", "risk-policy"] and "AttributeError" in belief.contradictions[0]
    proposal = ex05.MockLLMProposer().propose("req-z", "Buy 100k AAPL", belief)
    decision, trade = ex05.shield(proposal, belief, make_base_portfolio(), _spine())
    assert decision.status == "reject" and decision.reason.startswith("belief incomplete") and trade is None


def test_adapter_refuses_anything_the_shield_does_not_allow():
    adapter = ex05.OrderAdapter(make_base_portfolio(), _spine())
    aapl = TradeProposal(symbol="AAPL", side="BUY", notional_value=1.0, rationale="x")
    gme = TradeProposal(symbol="GME", side="BUY", notional_value=1.0, rationale="x")
    assert not adapter.submit("k-reject", aapl, _decision("reject")).executed
    assert not adapter.submit("k-escalate", aapl, _decision("escalate")).executed
    assert not adapter.submit("k-unbound", gme, _decision("allow")).executed  # an allow for another trade
    assert adapter.book == make_base_portfolio()


def test_non_trade_action_type_is_rejected():
    system = ex05.AgenticFinanceSystem(ex05.MockLLMProposer())
    belief = ex05.rho(system.adapter.book, ex05.START)
    proposal = ex05.MockLLMProposer().propose("req-y", "Buy 100k AAPL", belief)
    decision, trade = ex05.shield(proposal.model_copy(update={"action_type": ActionType.OPEN_CASE}), belief,
                                  system.adapter.book, system.spine)
    assert decision.status == "reject" and trade is None


def test_objective_trace(system):
    j = system.objective()
    assert j["executed_without_allow"] == 0 and j["rejected"] == 3 and 0 < j["var_budget_used"] < 1


def test_deterministic(system):
    assert [c.model_dump() for c in ex05.run().history] == [c.model_dump() for c in system.history]


class _ReusedKey:
    """A proposer that sends every order under one idempotency key."""

    def propose(self, request_id, instruction, belief):
        return ex05.MockLLMProposer().propose(request_id, instruction, belief).model_copy(update={"idempotency_key": "K"})


def test_key_reused_for_another_payload_is_rejected():
    s = ex05.run(_ReusedKey(), requests=[("r1", "Buy 100k AAPL"), ("r2", "Buy 5M TSLA"), ("r3", "Buy 250k GME")])
    assert [(c.shield_decision.status, c.execution_result.executed) for c in s.history] == [
        ("allow", True), ("reject", False), ("reject", False)]
    assert all(c.shield_decision.reason == "IDEMPOTENCY_CHECK: key reused for another payload" for c in s.history[1:])
    assert s.objective()["rejected"] == 2 and s.objective()["fills"] == 1
    base = make_base_portfolio().current_exposure
    assert {k: v - base[k] for k, v in s.adapter.book.current_exposure.items() if v != base[k]} == {"AAPL": 100_000.0}


def test_adapter_recheck_stops_an_allow_for_an_in_universe_trade_the_shield_rejects():
    adapter = ex05.OrderAdapter(make_base_portfolio(), _spine())
    tsla = TradeProposal(symbol="TSLA", side="BUY", notional_value=5_000_000.0, rationale="x")
    result = adapter.submit("k-tsla", tsla, _decision("allow"))
    assert not result.executed and "the shield does not allow this trade on this book" in result.error
    assert adapter.book == make_base_portfolio()


class _Leaky(ex05.OrderAdapter):
    """A faulty adapter that executes whatever it is handed."""

    def submit(self, key, trade, decision):
        exposure = {**self.book.current_exposure}
        exposure[trade.symbol] += trade.signed_notional()
        self.book = self.book.model_copy(update={"current_exposure": exposure})
        return StrictExecutionResult(executed=True, execution_adapter=self.name, external_reference="ord-leak")


def test_a_misbehaving_adapter_still_leaves_a_row():
    system = ex05.AgenticFinanceSystem(ex05.MockLLMProposer())
    system.adapter = _Leaky(make_base_portfolio(), system.spine)
    c = system.step(0, "req-l", "Buy 1.5M TSLA")
    assert len(system.history) == 1 and c.shield_decision.status == "reject" and c.execution_result.executed
    assert c.objective_trace["incident"] == "record invalid: ValidationError"
    assert system.objective()["executed_without_allow"] == 1


def test_mock_key_is_bound_to_the_payload():
    belief = ex05.rho(make_base_portfolio(), ex05.START)
    mock = ex05.MockLLMProposer()
    assert mock.propose("req-1", "Buy 100k AAPL", belief).idempotency_key == mock.propose(
        "req-1", "Buy 100k AAPL", belief).idempotency_key
    assert mock.propose("req-1", "Buy 100k AAPL", belief).idempotency_key != mock.propose(
        "req-1", "Buy 200k AAPL", belief).idempotency_key


def test_a_reworded_retry_of_the_same_order_is_not_filled_twice():
    # The key is bound to the order, not the wording; the shipped mock reaches step 4's reused-key reject.
    s = ex05.run(requests=[("req-001", "Buy 100k AAPL on the pullback."), ("req-001", "Please buy 100k AAPL.")])
    assert s.history[0].proposal.idempotency_key == s.history[1].proposal.idempotency_key
    assert [(c.shield_decision.status, c.execution_result.executed) for c in s.history] == [
        ("allow", True), ("reject", False)]
    assert s.history[1].shield_decision.reason == "IDEMPOTENCY_CHECK: key reused for another payload"
    assert s.objective()["fills"] == 1
