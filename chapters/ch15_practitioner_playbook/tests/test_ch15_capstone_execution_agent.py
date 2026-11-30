"""Tests for ex10 and the capstone modules: rules, budget, the three flows, staging and the hardened paths."""
from __future__ import annotations

from typing import Any

import pytest

from chapters.ch15_practitioner_playbook.capstone_hardened import (execution_agent_step_hardened,
                                                                    resume_after_approval)
from chapters.ch15_practitioner_playbook.capstone_core import (AuditTrail, DeterministicCore, NoAction, OrderAdapter,
                                                               SchemaValidator, SendToTrader, wire)
from chapters.ch15_practitioner_playbook.capstone_rules import (DECISION_RIGHTS, PARENT, BudgetEngine,
                                                                ChildOrderProposal, ExecutionShield)
from chapters.ch15_practitioner_playbook.ex03_autonomy_gate import (Escalate, autonomy_gate, autonomy_gate_hardened,
                                                                    autonomy_gate_reject_first)
from chapters.ch15_practitioner_playbook.ex10_capstone_execution_agent import (
    PROFILE, PROFILE_STAGING_IN_GATE, MockRetrieval, MockScriptedLLM, child, compare_flows, execution_agent_step,
    execution_agent_step_reject_first, make_gate, quiet_market, services, to_gate_action)


def state_and_proposal(quantity: int = 2_000) -> tuple[Any, ChildOrderProposal]:
    core = DeterministicCore(quiet_market, PARENT, 250_000)
    return core.load_execution_state("po-0001"), ChildOrderProposal(**child(quantity))


def hardened(script: list[dict], market: Any = quiet_market, audit: Any = None, venue: Any = None,
             profile: Any = PROFILE) -> dict[str, Any]:
    core = DeterministicCore(market, PARENT, 250_000)
    gate = make_gate(autonomy_gate_hardened, profile=profile)
    return wire(core, MockScriptedLLM(script), MockRetrieval(), gate, audit, venue)


def deep_market(minute: float) -> dict[str, float]:
    return quiet_market(minute) | {"displayed": 400_000, "volume": 200_000.0}


def test_decision_rights_and_ontology_as_printed() -> None:
    assert len(DECISION_RIGHTS) == 8
    assert [a for a, p, _ in DECISION_RIGHTS if p == "Prohibited"] == [
        "Change parent order", "Trade restricted name", "Contact client", "Override risk limit"]
    assert set(ChildOrderProposal.model_fields["action_type"].annotation.__args__) == {
        "NO_ACTION", "RECOMMEND_CHILD_ORDER", "SUBMIT_CHILD_ORDER", "CANCEL_CHILD_ORDER", "ESCALATE"}
    assert not SchemaValidator().validate(child(1_000, action="SELL_EVERYTHING")).ok


@pytest.mark.parametrize("update, proposal_update, code", [
    ({"restrictions": ["MIDC"]}, {}, "RULE_RESTRICTED"),
    ({"parent_order_active": False}, {}, "RULE_PARENT_INACTIVE"),
    ({"remaining_quantity": 1_000}, {}, "RULE_REMAINING_QTY"),
    ({}, {"quantity": 21_000}, "RULE_CHILD_QTY"),
    ({"market_volume": 10_000.0}, {}, "RULE_PARTICIPATION"),
    ({}, {"venue": "VEN-03"}, "RULE_VENUE"),
    ({}, {"limit_price": 42.70}, "RULE_PRICE_LIMIT"),
    ({}, {"limit_price": None}, "RULE_PRICE_LIMIT"),
    ({"displayed_liquidity": 30_000}, {}, "RULE_DISPLAYED_SIZE"),
    ({"audit_available": False}, {}, "RULE_AUDIT_UNAVAILABLE"),
    ({}, {"side": "SELL"}, "RULE_PARENT_MISMATCH"),
    ({}, {"symbol": "AAPL"}, "RULE_PARENT_MISMATCH"),
    ({}, {"parent_order_id": "po-0009"}, "RULE_PARENT_MISMATCH"),
])
def test_each_hard_shield_rule_rejects(update: dict, proposal_update: dict, code: str) -> None:
    state, proposal = state_and_proposal()
    result = ExecutionShield().validate(proposal.model_copy(update=proposal_update), state.model_copy(update=update))
    assert result.status == "reject" and code in result.reason.split(", ")


def test_price_limit_is_side_aware() -> None:
    state, proposal = state_and_proposal()
    sell_state = state.model_copy(update={"side": "SELL"})
    sell = proposal.model_copy(update={"side": "SELL"})
    assert ExecutionShield().validate(sell.model_copy(update={"limit_price": 42.70}), sell_state).status == "allow"
    assert "RULE_PRICE_LIMIT" in ExecutionShield().validate(sell.model_copy(update={"limit_price": 42.50}),
                                                            sell_state).reason


def test_both_halves_of_rule_8_require_human_approval() -> None:
    state, proposal = state_and_proposal()
    assert ExecutionShield().validate(proposal, state).status == "allow"
    for update in ({"current_spread": 0.08}, {"recent_volatility": 0.005}):
        assert ExecutionShield().validate(proposal, state.model_copy(update=update)).status == "escalate"


@pytest.mark.parametrize("state_update, quantity, code", [
    ({"order_history": [1] * 25}, 1_000, "RULE_CHILD_COUNT"),
    ({"window_submitted": 190_000}, 15_000, "RULE_WINDOW_CAP"),
    ({"remaining_quantity": 500}, 1_000, "RULE_REMAINING_QTY"),
    ({}, 20_001, "RULE_CHILD_QTY"),
])
def test_each_budget_rule_rejects(state_update: dict, quantity: int, code: str) -> None:
    state, proposal = state_and_proposal(quantity)
    status, reason = BudgetEngine().assess(to_gate_action(proposal, state.model_copy(update=state_update)), state)
    assert status == "reject" and reason == code
    gme = proposal.model_copy(update={"symbol": "GME", "quantity": 1_000})
    assert BudgetEngine().assess(to_gate_action(gme, state), state) == ("reject", "RULE_RESTRICTED")


def test_the_three_flows_separate_order_from_hardening() -> None:
    rows = dict(compare_flows())
    above = rows["child above the capital budget"]
    assert above["printed"] == "send to trader (capital budget exceeded)"
    assert above["reject-first"].startswith("no action: RULE_CHILD_QTY")
    assert above["hardened"] == "no action: risk limit violation: RULE_CHILD_QTY, RULE_WINDOW_CAP"
    permission = rows["account without permission"]
    assert permission["printed"].startswith("allow") and permission["reject-first"].startswith("allow")
    assert permission["hardened"] == "no action: permission denied"
    recommendation = rows["recommendation"]
    assert recommendation["printed"].startswith("allow") and recommendation["hardened"].startswith("send to trader")


def test_the_other_staging_reading_escalates_the_24000_child() -> None:
    staged = execution_agent_step("po-0001", **services([child(24_000)], profile=PROFILE_STAGING_IN_GATE))
    assert isinstance(staged, SendToTrader)
    assert staged.packet.constraint_status == {"autonomy_gate": "capital budget exceeded"}
    assert isinstance(execution_agent_step("po-0001", **services([child(24_000)])), NoAction)


def test_staging_applies_where_an_order_is_submitted() -> None:
    core = DeterministicCore(quiet_market, PARENT, 250_000)
    adapter = OrderAdapter(core.orders)
    big = ChildOrderProposal(**child(16_000, key="s-1"))
    staged = adapter.submit(big, "s-1")
    assert staged["status"] == "escalate" and staged["reason"].startswith("staged for trader approval")
    assert adapter.submit(big, "s-2", approval="human:trader-01")["status"] == "allow"


def test_hardened_dispatch_on_action_type() -> None:
    assert isinstance(execution_agent_step_hardened("po-0001", **hardened([child(0, action="NO_ACTION")])), NoAction)
    for action in ("CANCEL_CHILD_ORDER", "ESCALATE"):
        assert isinstance(execution_agent_step_hardened("po-0001", **hardened([child(1_000, action=action)])),
                          SendToTrader)


def test_the_safe_fallback_is_checked_again() -> None:
    wide = lambda minute: quiet_market(minute) | {"spread": 0.08}  # noqa: E731
    result = execution_agent_step_hardened("po-0001", **hardened([child(5_000)], wide))
    assert isinstance(result, SendToTrader) and result.proposal.quantity == 2_596


def test_an_approval_never_covers_a_hard_reject() -> None:
    svc = hardened([])
    svc["deterministic_core"].orders.parents["po-0001"]["remaining"] = 100
    resume = {k: svc[k] for k in ("deterministic_core", "autonomy_gate", "handoff", "audit", "execution_shield",
                                  "order_adapter", "reconcile")}
    result = resume_after_approval(ChildOrderProposal(**child(2_000)), "human:trader-01", **resume)
    assert isinstance(result, NoAction) and result.reason.endswith("RULE_REMAINING_QTY")


def test_an_error_after_submission_is_flagged_for_reconciliation() -> None:
    class LosesExecutions(AuditTrail):
        def log_execution(self, *args: Any) -> None:
            raise ConnectionError("audit write lost")

    svc = hardened([child(2_000, key="k-err")], audit=LosesExecutions())
    result = execution_agent_step_hardened("po-0001", **svc)
    assert isinstance(result, Escalate) and "submitted but not recorded" in result.reason
    assert svc["deterministic_core"].orders.parents["po-0001"]["remaining"] == 248_000
    assert [r["kind"] for r in svc["audit"].rows] == ["intent"]


def test_fail_closed() -> None:
    bad = services([child(1_000, action="SELL_EVERYTHING")], gate=autonomy_gate)
    assert execution_agent_step("po-0001", **bad) == Escalate("invalid proposal schema")
    gate = make_gate(autonomy_gate_hardened)
    state, proposal = state_and_proposal()
    assert gate("other_agent_v1", proposal, state).outcome.reason == "unknown agent 'other_agent_v1'"
    svc = hardened([child(1_000)])
    svc["audit"].available = False
    result = execution_agent_step_hardened("po-0001", **svc)
    assert isinstance(result, NoAction) and "ConnectionError" in result.reason
    broken = ExecutionShield().validate(proposal.model_copy(update={"quantity": None}), state)
    assert broken.status == "reject" and broken.reason.startswith("shield failed closed")


def test_deterministic() -> None:
    assert compare_flows() == compare_flows()


def test_each_reorder_on_its_own_with_the_printed_gate() -> None:
    script = [child(210_000)]
    outcomes = {(flow.__name__, gate.__name__): flow("po-0001", **services(script, gate=gate))
                for flow in (execution_agent_step, execution_agent_step_reject_first)
                for gate in (autonomy_gate, autonomy_gate_reject_first)}
    assert isinstance(outcomes[("execution_agent_step", "autonomy_gate")], SendToTrader)
    assert isinstance(outcomes[("execution_agent_step_reject_first", "autonomy_gate")], NoAction)
    assert isinstance(outcomes[("execution_agent_step", "autonomy_gate_reject_first")], NoAction)
    assert isinstance(outcomes[("execution_agent_step_reject_first", "autonomy_gate_reject_first")], NoAction)


def test_hardened_hands_a_staged_order_to_the_trader() -> None:
    svc = hardened([child(16_000)], deep_market)
    result = execution_agent_step_hardened("po-0001", **svc)
    assert isinstance(result, SendToTrader)
    assert result.packet.constraint_status["autonomy_gate"].startswith("staged for trader approval")
    assert svc["deterministic_core"].orders.parents["po-0001"]["remaining"] == 250_000


def test_hardened_escalation_branch_checks_the_shield_first() -> None:
    result = execution_agent_step_hardened("po-0001", **hardened([child(16_000)], profile=PROFILE_STAGING_IN_GATE))
    assert isinstance(result, NoAction) and "RULE_PARTICIPATION" in result.reason


def test_the_child_budget_counts_submissions_not_fills() -> None:
    svc = hardened([child(1_000, key=f"n-{i}") for i in range(26)], venue=lambda proposal: None)
    results = []
    for minute in range(26):
        svc["deterministic_core"].minute = float(minute)
        results.append(execution_agent_step_hardened("po-0001", **svc))
    assert all(r["execution_response"] == "ioc_unfilled" for r in results[:25])
    assert isinstance(results[25], NoAction) and results[25].reason.endswith("RULE_CHILD_COUNT")


def test_staging_boundary_is_15000_shares() -> None:
    adapter = OrderAdapter(DeterministicCore(quiet_market, PARENT, 250_000).orders)
    assert adapter.submit(ChildOrderProposal(**child(15_000, key="b-1")), "b-1")["status"] == "allow"
    assert adapter.submit(ChildOrderProposal(**child(15_001, key="b-2")), "b-2")["status"] == "escalate"


def test_a_gateway_reject_keeps_its_own_reason() -> None:
    core = DeterministicCore(quiet_market, PARENT, 1_000)
    result = OrderAdapter(core.orders).submit(ChildOrderProposal(**child(16_000, key="g-1")), "g-1")
    assert result["status"] == "reject" and result["reason"].startswith("precondition failed")


def test_sell_side_fill_rule() -> None:
    sell_parent = PARENT | {"side": "SELL"}
    proposal = ChildOrderProposal(**child(1_000, key="s-1", parent=sell_parent))
    for price, response in ((42.50, "ioc_unfilled"), (42.70, "filled")):
        core = DeterministicCore(quiet_market, sell_parent, 250_000)
        result = OrderAdapter(core.orders, venue=lambda p, price=price: price).submit(proposal, "s-1")
        assert result["execution_response"] == response


def test_a_replay_of_an_unfilled_order_returns_its_outcome_and_adds_nothing() -> None:
    core = DeterministicCore(quiet_market, PARENT, 250_000)
    adapter = OrderAdapter(core.orders, venue=lambda proposal: None)
    proposal = ChildOrderProposal(**child(2_000, key="r-1"))
    first = adapter.submit(proposal, "r-1")
    assert (first["execution_response"], core.reconcile(first)) == ("ioc_unfilled", "unfilled")
    replay = adapter.submit(proposal, "r-1")
    assert replay["execution_response"] == "ioc_unfilled" and replay["replay"] is True
    assert core.reconcile(replay) == "not executed" and len(core.history) == 1
    assert core.orders.parents["po-0001"]["remaining"] == 250_000
