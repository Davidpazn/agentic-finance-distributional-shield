"""Chapter 15, Capstone: Execution Agent: the hardened execution flow, an extension beyond the printed listing.

Rejects before escalations, as in `execution_agent_step_reject_first`, plus: the validated proposal is used;
NO_ACTION ends the step; recommendations, cancels and escalations go to the trader; a gate reject ends the
step; a size-only shield reject yields a safe fallback that is checked again; a shield escalation (rule 8) or
a staged order goes to the trader; an intent row precedes submission; and an error fails closed, flagged
for reconciliation when it came after the order was submitted. Used by ex10 and ex11.
"""
from __future__ import annotations

from typing import Any

from chapters.ch15_practitioner_playbook.capstone_core import NoAction, SendToTrader, StepResult
from chapters.ch15_practitioner_playbook.capstone_rules import AGENT_ID, ChildOrderProposal, ExecutionState
from chapters.ch15_practitioner_playbook.ex03_autonomy_gate import Escalate

POLICY_APPROVAL = "policy:autonomy-budget"


def execute_checked(proposal: ChildOrderProposal, state: ExecutionState, context: list[str], approval: str, *,
                    handoff: Any, audit: Any, execution_shield: Any, order_adapter: Any, reconcile: Any) -> StepResult:
    """Execution shield on current state, a re-checked fallback, an intent row, then submission."""
    shield_result = execution_shield.validate(proposal, state)
    if shield_result.status == "reject" and shield_result.fallback_quantity > 0:
        audit.log_rejection(proposal, shield_result)
        proposal = proposal.model_copy(update={"quantity": shield_result.fallback_quantity,
                                               "reason_code": "SAFE_FALLBACK",
                                               "idempotency_key": proposal.idempotency_key + "-fallback"})
        shield_result = execution_shield.validate(proposal, state)  # the fallback is a new proposal
    if shield_result.status == "escalate":
        packet = handoff.build_packet(state, context, proposal, shield_result)
        audit.log_escalation(packet)
        return SendToTrader(packet, proposal)
    if not shield_result.allowed:
        audit.log_rejection(proposal, shield_result)
        return NoAction(shield_result.reason)
    audit.log_intent(proposal)
    result = order_adapter.submit(proposal, idempotency_key=proposal.idempotency_key, approval=approval)
    try:
        audit.log_execution(state, context, proposal, shield_result, result, reconcile(result))
    except Exception as error:
        return Escalate(f"{proposal.idempotency_key} submitted but not recorded ({type(error).__name__}); reconcile")
    if result["status"] == "escalate":  # staged above the threshold: the trader decides
        packet = handoff.build_packet(state, context, proposal, Escalate(result["reason"]))
        audit.log_escalation(packet)
        return SendToTrader(packet, proposal)
    return result


def execution_agent_step_hardened(parent_order_id: str, *, deterministic_core: Any, retrieval_layer: Any, llm: Any,
                                  schema_validator: Any, autonomy_gate: Any, handoff: Any, audit: Any,
                                  execution_shield: Any, order_adapter: Any, reconcile: Any) -> StepResult:
    """Extension: the reject-first flow with dispatch on action type and fail-closed handling."""
    services = {"handoff": handoff, "audit": audit, "execution_shield": execution_shield,
                "order_adapter": order_adapter, "reconcile": reconcile}
    try:
        state = deterministic_core.load_execution_state(parent_order_id)
        if not state.parent_order_active:
            return NoAction("parent order not active")
        context = retrieval_layer.get_approved_context(state.symbol)
        raw = llm.propose_action(state=state, context=context)
        schema_result = schema_validator.validate(raw)
        if not schema_result.ok:
            audit.log_schema_failure(raw, schema_result)
            return Escalate("invalid proposal schema")
        proposal = schema_result.proposal
        if proposal.action_type == "NO_ACTION":
            return NoAction(proposal.reason_code)
        if proposal.action_type != "SUBMIT_CHILD_ORDER":  # recommend, cancel, escalate: the trader decides
            packet = handoff.build_packet(state, context, proposal, Escalate(f"{proposal.action_type} for the trader"))
            audit.log_escalation(packet)
            return SendToTrader(packet, proposal)
        budget_result = autonomy_gate(agent=AGENT_ID, action=proposal, current_state=state)
        if budget_result.outcome.status == "reject":
            audit.log_rejection(proposal, budget_result.outcome)
            return NoAction(budget_result.outcome.reason)
        if budget_result.requires_escalation:
            shield_result = execution_shield.validate(proposal, state)
            if shield_result.status == "reject":  # a reject is acted on before an escalation
                audit.log_rejection(proposal, shield_result)
                return NoAction(shield_result.reason)
            packet = handoff.build_packet(state, context, proposal, budget_result)
            audit.log_escalation(packet)
            return SendToTrader(packet, proposal)
        return execute_checked(proposal, state, context, POLICY_APPROVAL, **services)
    except Exception as error:
        return NoAction(f"step failed closed on {type(error).__name__}")


def resume_after_approval(proposal: ChildOrderProposal, approval: str, *, deterministic_core: Any,
                          autonomy_gate: Any, **services: Any) -> StepResult:
    """After the trader approves: reload current state, re-run the gate's rejects, then the execution shield."""
    try:
        state = deterministic_core.load_execution_state(proposal.parent_order_id)
        if not state.parent_order_active:
            return NoAction("parent order not active")
        budget_result = autonomy_gate(agent=AGENT_ID, action=proposal, current_state=state)
        if budget_result.outcome.status == "reject":  # the approval covers escalations, never hard rejects
            return NoAction(budget_result.outcome.reason)
        return execute_checked(proposal, state, [], approval, **services)
    except Exception as error:
        return NoAction(f"resume failed closed on {type(error).__name__}")
