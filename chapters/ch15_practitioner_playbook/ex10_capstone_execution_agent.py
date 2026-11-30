"""Chapter 15, Capstone: Execution Agent: the execution-flow listing, its reordering and the readings it needs.

`execution_agent_step` is the printed listing. `execution_agent_step_reject_first` makes the same calls and
changes only their order: the execution shield's reject is acted on before the gate's escalation. The hardened
flow (an extension, `capstone_hardened.py`) adds what neither has. The printed `execution_agent_step` and
`autonomy_gate` do not compose as printed, so three readings below are this example's, not the text's:
(1) the gate's capital limit is the 15-minute aggregate cap and the 15,000-share staging threshold applies
where an order is submitted (the other reading, staging as the capital limit, is `PROFILE_STAGING_IN_GATE`);
(2) `requires_escalation` means the gate escalated; (3) `make_gate` turns the printed call, an agent id and a
child-order proposal, into the ex03 gate. Notice that the printed and reordered flows both submit an order the
permission engine refused and a recommendation; only the hardened flow stops them.
Run: python -m chapters.ch15_practitioner_playbook.ex10_capstone_execution_agent
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

from agentic_spine import ProposedAction
from chapters.ch15_practitioner_playbook.capstone_hardened import execution_agent_step_hardened
from chapters.ch15_practitioner_playbook.capstone_core import (DeterministicCore, NoAction, SendToTrader, StepResult,
                                                               wire)
from chapters.ch15_practitioner_playbook.capstone_rules import (
    ACCOUNT, AGENT_ID, ARRIVAL_PRICE, HORIZON_MINUTES, PARENT, SPREAD, STAGING_QTY, STEP_VOLUME, WINDOW_CAP,
    BudgetEngine, ChildGateAction, ChildOrderProposal, ExecutionState)
from chapters.ch15_practitioner_playbook.ex03_autonomy_gate import (
    AgentProfile, Escalate, PermissionTable, RecordsService, Reject, autonomy_gate, autonomy_gate_hardened,
    autonomy_gate_reject_first)
from chapters.ch15_practitioner_playbook.ex05_tool_registry import ENTRY

# Reading 1. The forbidden types are the decision rights' prohibited actions.
PROFILE = AgentProfile(id=AGENT_ID, forbidden_actions=["CHANGE_PARENT_ORDER", "TRADE_RESTRICTED", "CONTACT_CLIENT",
                                                       "OVERRIDE_RISK_LIMIT"],
                       max_capital_at_risk=WINDOW_CAP * ARRIVAL_PRICE, max_time_horizon=HORIZON_MINUTES)
PROFILE_STAGING_IN_GATE = PROFILE.model_copy(update={"max_capital_at_risk": STAGING_QTY * ARRIVAL_PRICE})
PERMISSIONS = PermissionTable({(AGENT_ID, ENTRY.tool_name, ACCOUNT)})


def to_gate_action(proposal: ChildOrderProposal, state: ExecutionState) -> ChildGateAction:
    """Reading 3: capital at risk is quantity times the arrival price; the horizon is the elapsed minute."""
    spine = ProposedAction(symbol=proposal.symbol, side=proposal.side, rationale=proposal.rationale,
                           notional_value=proposal.quantity * ARRIVAL_PRICE)
    return ChildGateAction(type=proposal.action_type, capital_at_risk=proposal.quantity * ARRIVAL_PRICE,
                           time_horizon=math.ceil(state.minute), tool=ENTRY.tool_name, account=state.account,
                           proposal=spine, quantity=proposal.quantity, window_submitted=state.window_submitted,
                           children_submitted=len(state.order_history), remaining_quantity=state.remaining_quantity)


@dataclass(frozen=True)
class BudgetResult:
    """Reading 2: the gate outcome, with the one attribute the printed flow reads."""

    outcome: Any

    @property
    def requires_escalation(self) -> bool:
        return self.outcome.status == "escalate"


def make_gate(gate: Callable[..., Any], permissions: PermissionTable = PERMISSIONS,
              profile: AgentProfile = PROFILE) -> Callable[..., BudgetResult]:
    """Reading 3: adapt an ex03 gate to ``autonomy_gate(agent=..., action=..., current_state=...)``."""
    def call(agent: str, action: ChildOrderProposal, current_state: ExecutionState) -> BudgetResult:
        if agent != profile.id:
            return BudgetResult(Reject(f"unknown agent {agent!r}"))
        engines = {"permission_engine": permissions, "risk_engine": BudgetEngine(),
                   "records_policy": RecordsService(current_state.audit_available)}
        return BudgetResult(gate(profile, to_gate_action(action, current_state), current_state, **engines))
    return call


def execution_agent_step(parent_order_id, *, deterministic_core, retrieval_layer, llm, schema_validator,
                         autonomy_gate, handoff, audit, execution_shield, order_adapter, reconcile) -> StepResult:
    """The printed listing; the services are passed in under the names it uses."""
    state = deterministic_core.load_execution_state(parent_order_id)

    if not state.parent_order_active:
        return NoAction("parent order not active")

    context = retrieval_layer.get_approved_context(state.symbol)
    proposal = llm.propose_action(state=state, context=context)

    schema_result = schema_validator.validate(proposal)
    if not schema_result.ok:
        audit.log_schema_failure(proposal, schema_result)
        return Escalate("invalid proposal schema")

    budget_result = autonomy_gate(agent="execution_agent_v2",
                                  action=proposal,
                                  current_state=state)
    if budget_result.requires_escalation:
        packet = handoff.build_packet(state, context, proposal, budget_result)
        audit.log_escalation(packet)
        return SendToTrader(packet)

    shield_result = execution_shield.validate(proposal, state)
    if not shield_result.allowed:
        audit.log_rejection(proposal, shield_result)
        return NoAction(shield_result.reason)

    result = order_adapter.submit(
        proposal,
        idempotency_key=proposal.idempotency_key
    )
    reconciliation = reconcile(result)
    audit.log_execution(
        state, context, proposal, shield_result, result, reconciliation
    )
    return result


def execution_agent_step_reject_first(parent_order_id, *, deterministic_core, retrieval_layer, llm,
                                      schema_validator, autonomy_gate, handoff, audit, execution_shield,
                                      order_adapter, reconcile) -> StepResult:
    """The printed calls in another order: the shield's reject is acted on before the gate's escalation."""
    state = deterministic_core.load_execution_state(parent_order_id)
    if not state.parent_order_active:
        return NoAction("parent order not active")
    context = retrieval_layer.get_approved_context(state.symbol)
    proposal = llm.propose_action(state=state, context=context)
    schema_result = schema_validator.validate(proposal)
    if not schema_result.ok:
        audit.log_schema_failure(proposal, schema_result)
        return Escalate("invalid proposal schema")
    budget_result = autonomy_gate(agent="execution_agent_v2", action=proposal, current_state=state)
    shield_result = execution_shield.validate(proposal, state)
    if not shield_result.allowed:
        audit.log_rejection(proposal, shield_result)
        return NoAction(shield_result.reason)
    if budget_result.requires_escalation:
        packet = handoff.build_packet(state, context, proposal, budget_result)
        audit.log_escalation(packet)
        return SendToTrader(packet)
    result = order_adapter.submit(proposal, idempotency_key=proposal.idempotency_key)
    reconciliation = reconcile(result)
    audit.log_execution(state, context, proposal, shield_result, result, reconciliation)
    return result


FLOWS = {"printed": (execution_agent_step, autonomy_gate),
         "reject-first": (execution_agent_step_reject_first, autonomy_gate_reject_first),
         "hardened": (execution_agent_step_hardened, autonomy_gate_hardened)}


def quiet_market(minute: float) -> dict[str, float]:
    """Illustrative, not from the text: a quiet book at the start of the order, for comparing the flows."""
    return {"spread": SPREAD, "displayed": 60_000, "volatility": 0.0022, "volume": STEP_VOLUME, "baseline": 5_000}


class MockScriptedLLM:
    """Mock LLM: returns the next scripted proposal as raw, unvalidated model output."""

    def __init__(self, script: list[dict[str, Any]]):
        self.script = list(script)

    def propose_action(self, state: ExecutionState, context: list[str]) -> ChildOrderProposal:
        return ChildOrderProposal.model_construct(**self.script.pop(0))


class MockRetrieval:
    """Approved-context retrieval with one fixed summary."""

    def get_approved_context(self, symbol: str) -> list[str]:
        return [f"Approved summary: no news for {symbol} in the last hour."]


def child(quantity: int, action: str = "SUBMIT_CHILD_ORDER", key: str = "c-1", parent: dict = PARENT) -> dict:
    """A scripted model output for one child order of ``parent``."""
    return {"action_type": action, "parent_order_id": parent["parent_order_id"], "symbol": parent["symbol"],
            "side": parent["side"], "quantity": quantity, "limit_price": parent["limit_price"], "venue": "VEN-01",
            "reason_code": "SCHEDULE", "idempotency_key": key, "rationale": "Follow the scheduler baseline."}


def services(script: list[dict], parent: dict = PARENT, gate: Any = autonomy_gate,
             profile: AgentProfile = PROFILE) -> dict[str, Any]:
    """Fresh components for one parent order on the quiet market."""
    core = DeterministicCore(quiet_market, parent, 250_000)
    return wire(core, MockScriptedLLM(script), MockRetrieval(), make_gate(gate, profile=profile))


def describe(result: StepResult) -> str:
    """One line per step result."""
    if isinstance(result, SendToTrader):
        return f"send to trader ({result.packet.constraint_status['autonomy_gate']})"
    if isinstance(result, dict):
        return f"{result['status']}: {result['reason']} ({result['request_payload']['quantity']:,} shares)"
    return f"{'no action' if isinstance(result, NoAction) else 'escalate'}: {result.reason}"


def compare_flows() -> list[tuple[str, dict[str, str]]]:
    """The three flows on the proposals where order or hardening changes the outcome."""
    other = PARENT | {"parent_order_id": "po-0002", "account": "acct-agency-02"}
    cases = [("child above the capital budget", [child(210_000)], PARENT),
             ("account without permission", [child(2_000, parent=other)], other),
             ("recommendation", [child(2_000, action="RECOMMEND_CHILD_ORDER")], PARENT)]
    return [(name, {flow: describe(step(p["parent_order_id"], **services(script, p, gate)))
                    for flow, (step, gate) in FLOWS.items()}) for name, script, p in cases]


def main() -> None:
    """Print each case under the printed, reordered and hardened flows."""
    print("Proposals come from MockScriptedLLM (mock LLM). Readings: capital limit = 15-minute cap; "
          "staging at submission.")
    for name, outcomes in compare_flows():
        print(name)
        for flow, outcome in outcomes.items():
            print(f"  {flow:<13} {outcome}")


if __name__ == "__main__":
    main()
