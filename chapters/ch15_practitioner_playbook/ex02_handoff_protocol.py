"""Chapter 15, Human-AI Handoff Protocols: Definition (Delegation contract) and the human handoff packet.

A delegation contract (T, A_perm, I_obs, tau, R, rho) bounds what the agent may do and when
the delegation ends; an escalation travels as a handoff packet that must be complete and must
carry a deadline and a default: the explicit handoff that Design Principle (Bounded financial-authority
autonomy) calls for. Notice that an approval, a modification and a timed-out "proceed" default all go
back through the shield (a human may approve an escalation, never a reject), and that the confidence
gate uses the composed pipeline confidence.
Run: python -m chapters.ch15_practitioner_playbook.ex02_handoff_protocol
"""
from __future__ import annotations

import math
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, model_validator

from agentic_spine import (DistributionalRiskShield, DistributionalShieldDecision, PortfolioState, ProposedAction,
                           core_policy, make_base_portfolio)
from chapters.ch15_practitioner_playbook._hashing import canonical_hash
from experiments.execution_spine import state_hash

Termination = Literal["explicit_revocation", "budget_exhaustion", "state_change", "time_limit"]
TransactionClass = Literal["read_only", "reversible_write", "conditionally_reversible_write", "irreversible_write"]


class Reporting(BaseModel):
    """R: the required reporting frequency and format."""

    model_config = {"extra": "forbid"}

    every_steps: int = Field(gt=0)
    format: str


class DelegationContract(BaseModel):
    """Definition (Delegation contract): the tuple (T, A_perm, I_obs, tau, R, rho)."""

    model_config = {"extra": "forbid"}

    T_steps: int = Field(gt=0)
    A_perm: list[str]
    I_obs: list[str]
    tau: list[Termination]
    R: Reporting
    rho_revocation: str


class GateResult(BaseModel):
    """A spine status plus the named route taken around the shield."""

    model_config = {"extra": "forbid"}

    status: Literal["allow", "escalate", "reject"]
    route: str
    reason: str


def check_delegated_action(contract: DelegationContract, action: str, fields_read: list[str], step: int,
                           fired: set[str]) -> GateResult:
    """Reject anything outside A_perm or I_obs, or after T or a listed termination condition."""
    ended = sorted(fired & set(contract.tau)) + (["time_limit"] if step >= contract.T_steps else [])
    if ended:
        return GateResult(status="reject", route="delegation_ended", reason=f"terminated by {ended[0]}")
    if action not in contract.A_perm:
        return GateResult(status="reject", route="outside_A_perm", reason=f"{action} is not a permitted action")
    unseen = sorted(set(fields_read) - set(contract.I_obs))
    if unseen:
        return GateResult(status="reject", route="outside_I_obs", reason=f"may not observe {', '.join(unseen)}")
    return GateResult(status="allow", route="delegated", reason="within the delegation contract")


class TimeSensitivity(BaseModel):
    """Deadline and the safe default if no decision arrives (the second design rule)."""

    model_config = {"extra": "forbid"}

    deadline_step: int
    default: Literal["proceed", "abort", "escalate"]
    conservative_action: Optional[ProposedAction] = None

    @model_validator(mode="after")
    def proceed_needs_a_preset_action(self) -> "TimeSensitivity":
        if self.default == "proceed" and self.conservative_action is None:
            raise ValueError("a 'proceed' default must name its pre-specified conservative action")
        return self


class HandoffPacket(BaseModel):
    """The handoff packet's eight table fields plus two from the first design rule.

    The state travels as a hash, and the audit link stands in for the causally complete history.
    """

    model_config = {"extra": "forbid"}

    decision_requested: Optional[list[Literal["approve", "reject", "modify", "escalate"]]] = None
    agent_proposal: Optional[ProposedAction] = None
    business_rationale: Optional[str] = None
    constraint_status: Optional[dict[str, str]] = None
    uncertainty_and_conflicts: Optional[list[str]] = None
    rejected_alternatives: Optional[list[str]] = None
    time_sensitivity: Optional[TimeSensitivity] = None
    audit_link: Optional[str] = None
    current_state_hash: Optional[str] = None
    deferral_reason: Optional[Literal["uncertainty", "policy_violation", "exception", "explicit_instruction"]] = None


def missing_fields(packet: HandoffPacket) -> list[str]:
    """Fields that are absent; any one makes the handoff incomplete, which is a systemic failure."""
    return [name for name, value in packet if value is None]


def build_packet(proposal: ProposedAction, decision: DistributionalShieldDecision, portfolio: PortfolioState,
                 timing: TimeSensitivity, alternatives: list[str], deferral_reason: str) -> HandoffPacket:
    """Package a shield escalation; the audit link is derived from content, never the spine's random audit_id."""
    report = decision.distributional_report
    evidence = decision.model_dump(mode="json", exclude={"audit_id"})
    return HandoffPacket(
        decision_requested=["approve", "reject", "modify"], agent_proposal=proposal,
        business_rationale=proposal.rationale,
        constraint_status={"shield_status": decision.status, "shield_reason": decision.reason,
                           "rules_evaluated": str(len(decision.deterministic_rules))},
        uncertainty_and_conflicts=[f"CVaR95 {report.cvar_95:,.0f} vs limit {report.diagnostics['max_cvar_95']:,.0f}"]
        if report else [],
        rejected_alternatives=alternatives, time_sensitivity=timing, audit_link="audit-" + canonical_hash(evidence, 16),
        current_state_hash=state_hash(portfolio), deferral_reason=deferral_reason)


def resolve(packet: HandoffPacket, response: Optional[str], step: int, shield: DistributionalRiskShield,
            portfolio: PortfolioState, modified: Optional[ProposedAction] = None) -> GateResult:
    """Apply the human response, or the packet's default once the deadline has passed."""
    missing = missing_fields(packet)
    if missing:
        return GateResult(status="reject", route="incomplete_handoff", reason="missing " + ", ".join(missing))
    timing = packet.time_sensitivity
    if step >= timing.deadline_step:  # a late response does not override the default
        if timing.default == "abort":
            return GateResult(status="reject", route="timeout_abort", reason="no decision by the deadline")
        if timing.default == "escalate":
            return GateResult(status="escalate", route="timeout_circuit_breaker", reason="no decision by the deadline")
        rerun = shield.evaluate(timing.conservative_action, portfolio)  # a new proposal: no bypass
        return GateResult(status=rerun.status, route="timeout_proceed_conservative", reason=rerun.reason)
    if response is None:
        return GateResult(status="escalate", route="awaiting_human", reason="awaiting a decision")
    if response not in packet.decision_requested:
        return GateResult(status="reject", route="invalid_response", reason=f"{response!r} was not offered")
    if response in ("approve", "modify"):  # the shield runs again on current state: a reject stays a reject
        route = "human_approved" if response == "approve" else "human_modified"
        candidate = packet.agent_proposal if response == "approve" else modified
        if candidate is None:
            return GateResult(status="reject", route=route, reason="modify sent without a proposal")
        rerun = shield.evaluate(candidate, portfolio)
        return GateResult(status="reject" if rerun.status == "reject" else "allow", route=route, reason=rerun.reason)
    if response == "escalate":
        return GateResult(status="escalate", route="reviewer_escalated", reason="passed to another reviewer")
    return GateResult(status="reject", route="human_rejected", reason="rejected by the reviewer")


# Illustrative, not from the text: floors rise with the cost and irreversibility of the action class.
CONFIDENCE_FLOOR: dict[str, Optional[float]] = {
    "read_only": 0.50, "reversible_write": 0.80, "conditionally_reversible_write": 0.95,
    "irreversible_write": None,  # never autonomous: no irreversible action without approval
}


def confidence_gate(action_class: TransactionClass, calibrated_scores: list[float]) -> GateResult:
    """Gate autonomous execution on the product of per-agent confidences (calibration is assumed upstream)."""
    floor = CONFIDENCE_FLOOR[action_class]
    if not calibrated_scores or not all(math.isfinite(s) and 0.0 <= s <= 1.0 for s in calibrated_scores):
        return GateResult(status="escalate", route="invalid_scores", reason="scores must lie in [0, 1]")
    composed = math.prod(calibrated_scores)
    if floor is None or composed < floor:
        return GateResult(status="escalate", route="below_floor", reason=f"pipeline confidence {composed:.3f}")
    return GateResult(status="allow", route="autonomous", reason=f"pipeline confidence {composed:.3f}")


# Illustrative, not from the text: the contract, and the notebook's section 10 soft-escalation trade.
DEMO_CONTRACT = DelegationContract(
    T_steps=20, A_perm=["propose_trade", "draft_note"], I_obs=["positions", "risk_report", "approved_research"],
    tau=["explicit_revocation", "budget_exhaustion", "state_change", "time_limit"],
    R=Reporting(every_steps=5, format="structured status report"),
    rho_revocation="desk-01 head revokes the agent's service identity")
DEMO_REQUESTS = [("propose", "propose_trade", ["positions"], 3), ("email", "send_client_email", [], 3),
                 ("client data", "propose_trade", ["client_records"], 3), ("step 20", "draft_note", [], 20)]
PM_OVERRIDE_POLICY = core_policy().model_copy(update={"name": "PM override policy", "loss_limit": 150_000.0})
ESCALATED_TRADE = ProposedAction(symbol="TSLA", side="BUY", notional_value=800_000.0,
                                 rationale="Add beta into strength.")
CONSERVATIVE_TRADE = ESCALATED_TRADE.model_copy(update={"notional_value": 200_000.0})


def demo() -> dict[str, Any]:
    """Run the contract checks, one escalation to timeout, and the confidence gate."""
    portfolio, shield = make_base_portfolio(), DistributionalRiskShield(PM_OVERRIDE_POLICY, 25_000, random_seed=7)
    decision = shield.evaluate(ESCALATED_TRADE, portfolio)
    timing = TimeSensitivity(deadline_step=4, default="proceed", conservative_action=CONSERVATIVE_TRADE)
    packet = build_packet(ESCALATED_TRADE, decision, portfolio, timing, ["sell TLT to fund: raises gross"],
                          "policy_violation")
    return {
        "contract": {name: check_delegated_action(DEMO_CONTRACT, action, fields, step, set())
                     for name, action, fields, step in DEMO_REQUESTS},
        "shield": decision.status, "packet": packet,
        "before deadline": resolve(packet, None, 2, shield, portfolio),
        "after deadline": resolve(packet, None, 4, shield, portfolio),
        "incomplete": resolve(packet.model_copy(update={"audit_link": None}), "approve", 2, shield, portfolio),
        "gate": {cls: confidence_gate(cls, [0.95, 0.95, 0.95]) for cls in CONFIDENCE_FLOOR},
    }


def main() -> None:
    """Print the delegation checks, the handoff resolution and the confidence gate."""
    out = demo()
    print("Delegation contract (T=20 steps)")
    for name, result in out["contract"].items():
        print(f"  {name:<12} {result.status:<8} {result.reason}")
    print(f"\nShield on TSLA BUY $800,000: {out['shield']}; packet {out['packet'].audit_link}")
    for name in ("before deadline", "after deadline", "incomplete"):
        result = out[name]
        print(f"  {name:<16} {result.status:<8} {result.route:<29} {result.reason}")
    print("\nConfidence gate, three agents at 0.95 each")
    for cls, result in out["gate"].items():
        print(f"  {cls:<31} {result.status:<8} {result.reason}")


if __name__ == "__main__":
    main()
