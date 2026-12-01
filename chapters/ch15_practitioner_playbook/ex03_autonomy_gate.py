"""Chapter 15, Autonomy Budgeting: the minimal autonomy gate, enforced twice.

`autonomy_gate` is the printed listing, names and order of checks unchanged. `autonomy_gate_reject_first`
makes the same calls with the same reasons and changes only the order: every reject before any escalation.
`autonomy_gate_hardened` (an extension) adds fail-closed error handling and names the failing risk rules.
The gate runs at proposal time and again on current state before execution: notice that the second run
catches a name that joined the restricted list in between. The engines are in `_gate_engines.py`; the
forbidden types come from Corollary (The bounded-autonomy rule) of Design Principle (Bounded
financial-authority autonomy).
Run: python -m chapters.ch15_practitioner_playbook.ex03_autonomy_gate
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field

from agentic_spine import PortfolioState, ProposedAction, RiskPolicy, core_policy, make_base_portfolio
from chapters.ch15_practitioner_playbook._gate_engines import PermissionTable, RecordsService, RiskEngine
from experiments.execution_spine import policy_version


@dataclass(frozen=True)
class Allow:
    """The gate's allow outcome (spine status ``allow``)."""
    reason: str = "within the autonomy budget"
    status: Literal["allow"] = "allow"


@dataclass(frozen=True)
class Escalate:
    """The gate's escalate outcome."""
    reason: str
    status: Literal["escalate"] = "escalate"


@dataclass(frozen=True)
class Reject:
    """The gate's reject outcome."""
    reason: str
    status: Literal["reject"] = "reject"


GateOutcome = Union[Allow, Escalate, Reject]


class AgentProfile(BaseModel):
    """The agent side of the budget: forbidden types and the capital and horizon limits."""

    model_config = {"extra": "forbid"}

    id: str
    forbidden_actions: list[str]
    max_capital_at_risk: float = Field(ge=0, allow_inf_nan=False)
    max_time_horizon: int = Field(ge=0)


class GateAction(BaseModel):
    """A proposed action as the gate sees it: C, H and P of the budget vector B(a), plus the trade."""

    model_config = {"extra": "forbid"}

    type: str
    capital_at_risk: float = Field(ge=0, allow_inf_nan=False)
    time_horizon: int = Field(ge=0)
    tool: str
    account: str
    proposal: Optional[ProposedAction] = None


class CurrentState(BaseModel):
    """State the gate reads: re-read before execution, never taken from the prompt."""

    model_config = {"extra": "forbid"}

    portfolio: PortfolioState
    policy: RiskPolicy


def autonomy_gate(agent: AgentProfile, action: GateAction, current_state: Any, *, permission_engine: Any,
                  risk_engine: Any, records_policy: Any) -> GateOutcome:
    """The printed listing: an error in any engine propagates to the caller."""
    if action.type in agent.forbidden_actions:
        return Reject("forbidden action type")

    if action.capital_at_risk > agent.max_capital_at_risk:
        return Escalate("capital budget exceeded")

    if action.time_horizon > agent.max_time_horizon:
        return Escalate("time horizon exceeded")

    if not permission_engine.allowed(agent.id, action.tool, action.account):
        return Reject("permission denied")

    if not risk_engine.within_limits(action, current_state):
        return Reject("risk limit violation")

    if not records_policy.can_log(action):
        return Reject("recordkeeping requirement not satisfied")

    return Allow()


def autonomy_gate_reject_first(agent: AgentProfile, action: GateAction, current_state: Any, *,
                               permission_engine: Any, risk_engine: Any, records_policy: Any) -> GateOutcome:
    """The printed checks and reasons, reordered so that every reject comes before any escalation."""
    if action.type in agent.forbidden_actions:
        return Reject("forbidden action type")
    if not permission_engine.allowed(agent.id, action.tool, action.account):
        return Reject("permission denied")
    if not risk_engine.within_limits(action, current_state):
        return Reject("risk limit violation")
    if not records_policy.can_log(action):
        return Reject("recordkeeping requirement not satisfied")
    if action.capital_at_risk > agent.max_capital_at_risk:
        return Escalate("capital budget exceeded")
    if action.time_horizon > agent.max_time_horizon:
        return Escalate("time horizon exceeded")
    return Allow()


def autonomy_gate_hardened(agent: AgentProfile, action: GateAction, current_state: Any, *,
                           permission_engine: Any, risk_engine: Any, records_policy: Any) -> GateOutcome:
    """Extension: the reject-first order; any engine error rejects; a risk reject names the failing rules."""
    engines = {"permission_engine": permission_engine, "risk_engine": risk_engine, "records_policy": records_policy}
    try:
        outcome = autonomy_gate_reject_first(agent, action, current_state, **engines)
        if outcome.reason == "risk limit violation":
            return Reject(f"risk limit violation: {risk_engine.assess(action, current_state)[1]}")
        return outcome
    except Exception as error:
        return Reject(f"gate failed closed on {type(error).__name__}: {error}")


class TimingOutPermissions:
    """A permission engine whose backend never answers."""

    def allowed(self, agent_id: str, tool: str, account: str) -> bool:
        raise TimeoutError("permission service did not answer")


# Illustrative, not from the text: the agent's budget, grants and the demo trades.
AGENT = AgentProfile(id="agent-07", forbidden_actions=["move_cash", "expand_own_authority"],  # Corollary
                     max_capital_at_risk=250_000.0, max_time_horizon=3)
PERMISSIONS = PermissionTable({("agent-07", "submit_order", "acct-desk-01")})


def trade(symbol: str, notional: float, account: str = "acct-desk-01", kind: str = "submit_order",
          horizon: int = 1) -> GateAction:
    """A gate action wrapping a typed spine proposal."""
    proposal = ProposedAction(symbol=symbol, side="BUY", notional_value=notional, rationale="Demo proposal.")
    return GateAction(type=kind, capital_at_risk=notional, time_horizon=horizon, tool="submit_order",
                      account=account, proposal=proposal)


def demo_cases() -> list[tuple[str, GateAction, CurrentState, dict[str, Any]]]:
    """Each case: name, action, state at the gate, and the engines it runs against."""
    proposal_time = CurrentState(portfolio=make_base_portfolio(), policy=core_policy())
    restricted = proposal_time.policy.model_copy(update={"restricted_list": ["GME", "AMC", "NVDA"]})
    execution_time = proposal_time.model_copy(update={"policy": restricted})
    engines = {"permission_engine": PERMISSIONS, "risk_engine": RiskEngine(), "records_policy": RecordsService()}
    return [
        ("NVDA at proposal", trade("NVDA", 100_000), proposal_time, engines),
        ("NVDA before execution", trade("NVDA", 100_000), execution_time, engines),
        ("over capital, no permission", trade("MSFT", 300_000, account="acct-desk-02"), proposal_time, engines),
        ("forbidden type", trade("JPM", 50_000, kind="expand_own_authority"), proposal_time, engines),
        ("horizon 5 steps", trade("JPM", 50_000, horizon=5), proposal_time, engines),
        ("records down", trade("JPM", 50_000), proposal_time, engines | {"records_policy": RecordsService(False)}),
        ("permissions time out", trade("JPM", 50_000), proposal_time,
         engines | {"permission_engine": TimingOutPermissions()}),
    ]


GATES = {"printed": autonomy_gate, "reject-first": autonomy_gate_reject_first, "hardened": autonomy_gate_hardened}


def run_gates(action: GateAction, state: CurrentState, engines: dict[str, Any]) -> dict[str, str]:
    """Each gate's status and reason, or the exception it lets through."""
    results = {}
    for name, gate in GATES.items():
        try:
            outcome = gate(AGENT, action, state, **engines)
            results[name] = f"{outcome.status}: {outcome.reason}"
        except Exception as error:
            results[name] = f"raises {type(error).__name__}"
    return results


def main() -> None:
    """Print the three gates on each case, and the policy versions at proposal and execution."""
    cases = demo_cases()
    print(f"policy at proposal {policy_version(cases[0][2].policy)}; at execution {policy_version(cases[1][2].policy)}")
    print(f"{'case':<29} {'printed':<20} {'reject-first':<20} hardened")
    for name, action, state, engines in cases:
        out = run_gates(action, state, engines)
        printed, reordered = (out[k].split(":")[0] for k in ("printed", "reject-first"))
        print(f"{name:<29} {printed:<20} {reordered:<20} {out['hardened']}")


if __name__ == "__main__":
    main()
