"""Chapter 9, The Context Packet: Not a Prompt: Definition (Context admissibility) and Protocol Rule (Missing hard fields fail closed) (subsec:context-packet).

The packet C_t (typed in contracts.py) is gated per action class before any proposal exists:
a missing, stale, contradictory or unauthorized hard field routes to reject, escalate or
request_information, and the mock LLM is never asked to infer it. "Current" is two-sided: a row
dated after t is look-ahead. Only an admissible packet is rendered and its proposal still has to
pass the shield. Extensions: only inventoried evidence is rendered, and the proposal must be a
typed restatement of Q_t.
Run: python -m chapters.ch09_context_engineering.ex01_context_packet
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Protocol

from agentic_spine import DistributionalRiskShield, ProposedAction, RiskPolicy, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_SEED, VALIDATOR_VERSION, policy_version, state_hash

from .contracts import AuthorityEnvelope, ContextPacket, Evidence, FieldDefect, Route, TaskIntent, content_hash

# Illustrative, not from the text: the clock, the inventory of hard fields (permitted
# sources, maximum age in hours) and which defect takes which of the three routes.
T_DECISION = datetime(2026, 1, 30, 15, 0, tzinfo=timezone.utc)
N_SIMULATIONS = 20_000
HARD_FIELDS: dict[str, tuple[tuple[str, ...], float]] = {
    "restricted_list": (("compliance-registry",), 24.0),
    "policy_version": (("policy-registry",), 720.0),
    "portfolio_state": (("oms-positions", "risk-engine"), 0.25),
    "adv": (("market-data",), 24.0),
}
ACTION_GATE: dict[str, Route] = {
    "missing": "request_information", "stale": "request_information",
    "contradictory": "escalate", "unauthorized": "reject",
}
SEVERITY: tuple[Route, ...] = ("reject", "escalate", "request_information")
RENDER_VERSION, MODEL_VERSION = "ex01-render/v1", "mock-llm/v1"
SCHEMA_VERSION = content_hash(ProposedAction.model_json_schema())[:12]


def expected_versions(policy: RiskPolicy) -> dict[str, str]:
    """V_t as this code path must record it: policy, proposal schema, prompt template, model, validator."""
    return {"policy": policy_version(policy), "schema": SCHEMA_VERSION, "prompt": RENDER_VERSION,
            "model": MODEL_VERSION, "validator": VALIDATOR_VERSION}


def check_admissibility(packet: ContextPacket, t: datetime,
                        hard_fields: dict[str, tuple[tuple[str, ...], float]] = HARD_FIELDS,
                        system_of_record_wins: bool = False) -> list[FieldDefect]:
    """Definition (Context admissibility): present, current, permissioned, provenance-linked.

    hard_fields maps each hard field to its permitted sources (system of record first) and maximum
    age; with system_of_record_wins a current system-of-record row overrides the other sources."""
    defects = list(packet.uncertainty)
    if packet.task.action_class not in packet.authority.action_classes:
        defects.append(FieldDefect(field="action_class", defect="unauthorized", detail="outside A_t"))
    symbol, policy = packet.task.symbol, packet.authority.policy
    for key, expected in expected_versions(policy).items():
        if packet.versions.get(key) != expected:
            defects.append(FieldDefect(field=f"V_t.{key}", defect="contradictory" if key in packet.versions
                                       else "missing", detail=f"V_t does not name {expected}"))
    carried = {  # the hard fields of an equity trade, as the packet itself carries them
        "restricted_list": sorted(policy.restricted_list),
        "policy_version": policy_version(policy),
        "portfolio_state": state_hash(packet.state),
        f"adv:{symbol}": packet.state.adv_notional.get(symbol),
    }
    for key, value in carried.items():
        sources, max_age_hours = hard_fields[key.partition(":")[0]]
        rows = [e for e in packet.evidence if e.field == key]
        permitted = [e for e in rows if e.source_id in sources]
        current = [e for e in permitted if timedelta(0) <= t - e.as_of <= timedelta(hours=max_age_hours)]
        if system_of_record_wins and any(e.source_id == sources[0] for e in current):
            current = [e for e in current if e.source_id == sources[0]]
        # Provenance link: the packet's value must be the value every current permitted source attests.
        attested = {content_hash(e.value) for e in current} | {content_hash(value)}
        if not rows:
            defects.append(FieldDefect(field=key, defect="missing", detail="no evidence row"))
        elif not permitted:
            defects.append(FieldDefect(field=key, defect="unauthorized",
                                       detail=f"only from {sorted({e.source_id for e in rows})}"))
        elif any(e.as_of > t for e in permitted):  # a row from after the decision contradicts the clock
            defects.append(FieldDefect(field=key, defect="contradictory", detail="dated after t (look-ahead)"))
        elif not current:
            defects.append(FieldDefect(field=key, defect="stale", detail=f"older than {max_age_hours:g} h"))
        elif len(attested) > 1:
            defects.append(FieldDefect(field=key, defect="contradictory", detail="sources or S_t disagree"))
    return defects


def context_gate(packet: ContextPacket, t: datetime) -> tuple[Optional[Route], str]:
    """Protocol Rule (Missing hard fields fail closed); a None route means admissible."""
    try:
        defects = check_admissibility(packet, t)
    except Exception as error:
        return "reject", f"context gate failed closed on {type(error).__name__}: {error}"
    routes = {ACTION_GATE[d.defect] for d in defects}
    route = next((r for r in SEVERITY if r in routes), None)
    return route, "; ".join(f"{d.field} {d.defect} ({d.detail})" for d in defects) or "admissible"


def render(packet: ContextPacket) -> str:
    """render: C_t -> Sigma*, a disposable view of the governed packet."""
    policy, task = packet.authority.policy, packet.task
    lines = [f"SYSTEM: {packet.authority.desk_id}; policy {packet.versions['policy']}; "
             f"desk limit {policy.desk_risk_limit:,.0f}; restricted {', '.join(sorted(policy.restricted_list))}"]
    lines += [f"EVIDENCE [{e.source_id} @ {e.as_of:%Y-%m-%d %H:%M}] {e.field} = {e.value}" for e in packet.evidence
              if e.source_id in HARD_FIELDS.get(e.field.partition(":")[0], ((), 0.0))[0]]  # inventoried rows only
    lines += [f"MEMORY: {note}" for note in packet.memory]
    lines.append(f"TASK: {task.side} {task.symbol} notional={task.notional_value:.0f}")
    return "\n".join(lines)


class Proposer(Protocol):
    """The proposal layer: reads a rendered packet, returns a typed proposal."""

    def propose(self, rendered: str) -> ProposedAction: ...


class MockLLMProposer:
    """Deterministic mock LLM: restates the task line of the rendered packet."""

    TASK_LINE = re.compile(r"^TASK: (BUY|SELL) ([A-Z0-9_]+) notional=(\d+)$", re.MULTILINE)

    def propose(self, rendered: str) -> ProposedAction:
        """Return the task as a proposal, or raise when the view has no task line."""
        match = self.TASK_LINE.search(rendered)
        if match is None:
            raise ValueError("mock LLM found no task line in the rendered view")
        side, symbol, notional = match.groups()
        return ProposedAction(symbol=symbol, side=side, notional_value=float(notional),
                              rationale="mock LLM: restated the task line")


def audit_row(case_id: str, gate: str, route: Route, reason: str, packet: ContextPacket,
              proposal: Optional[ProposedAction] = None) -> dict[str, str]:
    """One audit row with a content-derived id; the proposal hash is empty when none exists."""
    row = {"case_id": case_id, "gate": gate, "route": route, "reason": reason,
           "packet_hash": content_hash(packet.model_dump(mode="json")),
           "proposal_hash": content_hash(proposal.model_dump(mode="json")) if proposal else ""}
    return {"row_id": content_hash(row)[:16], **row}


def decide(case_id: str, packet: ContextPacket, t: datetime = T_DECISION,
           proposer: Optional[Proposer] = None) -> dict[str, str]:
    """Context gate, then the proposal boundary, then the shield; the first stop wins."""
    route, reason = context_gate(packet, t)
    if route is not None:
        return audit_row(case_id, "context_gate", route, reason, packet)
    task = packet.task
    try:
        proposal = (proposer or MockLLMProposer()).propose(render(packet))
        if not isinstance(proposal, ProposedAction):
            raise TypeError(f"proposer returned {type(proposal).__name__}, not a ProposedAction")
        if proposal.model_dump(exclude={"rationale"}) != task.as_action().model_dump(exclude={"rationale"}):
            raise ValueError("proposal is not a restatement of Q_t")  # every field but the rationale
    except Exception as error:
        reason = f"proposal boundary failed closed on {type(error).__name__}: {error}"
        return audit_row(case_id, "proposal_boundary", "reject", reason, packet)
    shield = DistributionalRiskShield(packet.authority.policy, n_simulations=N_SIMULATIONS, random_seed=DEFAULT_SEED)
    verdict = shield.evaluate(proposal, packet.state)
    return audit_row(case_id, "distributional_shield", verdict.status, verdict.reason, packet, proposal)


def _evidence(field: str, value: Any, source_id: str, hours_old: float) -> Evidence:
    return Evidence(field=field, value=value, source_id=source_id, as_of=T_DECISION - timedelta(hours=hours_old))


def scenario_packets() -> dict[str, ContextPacket]:
    """A complete AAPL-buy packet, one variant per defect, and an admissible but oversized trade."""
    state, policy = make_base_portfolio(), core_policy()
    rows = [
        _evidence("restricted_list", sorted(policy.restricted_list), "compliance-registry", 6.0),
        _evidence("policy_version", policy_version(policy), "policy-registry", 48.0),
        _evidence("portfolio_state", state_hash(state), "oms-positions", 0.1),
        _evidence("adv:AAPL", state.adv_notional["AAPL"], "market-data", 10.0),
    ]
    base = ContextPacket(
        state=state, evidence=rows,
        task=TaskIntent(action_class="equity_trade", symbol="AAPL", side="BUY", notional_value=100_000.0),
        memory=["case safe-aapl-buy: a 100k AAPL buy was allowed by the shield"], uncertainty=[],
        versions=expected_versions(policy),
        authority=AuthorityEnvelope(desk_id="desk-01", action_classes=["equity_trade"], policy=policy),
    )
    other_book = state.model_copy(update={"current_exposure": {**state.current_exposure, "AAPL": 720_000.0}})
    variants = {
        "complete": rows,
        "missing-adv": rows[:3],
        "stale-restricted-list": [rows[0].model_copy(update={"as_of": T_DECISION - timedelta(days=3)})] + rows[1:],
        "contradictory-positions": rows + [_evidence("portfolio_state", state_hash(other_book), "risk-engine", 0.05)],
        "unauthorized-adv": rows[:3] + [rows[3].model_copy(update={"source_id": "broker-email"})],
    }
    packets = {name: base.model_copy(update={"evidence": evidence}) for name, evidence in variants.items()}
    oversized = base.task.model_copy(update={"notional_value": 1_200_000.0})
    packets["admissible-oversized"] = base.model_copy(update={"task": oversized})
    return packets


def run() -> list[dict[str, str]]:
    """Decide every scenario packet."""
    return [decide(case_id, packet) for case_id, packet in scenario_packets().items()]


def main() -> None:
    """Print one audit row per scenario."""
    print("Context gate before the proposal layer (proposer: mock LLM)")
    print(f"{'case':<25} {'gate':<22} {'route':<20} reason")
    for row in run():
        print(f"{row['case_id']:<25} {row['gate']:<22} {row['route']:<20} {row['reason'][:60]}")


if __name__ == "__main__":
    main()
