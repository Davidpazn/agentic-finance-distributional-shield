"""Appendix A, Self-Contained Empirical Spine for the Distributional-Shield Companion: the minimal audit row.

The audit row keeps the appendix's fields, names and order; the envelope, trace step, packet and
mandate rules around it are this companion's own contracts for the toy replay trace (ex03), an
extension. Notice that a row's digest leaves out the timestamp: a replay must reproduce decisions,
not wall time.
Run: python -m chapters.appA_technical_appendices.audit_contracts
"""
from __future__ import annotations

import hashlib
import json
from typing import Annotated, Any, Literal, Optional

from pydantic import BaseModel, Field

from agentic_spine import ActionType, ProposedAction
from chapters.appA_technical_appendices.negotiation import NegotiationOffer


def content_hash(obj: Any) -> str:
    """SHA-256 of the canonical JSON, as in experiments.execution_spine."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


class AuditRow(BaseModel):
    """The minimal audit row, fields named and ordered as printed in the appendix.

    verdict carries the row's four printed values; the calibration box names three decisions, and
    rewrite is a route of this companion's gate around the shield, never a shield status.
    """

    model_config = {"extra": "forbid"}

    timestamp: str
    case_id: str
    agent_role: Literal["proposer", "risk", "compliance", "execution", "human"]
    action_type: Optional[ActionType] = None
    symbol: Optional[str] = None
    side: Optional[Literal["BUY", "SELL"]] = None
    notional: Optional[float] = None
    pre_state_hash: str
    VaR95: Optional[float] = None
    CVaR95: Optional[float] = None
    tail_prob: Optional[float] = None
    rules_fired: list[str]
    verdict: Literal["allow", "reject", "rewrite", "escalate"]
    post_state_hash: str


class ProposalEnvelope(BaseModel):
    """What a proposer must emit: a typed proposal, an idempotency key and evidence references."""

    model_config = {"extra": "forbid"}

    idempotency_key: str = Field(min_length=1)
    evidence_refs: list[str] = Field(min_length=1)
    proposal: ProposedAction


class TraceStep(BaseModel):
    """One row of the appendix's toy replay trace table."""

    model_config = {"extra": "forbid"}

    step: int
    object: str
    status: str
    evidence: str


class MandateRules(BaseModel):
    """Extension: mandate rules stated as policy data, which the spine's RiskPolicy has no field for."""

    model_config = {"extra": "forbid", "frozen": True}

    counteroffer_needs_named_approver: bool = True
    # illustrative registry of human ids; an entry must be a non-blank opaque id
    human_approvers: tuple[Annotated[str, Field(pattern=r"^\S+$")], ...] = ("reviewer-01", "reviewer-02")


class AuditPacket(BaseModel):
    """Step 7: original proposal, rewrite, rule versions, metrics and verdicts (the rows), approver field."""

    model_config = {"extra": "forbid"}

    case_id: str
    raw_proposal: str
    caller_role: str
    rewrite: Optional[NegotiationOffer]
    rule_versions: dict[str, str]
    mandate_rules: MandateRules  # stored in full so a replay applies the same rules
    n_simulations: int
    seed: int
    rows: list[AuditRow]
    shield_recheck: Optional[Literal["allow", "escalate", "reject"]] = None  # the shield's own verdict on the rewrite
    approver: Optional[str] = Field(default=None, min_length=1)


def row_digest(row: AuditRow) -> str:
    """Everything a replay must reproduce: the row without its timestamp."""
    return content_hash(row.model_dump(mode="json", exclude={"timestamp"}))


def main() -> None:
    print("Minimal audit row, as printed in the appendix:")
    for name, field in AuditRow.model_fields.items():
        print(f"  {name:<16}{'required' if field.is_required() else 'optional'}")


if __name__ == "__main__":
    main()
