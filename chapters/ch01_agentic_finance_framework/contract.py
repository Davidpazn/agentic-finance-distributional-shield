"""Chapter 1, The minimal production contract: the printed listing and its fail-closed variants.

The first block is the chapter's listing field for field, with ``Optional[X]`` for
``X | None`` so it runs on Python 3.9. The ``Strict*`` subclasses below it add what the
listing leaves out: unknown fields, non-UTC timestamps and malformed hashes are rejected.
Run: python -m chapters.ch01_agentic_finance_framework.contract
"""
from __future__ import annotations

import re
from datetime import datetime
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class ActionType(str, Enum):
    EXTRACT = "extract"
    RECOMMEND = "recommend"
    EXECUTE_TRADE = "execute_trade"
    ROUTE_ORDER = "route_order"
    OPEN_CASE = "open_case"
    ESCALATE = "escalate"
    REJECT = "reject"


class EvidenceRef(BaseModel):
    source_id: str
    source_type: Literal[
        "filing", "policy", "market_data", "audit_log",
        "client_record", "risk_report", "legal_agreement"
    ]
    timestamp_utc: str
    version: str
    hash: str
    permission_scope: str


class BeliefState(BaseModel):
    case_id: str
    as_of_utc: str
    retrieved_evidence: list[EvidenceRef]
    normalized_facts: dict[str, Any]
    missing_fields: list[str]
    contradictions: list[str]
    uncertainty: dict[str, float]
    active_policy_versions: dict[str, str]


class ProposedAction(BaseModel):
    action_type: ActionType
    payload: dict[str, Any]
    intended_side_effect: str
    rationale: str
    evidence: list[EvidenceRef]
    confidence: float = Field(ge=0.0, le=1.0)
    idempotency_key: str


class RiskMetrics(BaseModel):
    var_95: Optional[float] = None
    cvar_95: Optional[float] = None
    tail_probability: Optional[float] = None
    concentration_after: dict[str, float] = {}
    liquidity_cost_estimate: Optional[float] = None
    stress_loss: dict[str, float] = {}


class ShieldDecision(BaseModel):
    status: Literal["allow", "reject", "escalate", "rewrite"]
    reason: str
    checked_rules: list[str]
    validator_versions: dict[str, str]
    risk_metrics: Optional[RiskMetrics] = None
    rewritten_payload: Optional[dict[str, Any]] = None


class ExecutionResult(BaseModel):
    executed: bool
    execution_adapter: str
    external_reference: Optional[str] = None
    post_state_hash: Optional[str] = None
    error: Optional[str] = None


class AgentContract(BaseModel):
    belief: BeliefState              # rho_t(H_t)
    proposal: ProposedAction         # pi_t(b_t)
    shield_decision: ShieldDecision  # Pi_t(proposal; belief)
    execution_result: ExecutionResult
    memory_update: dict[str, Any]    # M_t
    objective_trace: dict[str, Any]  # J


# Fail-closed variants: separately named, so the printed listing above stays as printed.
FORBID = {"extra": "forbid"}
SHA256_HEX = re.compile(r"[0-9a-f]{64}")
# One explicit grammar, so Python 3.9 and 3.12 accept the same strings (fromisoformat differs between them).
UTC_TIMESTAMP = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{3}(\d{3})?)?(Z|\+00:00)")


def parse_utc(value: str) -> datetime:
    """Parse YYYY-MM-DDTHH:MM:SS[.fff[fff]] with a Z or +00:00 suffix; anything else raises."""
    if not UTC_TIMESTAMP.fullmatch(value):
        raise ValueError(f"timestamp {value!r} is not ISO-8601 UTC")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class StrictEvidenceRef(EvidenceRef):
    """EvidenceRef that rejects unknown fields, non-UTC timestamps and non-SHA-256 hashes."""

    model_config = FORBID

    @field_validator("timestamp_utc")
    @classmethod
    def _utc(cls, value: str) -> str:
        parse_utc(value)
        return value

    @field_validator("hash")
    @classmethod
    def _sha256(cls, value: str) -> str:
        if not SHA256_HEX.fullmatch(value):
            raise ValueError("hash must be a 64-character lowercase SHA-256 hex digest")
        return value


class StrictBeliefState(BeliefState):
    """BeliefState over strict evidence, with a UTC as-of time."""

    model_config = FORBID
    retrieved_evidence: list[StrictEvidenceRef]

    @field_validator("as_of_utc")
    @classmethod
    def _utc(cls, value: str) -> str:
        parse_utc(value)
        return value


class StrictProposedAction(ProposedAction):
    """ProposedAction over strict evidence, with a non-blank idempotency key (stored stripped)."""

    model_config = FORBID
    evidence: list[StrictEvidenceRef]

    @field_validator("idempotency_key")
    @classmethod
    def _key(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("idempotency_key must not be blank")
        return value.strip()


class StrictRiskMetrics(RiskMetrics):
    """RiskMetrics with finite numbers, a probability in [0, 1], a non-negative cost and CVaR >= VaR."""

    model_config = {"extra": "forbid", "allow_inf_nan": False}
    tail_probability: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    liquidity_cost_estimate: Optional[float] = Field(default=None, ge=0.0)

    @model_validator(mode="after")
    def _cvar_at_least_var(self) -> "StrictRiskMetrics":
        if self.var_95 is not None and self.cvar_95 is not None and self.cvar_95 < self.var_95:
            raise ValueError("CVaR_95 cannot be below VaR_95")
        return self


class StrictShieldDecision(ShieldDecision):
    """ShieldDecision with strict risk metrics."""

    model_config = FORBID
    risk_metrics: Optional[StrictRiskMetrics] = None


class StrictExecutionResult(ExecutionResult):
    """ExecutionResult that rejects unknown fields."""

    model_config = FORBID


class StrictAgentContract(AgentContract):
    """AgentContract assembled only from strict parts, in which an execution always follows an allow."""

    model_config = FORBID
    belief: StrictBeliefState
    proposal: StrictProposedAction
    shield_decision: StrictShieldDecision
    execution_result: StrictExecutionResult

    @model_validator(mode="after")
    def _executed_only_on_allow(self) -> "StrictAgentContract":
        if self.execution_result.executed and self.shield_decision.status != "allow":
            raise ValueError(f"executed after a {self.shield_decision.status} decision")
        return self


def main() -> None:
    """Print each printed model's fields in order."""
    printed = (EvidenceRef, BeliefState, ProposedAction, RiskMetrics, ShieldDecision, ExecutionResult, AgentContract)
    for model in printed:
        print(f"{model.__name__:<16}{', '.join(model.model_fields)}")


if __name__ == "__main__":
    main()
