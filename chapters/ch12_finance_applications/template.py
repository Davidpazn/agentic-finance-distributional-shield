"""Chapter 12, Synthesis of the Finance Examples: the repeated template.

Every example runs typed state -> boundary proposal -> shield -> execute | escalate | reject
-> audit row; this module holds the parts they share. Imported by the examples; no main.
"""
from __future__ import annotations

import functools
import hashlib
import json
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel

from agentic_spine import DistributionalShieldDecision, PortfolioState, RiskPolicy
from experiments.execution_spine import policy_version, state_hash

Status = Literal["allow", "escalate", "reject"]  # the spine's data values; prose says execute, escalate, reject
GENESIS_HASH = "0" * 64


def content_hash(obj: Any) -> str:
    """SHA-256 of the canonical JSON form used by ``experiments.execution_spine``."""
    payload = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class GateResult(BaseModel):
    """One deterministic check's verdict, in the spine's status vocabulary."""

    model_config = {"extra": "forbid"}

    rule: str
    status: Status
    reason: str
    error_type: Optional[str] = None


def failed_closed(rule: str, error: BaseException, on_error: Status = "reject") -> GateResult:
    """The verdict of a check that raised: never an allow, and the exception type is kept."""
    name = type(error).__name__
    return GateResult(rule=rule, status=on_error, reason=f"{rule} failed closed on {name}", error_type=name)


def fail_closed(rule: str, on_error: Status = "reject") -> Callable[[Callable[..., GateResult]], Callable[..., GateResult]]:
    """Decorator: any exception inside a gate becomes ``on_error`` instead of a silent allow."""

    def wrap(gate: Callable[..., GateResult]) -> Callable[..., GateResult]:
        @functools.wraps(gate)
        def guarded(*args: Any, **kwargs: Any) -> GateResult:
            try:
                return gate(*args, **kwargs)
            except Exception as error:  # deliberate catch-all: a broken check must deny
                return failed_closed(rule, error, on_error)

        return guarded

    return wrap


class AuditRow(BaseModel):
    """One hash-chained audit row; its id is derived from its content."""

    model_config = {"extra": "forbid"}

    case_id: str
    rule: str
    status: Status
    reason: str
    error_type: Optional[str] = None
    payload_hash: str
    prev_hash: str
    row_hash: str

    @property
    def row_id(self) -> str:
        """Short content-derived id (the spine's random ``audit_id`` is never used)."""
        return self.row_hash[:12]


class AuditLog:
    """Append-only log in which each row's ``prev_hash`` is the previous row's ``row_hash``."""

    def __init__(self) -> None:
        self.rows: list[AuditRow] = []

    def record(self, case_id: str, gate: GateResult, payload: Any) -> AuditRow:
        """Append a gate verdict and a hash of the evidence it was reached on."""
        prev_hash = self.rows[-1].row_hash if self.rows else GENESIS_HASH
        body = {"case_id": case_id, **gate.model_dump(), "payload_hash": content_hash(payload), "prev_hash": prev_hash}
        row = AuditRow(**body, row_hash=content_hash(body))
        self.rows.append(row)
        return row

    def record_shield(self, case_id: str, decision: DistributionalShieldDecision,
                      policy: RiskPolicy, portfolio: PortfolioState) -> AuditRow:
        """Append a spine shield decision with policy and state provenance, excluding its random ``audit_id``."""
        gate = GateResult(rule="DISTRIBUTIONAL_SHIELD", status=decision.status, reason=decision.reason)
        payload = {"decision": decision.model_dump(mode="json", exclude={"audit_id"}),
                   "policy_version": policy_version(policy), "state_hash": state_hash(portfolio)}
        return self.record(case_id, gate, payload)

    def verify(self, head: Optional[str] = None) -> bool:
        """Recompute the chain: an edited, inserted, dropped or reordered row breaks it; a dropped tail is caught
        only against a head row_hash kept outside the log."""
        prev_hash = GENESIS_HASH
        for row in self.rows:
            if row.prev_hash != prev_hash or content_hash(row.model_dump(exclude={"row_hash"})) != row.row_hash:
                return False
            prev_hash = row.row_hash
        return head is None or prev_hash == head
