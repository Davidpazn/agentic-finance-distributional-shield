"""Private helpers for the Chapter 14 examples: the spine's hashing convention and a hash-chained audit log."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Literal, Optional

from pydantic import BaseModel

GENESIS = "0" * 64
Stage = Literal["explore", "compile", "verify", "execute"]


def sha256_json(obj: Any) -> str:
    """SHA-256 of the spine's canonical JSON, full length (experiments.execution_spine truncates to 12)."""
    payload = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class AuditRow(BaseModel):
    """One causal-audit row; row_hash is its content-derived id."""

    model_config = {"extra": "forbid"}

    request_id: str
    stage: Stage
    input_hash: str
    output_hash: str
    outcome: str
    prev_hash: str
    row_hash: str


class AuditLog:
    """Append-only hash chain of AuditRow, genesis prev_hash of 64 zeros."""

    def __init__(self) -> None:
        self.rows: list[AuditRow] = []

    def append(self, request_id: str, stage: Stage, input_hash: str, output_hash: str, outcome: str) -> None:
        """Link a new row to the previous one and hash it."""
        body = dict(request_id=request_id, stage=stage, input_hash=input_hash, output_hash=output_hash,
                    outcome=outcome, prev_hash=self.rows[-1].row_hash if self.rows else GENESIS)
        self.rows.append(AuditRow(**body, row_hash=sha256_json(body)))

    def anchor(self) -> tuple[str, int]:
        """(head row hash, row count): kept outside the log, it makes tail truncation detectable."""
        return (self.rows[-1].row_hash if self.rows else GENESIS), len(self.rows)

    def verify(self, anchor: Optional[tuple[str, int]] = None) -> bool:
        """Recompute every link. An interior edit, insertion or deletion breaks the chain; cutting rows
        off the tail is caught only against an anchor recorded outside the log."""
        prev = GENESIS
        for row in self.rows:
            if row.prev_hash != prev or sha256_json(row.model_dump(exclude={"row_hash"})) != row.row_hash:
                return False
            prev = row.row_hash
        return anchor is None or anchor == self.anchor()
