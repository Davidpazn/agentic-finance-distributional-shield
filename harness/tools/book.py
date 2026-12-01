"""The paper book behind the adapter: blotter, tickets and the order audit chain (Chapter 15, audit logging and replay).

The adapter and the release step write through this file, always in one order:
the audit row first, then the fill. No record, no execution. The blotter is a
plain JSON Lines file and the chain has no outside anchor; both sit in a
directory the caller names, so every guarantee here is per state directory.
"""
from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

from agentic_spine import ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import policy_version, state_hash
from harness.hooks import audit_trail, hookio

BLOTTER, PENDING, RELEASED = "blotter.jsonl", "pending", "released"


def proposal_hash(proposal: ProposedAction) -> str:
    """SHA-256 of the validated proposal: the identity behind tickets and default idempotency keys."""
    return hookio.sha256_of(proposal.model_dump(mode="json"))


def ticket_id_for(proposal: ProposedAction) -> str:
    """The ticket id of an escalated proposal, derived from its hash."""
    return "tkt-" + proposal_hash(proposal)[:12]


@contextmanager
def locked(state: Path) -> Iterator[None]:
    """Hold the state directory's lock, so two calls cannot both pass the idempotency check."""
    state.mkdir(parents=True, exist_ok=True)
    with open(state / "lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def fills(state: Path) -> list[dict[str, Any]]:
    """The paper blotter, oldest fill first."""
    return _rows(state / BLOTTER)


def audit_rows(state: Path) -> list[dict[str, Any]]:
    """The order audit chain, oldest row first."""
    return _rows(state / hookio.ORDER_AUDIT)


def audit_fault(state: Path) -> Optional[str]:
    """A reason to refuse when the order audit chain does not verify, else None."""
    intact, row = audit_trail.verify(state / hookio.ORDER_AUDIT)
    return None if intact else f"The order audit chain is broken at row {row}; nothing executes without a sound record."


def record(state: Path, outcome: str, reason: str, proposal: Optional[ProposedAction] = None,
           **extra: Any) -> None:
    """Append one row to the order audit chain. Callers do this before they book anything."""
    audit_trail.append_row(state / hookio.ORDER_AUDIT, {
        "outcome": outcome,
        "reason": reason,
        "proposal_hash": proposal_hash(proposal) if proposal else None,
        "policy_version": policy_version(core_policy()),
        "state_hash": state_hash(make_base_portfolio()),
        **extra,
    })


def book_fill(state: Path, proposal: ProposedAction, key: str, shield_status: str,
              approver: Optional[str] = None) -> dict[str, Any]:
    """Append a paper fill to the blotter and return it. The fill keeps the whole proposal, for replay."""
    fill: dict[str, Any] = {
        "idempotency_key": key,
        "proposal_hash": proposal_hash(proposal),
        "proposal": proposal.model_dump(mode="json"),
        "shield_status": shield_status,
        "approver": approver,
    }
    fill["fill_id"] = "fill-" + hookio.sha256_of(fill)[:12]
    with open(state / BLOTTER, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(fill, sort_keys=True) + "\n")
    return fill
