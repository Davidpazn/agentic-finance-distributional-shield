"""Audit of an event log's fills, shared by the Chapter 7 examples (used by ex02)."""
from __future__ import annotations

from typing import Any

from ._hashing import sha256_json


def fill_audit(log: list[dict[str, Any]]) -> tuple[int, int]:
    """(proposals filled by a bound fill, total fills): equal only if every fill is bound and none repeats.

    A fill is bound when its parent is an allow from risk on a logged proposal whose hash it carries and
    whose symbol, side and notional the fill matches."""
    by_id = {row["msg_id"]: row for row in log}
    fills, filled = [row for row in log if row["topic"] == "execution"], set()
    for fill in fills:
        decision = by_id.get(fill["parent_id"], {"sender": None, "payload": {}})
        proposal = by_id.get(decision.get("parent_id"), {"msg_id": None, "topic": None, "payload": {}})
        if (decision["sender"], decision["payload"].get("status"), proposal["topic"]) == ("risk", "allow", "proposal") \
                and sha256_json(proposal["payload"]) == decision["payload"]["proposal_hash"] \
                and all(fill["payload"][k] == proposal["payload"][k] for k in ("symbol", "side", "notional_value")):
            filled.add(proposal["msg_id"])
    return len(filled), len(fills)
