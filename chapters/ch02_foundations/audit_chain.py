"""Hash-chained audit rows shared by the Chapter 2 examples.

Uses the companion's hash recipe (``experiments.execution_spine``): SHA-256 of
sorted-key, compact JSON. Each row carries ``prev_hash`` and ``row_hash``, so an
edited, dropped or reordered row breaks every hash after it.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

GENESIS = "0" * 64


def digest(obj: Any) -> str:
    """SHA-256 hex digest of the canonical JSON encoding of ``obj``."""
    payload = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def link(prev_hash: str, row: dict[str, Any]) -> dict[str, Any]:
    """Return ``row`` with ``prev_hash`` set and a ``row_hash`` covering both."""
    linked = {**row, "prev_hash": prev_hash}
    return {**linked, "row_hash": digest(linked)}


def verify_chain(rows: list[dict[str, Any]]) -> bool:
    """Recompute every link from the genesis hash; False on any mismatch."""
    prev = GENESIS
    for row in rows:
        body = {k: v for k, v in row.items() if k != "row_hash"}
        if body.get("prev_hash") != prev or digest(body) != row.get("row_hash"):
            return False
        prev = row["row_hash"]
    return True
