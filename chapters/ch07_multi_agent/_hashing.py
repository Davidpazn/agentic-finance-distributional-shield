"""Canonical hashing and hash chains shared by the Chapter 7 examples, following experiments.execution_spine."""
from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

GENESIS = "0" * 64


def sha256_json(obj: Any) -> str:
    """SHA-256 of json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def append_chained(log: list[dict[str, Any]], row: dict[str, Any]) -> None:
    """Append a row linked to its predecessor by prev_hash and sealed by row_hash."""
    body = {**row, "prev_hash": log[-1]["row_hash"] if log else GENESIS}
    log.append({**body, "row_hash": sha256_json(body)})


def verify_chain(log: list[dict[str, Any]]) -> Optional[int]:
    """Index of the first row whose link or content hash breaks; None if the chain holds."""
    for i, row in enumerate(log):
        body = {k: v for k, v in row.items() if k != "row_hash"}
        if row["prev_hash"] != (log[i - 1]["row_hash"] if i else GENESIS) or sha256_json(body) != row["row_hash"]:
            return i
    return None
