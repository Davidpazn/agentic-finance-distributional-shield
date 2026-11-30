"""Chapter 5 audit helpers: the execution-spine content hash and a prev_hash/row_hash chain."""
from __future__ import annotations

import hashlib
import json
from typing import Any

GENESIS = "0" * 64


def content_hash(obj: Any) -> str:
    """SHA-256 of json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")), as in experiments.execution_spine."""
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str, separators=(",", ":")).encode()).hexdigest()


def verify_chain(rows: list[dict[str, Any]]) -> bool:
    """Recompute every row hash and link from the genesis hash; any edit breaks the chain."""
    links = [GENESIS] + [row["row_hash"] for row in rows[:-1]]
    return all(row["prev_hash"] == prev
               and row["row_hash"] == content_hash({k: v for k, v in row.items() if k != "row_hash"})
               for row, prev in zip(rows, links))
