"""Chapter 15: the house content hash, restated from experiments.execution_spine.

SHA-256 of ``json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))``, the recipe the spine's
``policy_version`` and ``state_hash`` use, so ids built here agree with theirs.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_hash(obj: Any, length: int = 64) -> str:
    """Hex SHA-256 of the canonical JSON form of ``obj``, truncated to ``length`` characters."""
    payload = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:length]
