"""SHA-256 over the execution spine's canonical JSON, at full length for chains and fingerprints."""
from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json(obj: Any) -> str:
    """The serialisation `experiments.execution_spine` hashes: sorted keys, compact separators."""
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))


def sha256_hex(obj: Any) -> str:
    """Full 64-hex SHA-256 of `canonical_json(obj)`."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()
