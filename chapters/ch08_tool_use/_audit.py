"""Chapter 8, shared helpers: the tamper-evident audit log and a simulated clock.

The chapter asks for logs "with cryptographic hashes chaining log entries". Hashes follow
``experiments.execution_spine``: SHA-256 of the canonical JSON form. Not a runnable example.
"""
from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

GENESIS_HASH = "0" * 64
EPOCH = datetime(2026, 1, 30, 14, 30, tzinfo=timezone.utc)  # illustrative start time, not from the text


def canonical_hash(obj: Any) -> str:
    """Full SHA-256 of ``json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))``."""
    payload = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class HashChainedLog:
    """Append-only log; each row stores ``prev_hash`` and ``row_hash`` = hash of the rest of the row."""

    def __init__(self) -> None:
        self._rows: list[dict[str, Any]] = []

    def append(self, record: dict[str, Any]) -> dict[str, Any]:
        """Append one record and return the stored row, including its chain fields."""
        prev_hash = self._rows[-1]["row_hash"] if self._rows else GENESIS_HASH
        body = {**copy.deepcopy(record), "seq": len(self._rows), "prev_hash": prev_hash}
        row = {**body, "row_hash": canonical_hash(body)}
        self._rows.append(row)
        return copy.deepcopy(row)

    @property
    def rows(self) -> list[dict[str, Any]]:
        """A deep copy of the rows, so callers cannot edit the log in place."""
        return copy.deepcopy(self._rows)


def first_broken_row(rows: list[dict[str, Any]]) -> Optional[int]:
    """Index of the first row whose link or hash fails to verify; ``None`` if the chain is intact.

    Dropping rows from the end leaves a valid chain: detecting truncation needs an anchor kept elsewhere,
    such as the last row_hash.
    """
    prev_hash = GENESIS_HASH
    for index, row in enumerate(rows):
        body = {key: value for key, value in row.items() if key != "row_hash"}
        if row.get("prev_hash") != prev_hash or canonical_hash(body) != row.get("row_hash"):
            return index
        prev_hash = row["row_hash"]
    return None


class SimClock:
    """Simulated clock: time moves only when ``advance`` is called, so runs are reproducible."""

    def __init__(self, start: datetime = EPOCH) -> None:
        self._now = start

    def now(self) -> datetime:
        """Current simulated time (timezone-aware UTC)."""
        return self._now

    def advance(self, seconds: float) -> datetime:
        """Move the clock forward and return the new time."""
        self._now = self._now + timedelta(seconds=seconds)
        return self._now
