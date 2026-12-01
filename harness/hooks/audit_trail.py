"""PostToolUse hook: a hash-chained record of tool calls (Chapter 10, "logging and continuing"; Chapter 15, replay).

Each row carries the hash of the row before it, so an edited, removed or
reordered row breaks the chain at that point. The row stores a hash of the
tool input, never the input: it can contain anything. There is no timestamp;
the row order is the clock. The chain has no key and no anchor outside this
file, so it cannot show that rows were cut from its end, or that it was
re-hashed from any row onward by someone who can write the file.
"""
from __future__ import annotations

import fcntl
import json
import os
import runpy
import stat
import sys
from pathlib import Path
from typing import Any, Optional

if "harness" not in sys.modules:  # run as a script: load the package by path, not through sys.path
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "harness" / "__init__.py"))

from harness.hooks import hookio


def _open(path: Path, flags: int) -> int:
    """A descriptor on the chain file itself; a link, a device or a pipe in its place is refused, never followed."""
    # A row written through a link to /dev/null would count as recorded and be nowhere. O_NONBLOCK: a pipe
    # is refused at once instead of waiting for a writer; it changes nothing for a regular file.
    descriptor = os.open(path, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o644)
    if not stat.S_ISREG(os.fstat(descriptor).st_mode):
        os.close(descriptor)
        raise OSError(f"{path.name} is not a regular file")
    return descriptor


def append_row(path: Path, fields: dict[str, Any]) -> dict[str, Any]:
    """Append one row to the chain at `path` and return it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with os.fdopen(_open(path, os.O_RDWR | os.O_CREAT | os.O_APPEND), "a+", encoding="utf-8") as handle:
        # Hooks for parallel tool calls run at the same time: the lock keeps the chain linear.
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        text = handle.read()
        lines = text.splitlines()
        prev_hash = json.loads(lines[-1])["row_hash"] if lines else hookio.GENESIS_HASH
        row = dict(fields, seq=len(lines), prev_hash=prev_hash)
        row["row_hash"] = hookio.sha256_of(row)
        # A file that lost its last newline would otherwise get two rows on one line.
        handle.write(("" if text.endswith("\n") or not text else "\n") + json.dumps(row, sort_keys=True) + "\n")
    return row


def verify(path: Path) -> tuple[bool, int]:
    """Return (True, -1) for an intact chain, else (False, index of the first bad row).

    A missing file is an empty chain; anything but a regular file in its place raises.
    """
    try:
        descriptor = _open(path, os.O_RDONLY)
    except FileNotFoundError:
        return True, -1
    with os.fdopen(descriptor, "rb") as handle:
        data = handle.read()
    prev_hash = hookio.GENESIS_HASH
    for index, line in enumerate(data.splitlines()):
        try:
            row = json.loads(line)
            body = {key: value for key, value in row.items() if key != "row_hash"}
            intact = (row["seq"] == index and row["prev_hash"] == prev_hash
                      and row["row_hash"] == hookio.sha256_of(body))
        except (ValueError, KeyError, TypeError, AttributeError):
            intact = False
        if not intact:
            return False, index
        prev_hash = row["row_hash"]
    return True, -1


@hookio.fail_closed("PostToolUse")
def decide(payload: dict[str, Any], path: Optional[Path] = None) -> hookio.Answer:
    """Record one tool call and let the session continue."""
    append_row(path or hookio.state_dir() / hookio.TOOL_AUDIT, {
        "session_id": payload.get("session_id"),
        "tool_name": payload.get("tool_name"),
        "input_sha256": hookio.sha256_of(payload.get("tool_input")),
    })
    return {}


def main() -> int:
    """Hook entry point: payload on stdin, at most one JSON object on stdout."""
    return hookio.run(decide, "PostToolUse")


if __name__ == "__main__":
    raise SystemExit(main())
