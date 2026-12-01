"""Stop hook: evidence checks before the agent may finish (Chapter 15, "the infrastructure that says no").

The agent's own account of its work is a proposal too. Before it stops, two
facts are checked without asking it: the audit chains still verify, and the
files under data/ are the ones data/MANIFEST.sha256 lists, with its hashes.
The checks are hashes only, so the hook stays fast; it does not run the tests.

What it cannot see: the manifest is a file in the same workspace. Whoever
rewrites a data file and its line in the manifest passes this gate, exactly as
whoever re-hashes an audit chain passes the chain check. An anchor outside the
workspace (the committed blob, a pinned digest in managed configuration) is
what would close that, and this showcase has none.
"""
from __future__ import annotations

import hashlib
import runpy
import sys
from pathlib import Path
from typing import Any

if "harness" not in sys.modules:  # run as a script: load the package by path, not through sys.path
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "harness" / "__init__.py"))

from harness.hooks import audit_trail, hookio

MANIFEST = "data/MANIFEST.sha256"
REPORT_ONLY = ("Do not repair the evidence yourself and do not rewrite the manifest: "
               "say what changed and let a human decide.")


def chain_problems(state: Path) -> list[str]:
    """One line per audit chain that does not verify."""
    problems = []
    for name in (hookio.TOOL_AUDIT, hookio.ORDER_AUDIT):
        intact, row = audit_trail.verify(state / name)
        if not intact:
            problems.append(f"{name} is broken at row {row}")
    return problems


def manifest_problems(root: Path) -> list[str]:
    """One line per difference between the manifest and the files under data/."""
    lines = [line for line in (root / MANIFEST).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not lines:
        return [f"{MANIFEST} lists no files"]
    problems, listed = [], set()
    for line in lines:
        digest, _, name = line.partition(" ")
        name = name.lstrip(" *")  # "hash  name" in text mode, "hash *name" in binary mode
        target = root / name
        if Path(name).parent != Path("data") or name in listed:
            problems.append(f"{MANIFEST} has a line that is not one file under data/, or lists a file twice")
        elif not target.is_file():
            problems.append(f"{name} is listed in {MANIFEST} but missing")
        elif hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            problems.append(f"{name} differs from {MANIFEST}")
        listed.add(name)
    present = sorted(f"data/{path.name}" for path in (root / "data").glob("*.csv"))
    return problems + [f"{name} is not listed in {MANIFEST}" for name in present if name not in listed]


@hookio.fail_closed("Stop")
def decide(payload: dict[str, Any]) -> hookio.Answer:
    """Block the stop while an evidence check fails; on the second attempt, report instead of looping."""
    problems = chain_problems(hookio.state_dir()) + manifest_problems(hookio.project_root())
    if not problems:
        return {}
    return hookio.blocking_answer("Stop", payload, f"Evidence checks failed: {'; '.join(problems)}. {REPORT_ONLY}")


def main() -> int:
    """Hook entry point: payload on stdin, at most one JSON object on stdout."""
    return hookio.run(decide, "Stop")


if __name__ == "__main__":
    raise SystemExit(main())
