"""Shared input, output and fail-closed handling for the hooks (Chapter 10, runtime enforcement).

A hook reads one JSON payload on stdin and answers with one JSON object and
exit code 0. A hook that crashes, exits with another code or prints something
unreadable does not block the tool call by default, so every hook here sends
its errors through `fail_closed` and `run`, which answer with the event's
blocking decision instead. A failure before `run` is reached (no interpreter,
a broken import) is out of their reach: the settings file has to cover it.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Optional, TextIO

GENESIS_HASH = "0" * 64
STATE_DIR_NAME = ".harness-state"
TOOL_AUDIT = "tool_audit.jsonl"
ORDER_AUDIT = "order_audit.jsonl"

Answer = dict  # one JSON object; empty means "no decision"
Decide = Callable[..., Answer]


def _declared() -> str:
    return os.environ.get("CLAUDE_PROJECT_DIR", "")


def project_root() -> Path:
    """The project directory: CLAUDE_PROJECT_DIR when the harness sets it, else this repository."""
    return Path(_declared()).resolve() if _declared() else Path(__file__).resolve().parents[2]


def project_spellings() -> tuple[str, ...]:
    """The project directory as text: its resolved path, and CLAUDE_PROJECT_DIR as written if that differs."""
    spellings, declared = [str(project_root())], _declared().rstrip("/")
    if os.path.isabs(declared) and declared not in spellings:
        spellings.append(declared)
    return tuple(spellings)


def state_dir() -> Path:
    """Where the paper blotter, the pending tickets and the audit chains are kept."""
    return project_root() / STATE_DIR_NAME


def sha256_of(obj: Any) -> str:
    """SHA-256 of the canonical JSON form, the convention of experiments.execution_spine."""
    payload = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pre_tool_use(decision: str, reason: str) -> Answer:
    """A PreToolUse answer; the decision is allow, ask or deny."""
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": decision,
            "permissionDecisionReason": reason,
        }
    }


def blocking_answer(event: str, payload: Any, reason: str) -> Answer:
    """The answer that stops the action for this event."""
    if event == "PreToolUse":
        return pre_tool_use("deny", reason)
    if event == "Stop" and isinstance(payload, dict) and payload.get("stop_hook_active"):
        # The agent is already continuing because of a Stop hook: blocking again would send it back once more.
        return {"systemMessage": reason}
    return {"decision": "block", "reason": reason}


def _failure(error: BaseException, where: str) -> str:
    return f"{where} failed closed on {type(error).__name__}."


def fail_closed(event: str) -> Callable[[Decide], Decide]:
    """Make a decide function total: any exception becomes the event's blocking answer."""

    def wrap(decide: Decide) -> Decide:
        where = Path(decide.__code__.co_filename).stem

        @functools.wraps(decide)
        def total(payload: Any, *args: Any, **kwargs: Any) -> Answer:
            try:
                return decide(payload, *args, **kwargs)
            except Exception as error:
                return blocking_answer(event, payload, _failure(error, where))

        return total

    return wrap


def run(decide: Decide, event: str, stdin: Optional[TextIO] = None,
        stdout: Optional[TextIO] = None, stderr: Optional[TextIO] = None) -> int:
    """Read one payload, print one decision and return the exit code; an empty answer prints nothing."""
    stdin, stdout, stderr = stdin or sys.stdin, stdout or sys.stdout, stderr or sys.stderr
    try:
        payload = None
        try:
            payload = json.load(stdin)
            if not isinstance(payload, dict):
                raise TypeError("the payload is not a JSON object")
            answer = decide(payload)
        except Exception as error:
            answer = blocking_answer(event, payload, _failure(error, "The hook"))
        if answer:
            stdout.write(json.dumps(answer) + "\n")
            stdout.flush()  # here, not at interpreter exit, so a closed pipe is caught below
        return 0
    except BaseException as error:
        # No decision reached stdout, so use the other blocking channel: exit code 2 and stderr.
        stderr.write(_failure(error, "The hook") + "\n")
        if stdout is sys.stdout:
            # The interpreter flushes stdout once more on exit; into a closed pipe that turns 2 into 120.
            os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
        return 2
