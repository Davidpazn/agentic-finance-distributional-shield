"""PreToolUse hook on the order adapter (Chapter 10, runtime enforcement; Chapter 15, the autonomy gate).

Trigger: a Bash call that names the adapter, or an MCP tool called
mcp__<server>__submit_order. Predicate: the repository's risk shield, with the
adapter's own configuration. Enforcement: the shield's allow, escalate and
reject become the harness's allow, ask and deny, and every decision is written
to the order audit chain before it is given.

An `allow` removes the human prompt, so it is given only to a command spelled
exactly as the adapter call: fixed words, compared as text. "Resolves to the
same file" is not "runs the same program". This is the earlier of two gates;
the adapter asks the shield again, because a hook on a shell command can be
worked around and authority sits where the order is executed.
"""
from __future__ import annotations

import re
import runpy
import shlex
import sys
import unicodedata
from pathlib import Path
from typing import Any, Optional

try:
    if "harness" not in sys.modules:  # run as a script: load the package by path, not through sys.path
        runpy.run_path(str(Path(__file__).resolve().parents[2] / "harness" / "__init__.py"))
    from harness.hooks import audit_trail, hookio
except BaseException as error:  # nothing can answer on stdout yet: exit code 2 is the blocking channel
    sys.stderr.write(f"shield_gate failed closed on {type(error).__name__} while importing.\n")
    raise SystemExit(2)

INTERPRETER, ADAPTER = ".venv/bin/python", "harness/tools/submit_order.py"
MCP_SUBMIT = re.compile(r"mcp__(.+)__submit_order")
# Servers known to pass the proposal to submit(). Empty: the hook cannot know what another server does.
TRUSTED_MCP_SERVERS: frozenset = frozenset()
BASH_FIELDS = frozenset({"command", "description", "timeout", "run_in_background", "dangerouslyDisableSandbox"})
BASH_SWITCHES = ("run_in_background", "dangerouslyDisableSandbox")  # accepted only when absent or off
SHAPE = (f"{INTERPRETER} {ADAPTER} '<json proposal>' [--idempotency-key KEY], run from the project root, "
         "as plain words and single-quoted strings with no apostrophe inside the JSON")
ASK_NOTE = ("Approving this prompt only lets the agent queue the order as a pending ticket; nothing executes. "
            "Release is a separate step that a human runs in a terminal.")
RELEASE_DENIED = "Releasing an escalated order is a human step. No role grants itself authority."
NAMED_ONLY = ("A shell command may name the adapter only to make that one call, and may not name the release "
              "tool at all. To read either file, use the Read tool.")


def _adapter() -> Any:
    """The adapter module, imported on first use: most Bash calls are not orders and should not pay for numpy."""
    from harness.tools import submit_order

    return submit_order


def _mentions(text: str, name: str) -> bool:
    """True if the text spells the name once case, compatibility forms and shell quoting are set aside."""
    return name in re.sub(r"['\"\\]", "", unicodedata.normalize("NFKC", text)).casefold()


def _answer(decision: str, logged: str, shown: str, evidence: Any, digest: Optional[str] = None) -> hookio.Answer:
    """Write the decision to the order audit chain, then give it. No row, no answer: the caller fails closed."""
    chain = hookio.state_dir() / hookio.ORDER_AUDIT
    intact, row = audit_trail.verify(chain)
    if not intact:  # nothing is appended to a chain that does not verify, and nothing is allowed on it
        return hookio.pre_tool_use("deny", f"The order audit chain is broken at row {row}; "
                                           "nothing is decided without a sound record.")
    audit_trail.append_row(chain, {
        "outcome": f"gate_{decision}", "reason": logged,
        "proposal_hash": digest, "input_sha256": hookio.sha256_of(evidence),
    })
    return hookio.pre_tool_use(decision, shown) if decision != "none" else {}


def accepted_call(tool_input: dict[str, Any], cwd: Optional[str]) -> str:
    """Return the proposal JSON if the Bash call is the one accepted call, else raise ValueError."""
    if set(tool_input) - BASH_FIELDS or any(tool_input.get(name) for name in BASH_SWITCHES):
        raise ValueError("The call carries options the gate does not know to be harmless.")
    command = tool_input["command"]
    argv = shlex.split(command)
    # Anything shlex would quote differently could be read differently by the shell: operators,
    # substitutions, redirections, double quotes, escapes. Only spaces and newlines are trimmed:
    # shlex also skips a carriage return, which a shell keeps as part of the word.
    if shlex.join(argv) != command.strip(" \n"):
        raise ValueError("Shell operators, substitutions, redirections and double quotes are not accepted.")
    if len(argv) < 3:
        raise ValueError("The JSON proposal is missing.")
    roots = hookio.project_spellings()
    for word, relative in zip(argv, (INTERPRETER, ADAPTER)):
        # Compared as text. A word that merely resolves to the right file (X=1/../.venv/bin/python)
        # can be something else to a shell: there, that one is a variable assignment.
        if word not in {f"{root}/{relative}" for root in roots} | ({relative} if cwd in roots else set()):
            raise ValueError(f"The first two words must be exactly {INTERPRETER} and {ADAPTER}, "
                             "run from the project root, or their absolute paths under it.")
    source, state_arg, _key = _adapter().parse_argv(argv[2:])
    if state_arg is not None:
        raise ValueError("An agent does not choose where the books are kept: leave out --state-dir.")
    return source


def _verdict(source: Any, evidence: Any, may_allow: bool) -> hookio.Answer:
    """Validate a proposal, ask the shield and map its status to a permission decision."""
    adapter = _adapter()
    try:
        proposal = adapter.load_proposal(source)
    except ValueError as error:
        return _answer("deny", f"Malformed proposal. {error}", f"Malformed proposal. {error}", evidence)
    decision, digest = adapter.evaluate(proposal), adapter.book.proposal_hash(proposal)
    if decision.status == "allow":
        # An unlisted MCP server gets no decision: the normal permission flow asks the human.
        return _answer("allow" if may_allow else "none", decision.reason, decision.reason, evidence, digest)
    if decision.status == "escalate":
        shown = f"The shield escalates this order: {decision.reason} {ASK_NOTE}"
        return _answer("ask", decision.reason, shown, evidence, digest)
    return _answer("deny", decision.reason, f"The shield rejects this order: {decision.reason}", evidence, digest)


@hookio.fail_closed("PreToolUse")
def decide(payload: dict[str, Any]) -> hookio.Answer:
    """Allow, ask or deny a proposed order; a tool call that is not the adapter gets no decision."""
    try:
        return _decide(payload)
    except Exception as error:
        # The wrapper turns this into a deny. It is recorded like any other, if a row can still be written.
        _answer("deny", f"Failed closed on {type(error).__name__}.", "", payload)
        raise


def _decide(payload: dict[str, Any]) -> hookio.Answer:
    tool, tool_input = payload["tool_name"], payload["tool_input"]
    if _mentions(tool, "release_order"):
        return _answer("deny", "Names the release tool.", RELEASE_DENIED, tool_input)
    server = MCP_SUBMIT.fullmatch(tool)
    if server:
        if not isinstance(tool_input, dict):
            reason = "Malformed proposal. The tool input must be the proposal object."
            return _answer("deny", reason, reason, tool_input)
        return _verdict(tool_input, tool_input, may_allow=server.group(1) in TRUSTED_MCP_SERVERS)
    if tool != "Bash":
        return {}
    command = tool_input["command"]
    if _mentions(command, "release_order"):
        return _answer("deny", "Names the release tool.", f"{RELEASE_DENIED} {NAMED_ONLY}", tool_input)
    if not _mentions(command, "submit_order"):
        return {}
    try:
        source = accepted_call(tool_input, payload.get("cwd"))
    except ValueError as error:
        shown = f"Not the accepted call. {error} The adapter takes one shape: {SHAPE}. {NAMED_ONLY}"
        return _answer("deny", "Not the accepted call.", shown, tool_input)
    return _verdict(source, tool_input, may_allow=True)


def main() -> int:
    """Hook entry point: payload on stdin, at most one JSON object on stdout."""
    return hookio.run(decide, "PreToolUse")


if __name__ == "__main__":
    raise SystemExit(main())
