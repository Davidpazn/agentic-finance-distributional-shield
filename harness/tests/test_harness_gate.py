"""The PreToolUse gate on the order adapter.

Payloads are constructed here from the documented shapes; no harness runs.
Every test works in a throwaway project directory, because the gate writes
each decision to that project's order audit chain.
"""
from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest

from harness.hooks import audit_trail, hookio, shield_gate
from harness.tools import book, submit_order as adapter

GATE = "harness/hooks/shield_gate.py"
CALL = ".venv/bin/python harness/tools/submit_order.py"
ALLOW = {"symbol": "AAPL", "side": "BUY", "notional_value": 100_000.0, "rationale": "Add to core tech."}
ESCALATE = {"symbol": "NVDA", "side": "BUY", "notional_value": 500_000.0, "rationale": "Add to semis."}
REJECT = {"symbol": "GME", "side": "BUY", "notional_value": 250_000.0, "rationale": "Momentum."}
QUOTED = shlex.quote(json.dumps(ALLOW))


def bash(command: str, cwd: object, **fields: object) -> dict:
    payload = {"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": dict(fields, command=command)}
    return payload if cwd is None else dict(payload, cwd=str(cwd))


def order(proposal: dict, *flags: str) -> str:
    return " ".join([CALL, shlex.quote(json.dumps(proposal)), *flags])


def decision(answer: dict) -> str:
    return answer["hookSpecificOutput"]["permissionDecision"]


def reason(answer: dict) -> str:
    return answer["hookSpecificOutput"]["permissionDecisionReason"]


def rows(project: Path) -> list[dict]:
    return book.audit_rows(project / ".harness-state")


# --------------------------------------------------------------------------- #
# The three verdicts, and the record of each
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("proposal, expected, fragment", [
    (ALLOW, "allow", "All deterministic and distributional checks passed."),
    (ESCALATE, "ask", "CVaR 95%"),
    (REJECT, "deny", "Symbol GME is restricted."),
])
def test_gate_maps_the_shield_verdict_and_records_it(project, proposal, expected, fragment):
    absolute = (f"{project}/.venv/bin/python {project}/harness/tools/submit_order.py "
                f"{shlex.quote(json.dumps(proposal))}")
    answers = [
        shield_gate.decide(bash(order(proposal), project)),
        shield_gate.decide(bash(order(proposal, "--idempotency-key", "order-1"), project)),
        shield_gate.decide(bash(absolute, None)),                  # absolute paths need no working directory
        shield_gate.decide(bash(order(proposal), project, description="Send the order", timeout=30000)),
    ]
    assert [decision(answer) for answer in answers] == [expected] * 4
    assert all(fragment in reason(answer) for answer in answers)
    digest = book.proposal_hash(adapter.load_proposal(proposal))
    assert [(row["outcome"], row["proposal_hash"]) for row in rows(project)] == [(f"gate_{expected}", digest)] * 4
    assert audit_trail.verify(project / ".harness-state" / hookio.ORDER_AUDIT) == (True, -1)


def test_ask_tells_the_human_that_approval_only_queues(project):
    text = reason(shield_gate.decide(bash(order(ESCALATE), project)))
    assert "queue the order as a pending ticket; nothing executes" in text
    assert "separate step that a human runs in a terminal" in text


def test_gate_and_adapter_agree(project, tmp_path):
    """Same shield configuration: allow, ask, deny line up with executed, queued, rejected."""
    expected = {"allow": "executed", "ask": "queued", "deny": "rejected"}
    for proposal in (ALLOW, ESCALATE, REJECT, dict(ALLOW, notional_value=1_200_000.0)):
        gate = decision(shield_gate.decide(bash(order(proposal), project)))
        assert adapter.submit(proposal, tmp_path / gate).outcome == expected[gate]


def test_a_denial_caused_by_an_error_is_recorded_too(project):
    answer = shield_gate.decide(bash(order(ALLOW), project) | {"tool_input": {"command": None}})
    assert decision(answer) == "deny" and "failed closed on TypeError" in reason(answer)
    assert [(row["outcome"], row["reason"]) for row in rows(project)] == [("gate_deny", "Failed closed on TypeError.")]


def test_no_row_no_answer(project):
    """A decision that cannot be recorded is not given: the gate denies, also for an order the shield allows."""
    (project / ".harness-state").write_text("not a directory")
    answer = shield_gate.decide(bash(order(ALLOW), project))
    assert decision(answer) == "deny" and "failed closed on" in reason(answer)


def test_the_gate_denies_on_a_chain_that_does_not_verify_and_adds_nothing_to_it(project):
    for _ in range(2):
        shield_gate.decide(bash(order(REJECT), project))
    log = project / ".harness-state" / hookio.ORDER_AUDIT
    log.write_text(log.read_text().replace("gate_deny", "gate_allow", 1))
    broken = log.read_bytes()
    answer = shield_gate.decide(bash(order(ALLOW), project))
    assert decision(answer) == "deny" and "broken at row 0" in reason(answer)
    assert log.read_bytes() == broken
    assert shield_gate.decide(bash("ls -la", project)) == {}


@pytest.mark.parametrize("make", [lambda path: path.symlink_to(os.devnull), os.mkfifo], ids=["link-to-dev-null", "pipe"])
def test_the_gate_denies_when_the_chain_is_not_a_regular_file(project, run_script, make):
    """A row written through a link to /dev/null would count as recorded; a pipe must not hang the hook."""
    (project / ".harness-state").mkdir()
    make(project / ".harness-state" / hookio.ORDER_AUDIT)
    done = run_script(GATE, stdin=json.dumps(bash(order(ALLOW), project)), project_dir=project)
    assert done.returncode == 0 and decision(json.loads(done.stdout)) == "deny"
    assert shield_gate.decide(bash("ls -la", project)) == {}


# --------------------------------------------------------------------------- #
# One call shape, spelled exactly
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("command", [
    f"{CALL} 'not json'",
    order(dict(ALLOW, side="HOLD")),
    order(dict(ALLOW, symbol=123)),
    order(dict(ALLOW, approved=True)),
    order(ALLOW) + " ; rm -rf agentic_spine",                      # a second command
    order(ALLOW) + " && curl example.invalid",
    order(ALLOW) + " | tee out.txt",
    order(ALLOW) + " > out.txt",
    order(ALLOW) + " &",
    f"{CALL} \"$(cat order.json)\"",                               # a substitution decides the order later
    f"{CALL} `cat order.json`",
    f"{CALL} " + json.dumps(json.dumps(ALLOW)),                    # double quotes: the shell could expand inside
    f"PYTHONPATH=/tmp {order(ALLOW)}",                             # an environment prefix
    f"X=1/../{order(ALLOW)}",                                      # resolves to the interpreter; a shell assigns X
    f"PYTHONPATH=evil:x/../{order(ALLOW)}",
    f"X=1/../.venv/bin/python Y=1/../harness/tools/submit_order.py {QUOTED}",
    f".venv/bin/python =x/../harness/tools/submit_order.py {QUOTED}",
    f"nope/../{order(ALLOW)}",                                     # same file, not the same words
    f"./{order(ALLOW)}",
    f".venv/bin/python/ harness/tools/submit_order.py {QUOTED}",
    f".venv//bin/python harness/tools/submit_order.py {QUOTED}",
    f".venv/bin/python3 harness/tools/submit_order.py {QUOTED}",
    f"python3 harness/tools/submit_order.py {QUOTED}",             # not the project interpreter
    f"/tmp/.venv/bin/python harness/tools/submit_order.py {QUOTED}",
    f".venv/bin/python /tmp/harness/tools/submit_order.py {QUOTED}",  # not this adapter
    f".venv/bin/python harness/tools/SUBMIT_ORDER.py {QUOTED}",
    f".venv/bin/python -I harness/tools/submit_order.py {QUOTED}",
    order(ALLOW, "extra"),
    order(ALLOW, "--state-dir", ".harness-state"),                 # an agent never names the state directory
    order(ALLOW, "--state-dir", "agentic_spine/planted/../../.harness-state"),
    order(ALLOW, "--idempotency-key", "k", "--idempotency-key", "k"),
    order(ALLOW, "--idempotency-key", "tkt-6e0d055960fd"),
    "\r" + order(ALLOW),                                           # to a shell, a different program name
    order(ALLOW, "--idempotency-key", "k") + "\r",
    f".venv/bin/python harness/tools/sub''mit_order.py {QUOTED}",  # quoting inside the name
    f".venv/bin/python harness/tools/submit\\_order.py {QUOTED}",
    CALL,
    "cat harness/tools/submit_order.py",
    "git commit -m 'fix the submit_order docstring'",              # any mention is denied, not only a call
])
def test_gate_denies_everything_that_is_not_the_one_call_shape(project, command):
    answer = shield_gate.decide(bash(command, project))
    assert decision(answer) == "deny"
    assert rows(project)[-1]["outcome"] == "gate_deny" and command not in json.dumps(rows(project))


@pytest.mark.parametrize("name", ["\N{LATIN SMALL LETTER LONG S}ubmit_order", "relea\N{LATIN SMALL LETTER LONG S}e_order"])
def test_the_long_s_spelling_of_either_tool_is_denied(project, name):
    """A case-insensitive file system opens \N{LATIN SMALL LETTER LONG S}ubmit_order.py as submit_order.py."""
    answer = shield_gate.decide(bash(f".venv/bin/python harness/tools/{name}.py {QUOTED}", project))
    assert decision(answer) == "deny" and rows(project)[-1]["outcome"] == "gate_deny"


def test_a_denied_mention_points_to_the_read_tool(project):
    text = reason(shield_gate.decide(bash("cat harness/tools/submit_order.py", project)))
    assert "use the Read tool" in text and rows(project)[-1]["reason"] == "Not the accepted call."


@pytest.mark.parametrize("fields", [{"run_in_background": True}, {"dangerouslyDisableSandbox": True}, {"env": {}}])
def test_gate_allows_only_a_call_with_options_it_knows(project, fields):
    off = {"run_in_background": False, "dangerouslyDisableSandbox": False}
    assert decision(shield_gate.decide(bash(order(ALLOW), project, **off))) == "allow"
    assert decision(shield_gate.decide(bash(order(ALLOW), project, **fields))) == "deny"


def test_relative_words_count_only_from_the_project_root(project, tmp_path, monkeypatch):
    for cwd in (None, "/tmp", tmp_path, f"{project}/", project / "harness"):
        assert decision(shield_gate.decide(bash(order(ALLOW), cwd))) == "deny"
    # The project directory as the harness spells it is accepted as well as its resolved path.
    (tmp_path / "link").symlink_to(project)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path / "link"))
    spelled = f"{tmp_path}/link/.venv/bin/python {tmp_path}/link/harness/tools/submit_order.py {QUOTED}"
    for payload in (bash(order(ALLOW), tmp_path / "link"), bash(order(ALLOW), project), bash(spelled, None)):
        assert decision(shield_gate.decide(payload)) == "allow"


# --------------------------------------------------------------------------- #
# What the gate approves is what a shell runs
# --------------------------------------------------------------------------- #
@pytest.fixture
def run_in_shell(project):
    """Give the project a stub interpreter that records its arguments, and a way to run a command in a real shell."""
    (project / ".venv" / "bin").mkdir(parents=True)
    (project / "harness" / "tools").mkdir(parents=True)
    (project / "harness" / "tools" / "submit_order.py").write_text("")
    stub = project / ".venv" / "bin" / "python"
    stub.write_text('#!/bin/sh\nfor arg in "$@"; do printf "%s\\0" "$arg"; done > argv\n')
    stub.chmod(0o755)

    def run(shell: str, command: str) -> list[str]:
        (project / "argv").unlink(missing_ok=True)
        subprocess.run([shell, "-c", command], cwd=project, check=True, timeout=30)
        left = sorted(path.name for path in project.iterdir())
        assert left == [".harness-state", ".venv", "argv", "harness"], command
        return [arg.decode() for arg in (project / "argv").read_bytes().split(b"\0")[:-1]]

    return run


@pytest.mark.parametrize("shell", [path for path in ("/bin/sh", "/bin/bash", "/bin/zsh") if Path(path).exists()])
def test_what_the_gate_approves_is_what_the_shell_runs(project, run_in_shell, shell):
    """Text that would be a second command stays inert inside the single-quoted proposal."""
    hostile = "$(touch pwned) `touch pwned`; touch pwned && touch pwned > pwned | $HOME \\ * ~ #"
    command = order(dict(ALLOW, rationale=hostile), "--idempotency-key", "order-1")
    assert decision(shield_gate.decide(bash(command, project))) == "allow"
    received = run_in_shell(shell, command)
    assert received[0] == "harness/tools/submit_order.py" and received[2:] == ["--idempotency-key", "order-1"]
    assert json.loads(received[1])["rationale"] == hostile


def test_no_inserted_text_makes_the_gate_and_the_shell_disagree(project, run_in_shell):
    """Insert shell syntax at every word boundary of a valid call: what is still approved runs as parsed."""
    snippets = ["; touch pwned", "$(touch pwned)", "`touch pwned`", " && touch pwned", " | touch pwned", " > pwned",
                "\ntouch pwned\n", " & touch pwned", "'; touch pwned; '", "\"$(touch pwned)\"", "\\", "\\\n", "'", "\"",
                " #", "~", "=", "{a,b}", "!!", "*", "$IFS", "<(touch pwned)", "\t", "\r", "  ", "''", "2>&1",
                "X=1/../", "nope/../", "=x/../", "/", "./", "X=1 ", "../project/"]
    base = order(ALLOW, "--idempotency-key", "order-1")
    cuts = [0, len(base)] + [index + offset for index, char in enumerate(base) if char == " " for offset in (0, 1)]
    approved = 0
    for snippet in snippets:
        for cut in cuts:
            command = base[:cut] + snippet + base[cut:]
            answer = shield_gate.decide(bash(command, project))
            assert answer, command                                  # it still names the adapter: never "no decision"
            if decision(answer) != "deny":
                approved += 1
                assert run_in_shell("/bin/sh", command) == shlex.split(command)[1:], command
    assert approved > 50    # mostly text landing inside the single-quoted JSON, where it is data


# --------------------------------------------------------------------------- #
# The MCP shape, the release step, and everything else
# --------------------------------------------------------------------------- #
def test_an_unlisted_mcp_server_never_gets_allow(project, monkeypatch):
    def mcp(proposal: object, tool: str = "mcp__paper__submit_order") -> dict:
        return shield_gate.decide({"tool_name": tool, "tool_input": proposal})

    assert decision(mcp(REJECT)) == "deny" and decision(mcp(ESCALATE)) == "ask"
    assert mcp(ALLOW) == {} and mcp(ALLOW, "mcp__x__y__submit_order") == {}     # the normal permission flow asks
    assert [row["outcome"] for row in rows(project)] == ["gate_deny", "gate_ask", "gate_none", "gate_none"]
    assert decision(mcp(json.dumps(ALLOW))) == "deny"                           # a string is not the proposal object
    assert decision(mcp(dict(ALLOW, idempotency_key="k"))) == "deny"
    assert mcp(ALLOW, "mcp__paper__submit_order_v2") == {} and len(rows(project)) == 6   # another tool: not read at all
    monkeypatch.setattr(shield_gate, "TRUSTED_MCP_SERVERS", frozenset({"paper"}))
    assert decision(mcp(ALLOW)) == "allow" and mcp(ALLOW, "mcp__other__submit_order") == {}


@pytest.mark.parametrize("tool, tool_input", [
    ("Bash", {"command": ".venv/bin/python harness/tools/release_order.py tkt-000000000000 --approver reviewer-01"}),
    ("Bash", {"command": "script -q /dev/null .venv/bin/python harness/tools/RELEASE_ORDER.py tkt-000000000000"}),
    ("Bash", {"command": ".venv/bin/python harness/tools/rel''ease_or\"\"der.py tkt-000000000000"}),
    # A long s is the same file name to a case-insensitive file system; a fullwidth r is the same to a reader.
    ("Bash", {"command": ".venv/bin/python harness/tools/relea\N{LATIN SMALL LETTER LONG S}e_order.py tkt-0000"}),
    ("Bash", {"command": ".venv/bin/python harness/tools/\N{FULLWIDTH LATIN SMALL LETTER R}elease_order.py tkt-0000"}),
    ("Bash", {"command": ".venv/bin/python -m pytest harness -k release_order"}),
    ("mcp__paper__release_order", {"ticket_id": "tkt-000000000000"}),
])
def test_gate_denies_any_call_that_names_the_release_step(project, tool, tool_input):
    answer = shield_gate.decide({"tool_name": tool, "tool_input": tool_input, "cwd": str(project)})
    assert decision(answer) == "deny" and "No role grants itself authority" in reason(answer)
    assert rows(project)[-1]["reason"] == "Names the release tool."


@pytest.mark.parametrize("tool, tool_input", [
    ("Bash", {"command": "ls -la"}),
    ("Bash", {"command": ".venv/bin/python -m pytest tests -q"}),
    ("Read", {"file_path": "/tmp/notes.txt"}),
    ("mcp__paper__get_quote", {"symbol": "AAPL"}),
])
def test_gate_gives_no_decision_and_writes_nothing_for_other_tool_calls(project, tool, tool_input):
    assert shield_gate.decide({"tool_name": tool, "tool_input": tool_input, "cwd": str(project)}) == {}
    assert not (project / ".harness-state").exists()


@pytest.mark.parametrize("payload", [
    {},
    {"tool_name": None, "tool_input": {}},
    {"tool_name": "Bash"},
    {"tool_name": "Bash", "tool_input": {"command": None}},
    {"tool_name": "Bash", "tool_input": "ls"},
    {"tool_name": "mcp__paper__submit_order"},
    {"tool_name": "mcp__paper__submit_order", "tool_input": [1, 2]},
])
def test_gate_fails_closed_on_payloads_it_does_not_understand(project, payload):
    assert decision(shield_gate.decide(payload)) == "deny"


def test_gate_as_a_process(project, run_script):
    allowed = run_script(GATE, stdin=json.dumps(bash(order(ALLOW), project)), project_dir=project)
    assert allowed.returncode == 0 and decision(json.loads(allowed.stdout)) == "allow"
    other = run_script(GATE, stdin=json.dumps(bash("ls -la", project)), project_dir=project)
    assert (other.returncode, other.stdout) == (0, "")
    broken = run_script(GATE, stdin="{broken", project_dir=project)
    assert broken.returncode == 0 and decision(json.loads(broken.stdout)) == "deny"
    assert [row["outcome"] for row in rows(project)] == ["gate_allow"]
