"""The README is checked against the code: its example output is real and its lists are the code's lists."""
from __future__ import annotations

import json
import re
import shlex
from pathlib import Path

from harness.hooks import done_gate, protect_core, shield_gate
from harness.tools import release_order, submit_order as adapter

REPO = Path(__file__).resolve().parents[2]
README = (REPO / "harness" / "README.md").read_text(encoding="utf-8")
SETTINGS = json.loads((REPO / "harness" / "settings.example.json").read_text())


def test_readme_quotes_real_output(tmp_path, monkeypatch):
    """The "Try it" commands produce the lines printed under them (decisions and ids, not risk digits)."""
    commands = [shlex.split(line) for line in README.splitlines()
                if line.startswith(".venv/bin/python harness/tools/submit_order.py ")]
    executed, queued, rejected = (adapter.submit(argv[2], tmp_path) for argv in commands)
    assert json.dumps(executed.fill, sort_keys=True) in README
    assert queued.code == adapter.EXIT_ESCALATED and f"Queued as ticket {queued.ticket_id}." in README
    assert f"REJECTED, not executed: {rejected.reason}" in README
    assert f".venv/bin/python harness/tools/release_order.py {queued.ticket_id} --approver reviewer-01" in README
    refused = release_order.release(queued.ticket_id, "reviewer-01", tmp_path)      # no terminal under pytest
    assert f"REFUSED, not executed: {refused.reason}" in README
    shown = []

    def type_it_back(prompt: str) -> str:
        shown.append(prompt)
        return queued.ticket_id

    monkeypatch.setattr(release_order, "interactive_terminal", lambda: True)
    monkeypatch.setattr(release_order, "typed_ticket", type_it_back)
    released = release_order.release(queued.ticket_id, "reviewer-01", tmp_path)
    question, fields, confirm = shown[0].split("\n")
    assert question.split("$")[0] in README and fields in README and confirm + queued.ticket_id in README
    assert json.dumps(released.fill, sort_keys=True) in README


def test_readme_states_the_exit_codes_and_the_versions_the_code_uses():
    codes = (adapter.EXIT_EXECUTED, adapter.EXIT_ESCALATED, adapter.EXIT_REJECTED, adapter.EXIT_INVALID,
             adapter.EXIT_REFUSED)
    sentence = ("Exit code {} means a fill is printed (booked now, or the earlier fill of a duplicate), "
                "{} escalated and queued, {} rejected, {} not a valid call or proposal, {} refused")
    assert sentence.format(*codes) in README
    for label, code in (("allow", adapter.EXIT_EXECUTED), ("escalate", adapter.EXIT_ESCALATED),
                        ("reject", adapter.EXIT_REJECTED)):
        assert any(label in line and line.rstrip().endswith(f"exit {code}") for line in README.splitlines())
    assert '`"onFailure": "block"` (Claude Code v2.1.295 or later)' in README
    assert "Claude Code 2.1.332 on 1 December 2026" in README
    floors = dict(re.findall(r"^(numpy|pandas|scipy|pydantic)>=([\d.]+)", (REPO / "requirements.txt").read_text(),
                             flags=re.MULTILINE))
    assert (f"Python 3.9 with numpy {floors['numpy']}, pandas {floors['pandas']}, scipy {floors['scipy']} and "
            f"pydantic {floors['pydantic']}, the oldest versions `requirements.txt` allows") in README


def test_readme_names_every_hook_and_skill_and_stays_short():
    assert len(README.splitlines()) <= 150
    for path in (REPO / "harness" / "skills").iterdir():
        assert f"**`{path.name}`**" in README
    for event, groups in SETTINGS["hooks"].items():
        for group in groups:
            (hook,) = group["hooks"]
            script = hook["command"].split(" ")[2].rsplit("/", 1)[-1]
            matcher = f"matcher `{group['matcher']}`" if "matcher" in group else "no matcher"
            assert f"**`{script}`**: {event}, {matcher}, timeout {hook['timeout']} s" in README


def test_readme_lists_what_the_guard_and_the_gates_actually_check():
    for name in protect_core.GUARDED:
        assert f"`{name}`" in README or f"`{name}/`" in README, name
    for word in (*protect_core.WRITE_COMMANDS, *protect_core.GIT_REWRITES, *protect_core.ROOT_SUFFIXES):
        assert word in README, word
    text = " ".join(README.split())
    listed = re.findall(r"`([^`]+)`", text.split("it knows to write: ", 1)[1].split(" when a word", 1)[0])
    flagged = {"sed -i", "sort -o", "find -delete"}            # recognised in `writes` by a flag, not by name alone
    assert set(listed) == protect_core.WRITE_COMMANDS | flagged    # both ways: no promise the code does not keep
    git = re.findall(r"`([^`]+)`", text.split("and always for ", 1)[1].split(", the Makefile", 1)[0])
    assert {word.replace("git ", "", 1) for word in git} == protect_core.GIT_REWRITES
    assert shield_gate.TRUSTED_MCP_SERVERS == frozenset() and "`TRUSTED_MCP_SERVERS` (empty)" in README
    assert f"`{shield_gate.INTERPRETER} {shield_gate.ADAPTER}`" in README
    assert f"`{done_gate.MANIFEST}`" in README and "`data/*.csv` is not listed" in README
    assert "> **Read this before you copy anything.** These hooks are not a security boundary." in README
    assert README.index("not a security boundary") < README.index("| In the book |")


def test_readme_carries_the_statements_a_reader_must_not_miss():
    for statement in (
        '"No specialist role can grant itself execution authority" (Chapter 1)',
        "is a naming rule plus a terminal check and a typed confirmation, and nothing more",
        "**The Stop and PostToolUse hooks do not.**",
        "Only `deny` is documented to hold in every permission mode",
        "a mod can approve a call that a PreToolUse hook blocked",
        "a rewritten data file with a rewritten manifest line passes",
        "re-hashed from any row onward",
        "hold inside one directory only",
        "the hooks then police the main checkout and not the tree being edited",
        "The automated tests are offline.",
        # Provenance of the live observations: they hold for the earlier revision only.
        "the revision that preceded the current one was run once",
        "Observed on that revision and version:",
        "Not checked live: everything the current revision changed after that run",
        "only the hooks and the skill scripts run isolated",
        "A hard link made earlier to a file inside a guarded directory is a name the guard does not recognise.",
    ):
        assert statement in README, statement
