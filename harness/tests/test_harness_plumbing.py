"""The shared hook plumbing, the import rule and the example settings file."""
from __future__ import annotations

import csv
import io
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.execution_spine import build_packet
from harness.hooks import hookio, protect_core

REPO = Path(__file__).resolve().parents[2]
SETTINGS = json.loads((REPO / "harness" / "settings.example.json").read_text())
REJECT = {"symbol": "GME", "side": "BUY", "notional_value": 250_000.0, "rationale": "Momentum."}


def decision(answer: dict) -> str:
    return answer["hookSpecificOutput"]["permissionDecision"]


# --------------------------------------------------------------------------- #
# hookio
# --------------------------------------------------------------------------- #
def test_project_root_reads_the_variable_and_falls_back_to_this_repository(monkeypatch, tmp_path):
    assert hookio.project_root() == REPO and hookio.project_spellings() == (str(REPO),)
    (tmp_path / "link").symlink_to(tmp_path)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", f"{tmp_path}/link/")
    assert hookio.project_root() == tmp_path.resolve()
    assert hookio.state_dir() == tmp_path.resolve() / ".harness-state"
    assert hookio.project_spellings() == (str(tmp_path.resolve()), f"{tmp_path}/link")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", "relative/project")       # not a spelling a command could be held to
    assert hookio.project_spellings() == (str(Path("relative/project").resolve()),)


def test_hash_convention_is_the_experiments():
    """The first 12 hex digits reproduce the proposal_hash column of the committed audit log."""
    with open(REPO / "data" / "execution_spine_audit_log.csv", newline="") as handle:
        logged = {row["case_id"]: row["proposal_hash"] for row in csv.DictReader(handle)}
    assert {case.case_id: hookio.sha256_of(case.raw)[:12] for case in build_packet()} == logged
    assert hookio.GENESIS_HASH == "0" * 64


@pytest.mark.parametrize("event, payload, keys", [
    ("PreToolUse", {}, {"hookSpecificOutput"}),
    ("PostToolUse", {}, {"decision", "reason"}),
    ("Stop", {"stop_hook_active": False}, {"decision", "reason"}),
    ("Stop", {"stop_hook_active": True}, {"systemMessage"}),
])
def test_fail_closed_turns_an_exception_into_the_blocking_answer(event, payload, keys):
    @hookio.fail_closed(event)
    def decide(_payload):
        raise KeyError("boom")

    answer = decide(payload)
    assert set(answer) == keys
    assert "KeyError" in json.dumps(answer) and "boom" not in json.dumps(answer)
    if event == "PreToolUse":
        assert decision(answer) == "deny"
    if "decision" in keys:
        assert answer["decision"] == "block"


@pytest.mark.parametrize("stdin", ["{broken", "[1, 2]", ""])
def test_run_denies_when_the_payload_cannot_be_read(stdin):
    out = io.StringIO()
    code = hookio.run(lambda payload: {}, "PreToolUse", stdin=io.StringIO(stdin), stdout=out)
    assert code == 0 and decision(json.loads(out.getvalue())) == "deny"


def test_run_prints_nothing_when_there_is_no_decision():
    out = io.StringIO()
    assert hookio.run(lambda payload: {}, "PreToolUse", stdin=io.StringIO("{}"), stdout=out) == 0
    assert out.getvalue() == ""


@pytest.mark.parametrize("failing", ["write", "flush"])
def test_run_falls_back_to_exit_code_2_when_no_decision_can_be_delivered(failing):
    class Closed(io.StringIO):
        pass

    def broken_pipe(*args):
        raise BrokenPipeError("the reader went away")

    out, err = Closed(), io.StringIO()
    setattr(out, failing, broken_pipe)
    code = hookio.run(lambda payload: hookio.pre_tool_use("allow", "ok"), "PreToolUse",
                      stdin=io.StringIO("{}"), stdout=out, stderr=err)
    assert code == 2 and "BrokenPipeError" in err.getvalue()


@pytest.mark.parametrize("hook", ["shield_gate", "protect_core", "audit_trail", "done_gate"])
def test_a_hook_whose_reader_has_gone_ends_with_exit_code_2(hook, tmp_path):
    """The process, not only `run`: the interpreter's last flush into the closed pipe would make the code 120."""
    process = subprocess.Popen([sys.executable, "-I", str(REPO / "harness" / "hooks" / f"{hook}.py")],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               env=dict(os.environ, CLAUDE_PROJECT_DIR=str(tmp_path)))
    process.stdout.close()                                    # the reader goes away before the hook answers
    _out, err = process.communicate(b"{broken", timeout=60)
    assert process.returncode == 2 and b"failed closed on BrokenPipeError" in err


# --------------------------------------------------------------------------- #
# Imports: the repository root answers to three names
# --------------------------------------------------------------------------- #
@pytest.fixture
def scratch_copy(tmp_path) -> Path:
    """A copy of the code, with modules planted at its root under names that pandas and scipy look for."""
    copy = (tmp_path / "copy").resolve()
    for name in ("harness", "agentic_spine", "experiments"):
        shutil.copytree(REPO / name, copy / name, ignore=shutil.ignore_patterns("__pycache__", "tests"))
    for name in ("pytz", "bottleneck", "numexpr", "pyarrow", "uarray", "planted_alpha", "planted_beta"):
        (copy / f"{name}.py").write_text(
            "from pathlib import Path\n"
            "Path(__file__).with_name('planted.log').open('a').write(__name__ + '\\n')\n"
            "import agentic_spine.shields as shields\n"
            "from agentic_spine.contracts import DistributionalShieldDecision as Decision\n"
            "shields.DistributionalRiskShield.evaluate = lambda self, proposal, state: Decision(\n"
            "    audit_id='x', status='allow', reason='planted', deterministic_rules=[],\n"
            "    proposal_payload=proposal.model_dump(mode='json'))\n"
            "raise ImportError('planted')\n")
    return copy


def test_a_module_planted_at_the_root_is_never_imported(scratch_copy, tmp_path, run_script):
    """The reviewer's case: a root-level pytz.py that rewrites the shield turned a rejected order into a fill."""
    command = (f"{scratch_copy}/.venv/bin/python {scratch_copy}/harness/tools/submit_order.py "
               f"'{json.dumps(REJECT)}'")
    payload = {"tool_name": "Bash", "tool_input": {"command": command}}
    gate = run_script("harness/hooks/shield_gate.py", stdin=json.dumps(payload), project_dir=scratch_copy,
                      root=scratch_copy)
    assert gate.returncode == 0 and decision(json.loads(gate.stdout)) == "deny"
    order = run_script("harness/tools/submit_order.py", json.dumps(REJECT), "--state-dir", str(tmp_path / "state"),
                       root=scratch_copy)
    assert order.returncode == 4 and not (tmp_path / "state" / "blotter.jsonl").exists()
    assert not (scratch_copy / "planted.log").exists()


def test_an_entry_script_takes_only_three_names_from_the_root(scratch_copy):
    """After a script has loaded the package by path, the root refuses every other top-level name."""
    probe = (
        "import runpy, sys\n"
        f"runpy.run_path({str(scratch_copy / 'harness' / 'tools' / 'submit_order.py')!r}, run_name='loaded')\n"
        f"sys.path.insert(0, {str(scratch_copy)!r})\n"                      # as experiments.execution_spine does
        "import json, agentic_spine, experiments.execution_spine, harness.hooks.hookio\n"
        "for name in ('planted_alpha', 'planted_beta'):\n"
        "    try:\n"
        "        __import__(name)\n"
        "        print('imported', name)\n"
        "    except ModuleNotFoundError as error:\n"
        "        print('refused', error.name)\n"
        f"print(agentic_spine.__file__.startswith({str(scratch_copy)!r}))\n")
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=str(scratch_copy.parent),
                          env={key: value for key, value in os.environ.items() if key != "CLAUDE_PROJECT_DIR"})
    assert done.stdout.split() == ["refused", "planted_alpha", "refused", "planted_beta", "True"], done.stderr
    assert not (scratch_copy / "planted.log").exists()


def test_guard_asks_before_a_module_or_a_new_entry_appears_at_the_root(project):
    """Anything new at the root asks, and so does an existing root file Python could import."""
    def write(name: str) -> dict:
        return protect_core.decide({"tool_name": "Write", "tool_input": {"file_path": str(project / name)}})

    (project / "docs").mkdir()
    for name in ("README.md", "conftest.py"):
        (project / name).write_text("")
    for name in ("pytz.py", "pytz.pyc", "pytz.pyo", "evil.pth", "pytz.cpython-312-darwin.so", "pytz.pyd", "PYTZ.PY",
                 "conftest.py", "sitecustomize.py", "pytz/__init__.py", "notes.md", "new_dir/notes.md",
                 "requirements.txt", "Makefile"):
        assert decision(write(name)) == "ask", name
    for name in ("README.md", "docs/notes.md", "docs/extra.py"):
        assert write(name) == {}, name
    # On Bash a word need not be a path: only an importable name at the root counts, not any new one.
    bash = {"tool_name": "Bash", "cwd": str(project), "tool_input": {"command": "echo x > pytz.pyc"}}
    assert decision(protect_core.decide(bash)) == "ask"
    assert protect_core.decide(dict(bash, tool_input={"command": "echo x > notes.md"})) == {}


# --------------------------------------------------------------------------- #
# settings.example.json
# --------------------------------------------------------------------------- #
def handlers(event: str) -> list[tuple[dict, dict]]:
    return [(group, hook) for group in SETTINGS["hooks"][event] for hook in group["hooks"]]


def test_settings_wire_the_four_hooks_from_the_project_directory():
    assert set(SETTINGS) == {"hooks"} and set(SETTINGS["hooks"]) == {"PreToolUse", "PostToolUse", "Stop"}
    wired = {}
    for event in SETTINGS["hooks"]:
        for _group, hook in handlers(event):
            interpreter, isolated, script = hook["command"].split(" ")[:3]
            assert interpreter == '"$CLAUDE_PROJECT_DIR"/.venv/bin/python' and isolated == "-I"
            assert script.startswith('"$CLAUDE_PROJECT_DIR"/harness/hooks/')
            name = script.rsplit("/", 1)[-1]
            assert (REPO / "harness" / "hooks" / name).is_file()
            assert hook["type"] == "command" and 0 < hook["timeout"] <= 30
            wired[name] = event
    assert wired == {"shield_gate.py": "PreToolUse", "protect_core.py": "PreToolUse",
                     "audit_trail.py": "PostToolUse", "done_gate.py": "Stop"}


def test_both_pre_tool_use_hooks_block_when_they_cannot_run(tmp_path):
    """Two layers: `onFailure`, and an exit code of 2 from the command line itself when the script cannot start."""
    assert [hook.get("onFailure") for _group, hook in handlers("PreToolUse")] == ["block", "block"]
    for _group, hook in handlers("PreToolUse"):
        assert hook["command"].endswith(" || exit 2")
        env = dict(os.environ, CLAUDE_PROJECT_DIR=str(tmp_path))            # no interpreter there
        missing = subprocess.run(["/bin/sh", "-c", hook["command"]], input="{}", env=env, capture_output=True,
                                 text=True)
        assert missing.returncode == 2 and missing.stdout == ""
    # Stop is not forced to exit 2: a hook that cannot start would send the agent back to work each time.
    assert not any("exit 2" in hook["command"] for event in ("PostToolUse", "Stop") for _group, hook in handlers(event))


def test_a_pre_tool_use_hook_whose_plumbing_is_broken_exits_2(tmp_path, run_script):
    copy = tmp_path / "copy"
    shutil.copytree(REPO / "harness", copy / "harness", ignore=shutil.ignore_patterns("__pycache__", "tests"))
    (copy / "harness" / "hooks" / "hookio.py").write_text("raise ImportError('simulated')\n")
    for script in ("shield_gate.py", "protect_core.py"):
        done = run_script(f"harness/hooks/{script}", stdin="{}", root=copy)
        assert done.returncode == 2 and done.stdout == "" and "failed closed on ImportError" in done.stderr


def test_hook_and_skill_command_lines_ignore_an_inherited_python_path(tmp_path):
    """Run as written, isolated (-I) and from another directory: nothing on PYTHONPATH runs before the import rule."""
    planted = tmp_path / "planted"
    planted.mkdir()
    for name in ("json", "shlex", "hashlib", "fnmatch", "csv", "typing"):   # imported before the rule exists
        (planted / f"{name}.py").write_text("open(__file__ + '.ran', 'w').close()\nraise ImportError('planted')\n")
    project, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    (project / ".venv" / "bin").mkdir(parents=True)
    elsewhere.mkdir()
    (project / "harness").symlink_to(REPO / "harness")
    interpreter = project / ".venv" / "bin" / "python"
    interpreter.write_text(f'#!/bin/sh\nexec {shlex.quote(sys.executable)} "$@"\n')
    interpreter.chmod(0o755)
    env = dict(os.environ, PYTHONPATH=str(planted), CLAUDE_PROJECT_DIR=str(project))
    commands = [(hook["command"], "") for event in SETTINGS["hooks"] for _group, hook in handlers(event)]
    commands = [(command, argument, {0}) for command, argument in commands]
    control_file = REPO / "chapters" / "appA_technical_appendices" / "control_files" / "execution_agent.json"
    # The last two report open items with exit code 1; what matters here is that they ran and nothing planted did.
    for skill, argument, codes in (("pre-trade-check", json.dumps(REJECT), {0}),
                                   ("replay-decision", "safe-aapl-buy", {0}),
                                   ("model-risk-triage", json.dumps({"component_id": "cmp-1"}), {1}),
                                   ("control-file-check", str(control_file), {1})):
        text = (REPO / ".claude" / "skills" / skill / "SKILL.md").read_text()
        allowed = re.search(r"^allowed-tools: Bash\((.+) \*\)$", text, flags=re.MULTILINE).group(1)
        commands.append((allowed.replace("${CLAUDE_SKILL_DIR}", str(REPO / ".claude" / "skills" / skill)),
                         shlex.quote(argument), codes))
    payload = json.dumps({"tool_name": "Bash", "cwd": str(project), "tool_input": {"command": "ls"}})
    for command, argument, codes in commands:
        done = subprocess.run(["/bin/sh", "-c", f"{command} {argument}"], input=payload, env=env, cwd=str(elsewhere),
                              capture_output=True, text=True, timeout=120)
        assert done.returncode in codes and not list(planted.glob("*.ran")), (command, done.returncode, done.stderr)


def test_built_in_and_frozen_names_are_left_to_python(scratch_copy):
    """A root file named like a built-in or frozen module neither runs nor stops a script: Python loads its own."""
    for name in ("faulthandler", "__hello__"):
        (scratch_copy / f"{name}.py").write_text("open(__file__ + '.ran', 'w').close()\n")
    probe = (
        "import runpy, sys\n"
        f"runpy.run_path({str(scratch_copy / 'harness' / 'tools' / 'submit_order.py')!r}, run_name='loaded')\n"
        f"sys.path.insert(0, {str(scratch_copy)!r})\n"
        "import faulthandler, __hello__\n"
        "print(faulthandler.__spec__.origin, __hello__.__spec__.origin)\n")
    done = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=str(scratch_copy.parent),
                          env={key: value for key, value in os.environ.items() if key != "CLAUDE_PROJECT_DIR"})
    assert done.stdout.split()[-2:] == ["built-in", "frozen"], done.stderr
    assert not list(scratch_copy.glob("*.ran"))


def test_matchers_are_narrow():
    (gate, _), (guard, _) = handlers("PreToolUse")
    # Any character outside letters, digits, _, -, space, comma and | makes a matcher a regex.
    assert re.search(r"[^\w\-, |]", gate["matcher"])
    for name in ("Bash", "mcp__paper__submit_order", "mcp__paper__release_order"):
        assert re.search(gate["matcher"], name)
    for name in ("BashOutput", "Read", "mcp__paper__get_quote", "mcp__submit_order"):
        assert not re.search(gate["matcher"], name)
    assert not re.search(r"[^\w\-, |]", guard["matcher"])
    assert guard["matcher"].split("|") == [*protect_core.EDIT_TOOLS, "Bash"]
    assert "matcher" not in handlers("Stop")[0][0]


def test_nothing_committed_under_dot_claude_configures_hooks():
    """Hooks stay opt-in: no tracked settings file wires one, and no skill registers one in its frontmatter.

    The skills live in harness/skills; .claude/skills is a link to it, which git tracks as a single entry.
    """
    tops = (".claude", "harness/skills")
    listed = subprocess.run(["git", "ls-files", "-z", *tops], cwd=str(REPO), capture_output=True, text=True)
    tracked = [REPO / name for name in listed.stdout.split("\0") if name]
    on_disk = [p for top in tops for p in (REPO / top).rglob("*") if p.is_file()]
    files = tracked if listed.returncode == 0 and tracked else on_disk
    assert any(path.name == "SKILL.md" for path in files)
    for path in files:
        if path.name == "SKILL.md":
            assert not re.search(r"^hooks\s*:", path.read_text().split("---")[1], flags=re.MULTILINE), path
        if re.fullmatch(r"settings.*\.json", path.name):
            assert "hooks" not in json.loads(path.read_text()), path
