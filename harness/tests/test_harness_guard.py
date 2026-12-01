"""The core guard: file edits by path, shell commands by a short list of known writes.

Payloads are constructed here from the documented shapes; no harness runs.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pytest

from harness.hooks import protect_core

REPO = Path(__file__).resolve().parents[2]


def edit(path: object, tool: str = "Edit", cwd: object = None) -> dict:
    payload = {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": {"file_path": str(path)}}
    return payload if cwd is None else dict(payload, cwd=str(cwd))


def bash(command: str, cwd: object = REPO) -> dict:
    return {"hook_event_name": "PreToolUse", "tool_name": "Bash", "cwd": str(cwd), "tool_input": {"command": command}}


def decision(answer: dict) -> str:
    return answer["hookSpecificOutput"]["permissionDecision"]


# --------------------------------------------------------------------------- #
# File-editing tools
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("relative", [
    "agentic_spine/shields.py", "experiments/execution_spine.py", "data/execution_spine_audit_log.csv",
    "tests/test_execution_spine.py", "requirements.lock", "requirements.txt", "Makefile", "conftest.py",
    "harness/hooks/shield_gate.py", "harness/tools/submit_order.py", "harness/__init__.py", ".claude/settings.json",
    ".claude/skills/pre-trade-check/SKILL.md", "harness/skills/pre-trade-check/SKILL.md", ".harness-state/blotter.jsonl", "data/new_file.csv",
    ".venv/lib/python3.12/site-packages/sitecustomize.py", ".git/hooks/pre-commit", ".git/config",
])
def test_edit_inside_the_guarded_set_asks(relative):
    for tool in protect_core.EDIT_TOOLS:
        assert decision(protect_core.decide(edit(REPO / relative, tool))) == "ask"


def test_every_path_field_is_read(tmp_path):
    outside, inside = str(tmp_path / "x.ipynb"), str(REPO / "data" / "x.ipynb")
    assert protect_core.decide({"tool_name": "NotebookEdit", "tool_input": {"notebook_path": outside}}) == {}
    for tool_input in ({"notebook_path": inside}, {"notebook_path": inside, "file_path": outside},
                       {"notebook_path": outside, "file_path": inside}):
        assert decision(protect_core.decide({"tool_name": "NotebookEdit", "tool_input": tool_input})) == "ask"


def test_dot_dot_links_and_letter_case_do_not_slip_through(tmp_path):
    assert decision(protect_core.decide(edit(REPO / "docs" / ".." / "agentic_spine" / "shields.py"))) == "ask"
    assert decision(protect_core.decide(edit("docs/../agentic_spine/shields.py", cwd=REPO))) == "ask"
    assert decision(protect_core.decide(edit(str(REPO / "AGENTIC_SPINE" / "shields.py")))) == "ask"
    assert decision(protect_core.decide(edit(str(REPO / ".venv" / ".." / "agentic_spine" / "shields.py")))) == "ask"
    (tmp_path / "link").symlink_to(REPO / "agentic_spine")      # guarded physically, not as text
    assert decision(protect_core.decide(edit(tmp_path / "link" / "shields.py"))) == "ask"


def test_a_path_is_guarded_as_text_and_as_the_file_system_sees_it(project, tmp_path):
    """`link/..` means the parent of the link to a tool that tidies the text, and of its target to the kernel."""
    (tmp_path / "elsewhere").mkdir()
    (project / "link").symlink_to(tmp_path / "elsewhere")
    assert decision(protect_core.decide(edit(f"{project}/link/../agentic_spine/shields.py"))) == "ask"
    assert decision(protect_core.decide(edit(f"{project}/link/../pytz.py"))) == "ask"
    assert protect_core.decide(edit(f"{project}/link/notes.txt")) == {}


def test_another_spelling_of_the_project_directory_is_guarded(project, tmp_path):
    """Neither the text nor the resolved path of this alias is under the root; the directories on its way are."""
    (project / "agentic_spine").mkdir()
    (project / "agentic_spine" / "shields.py").write_text("")
    (project / "docs").mkdir()
    (tmp_path / "outside" / "bin").mkdir(parents=True)
    (tmp_path / "outside" / "bin" / "python").write_text("")
    (project / ".venv").symlink_to(tmp_path / "outside")
    (tmp_path / "alias").symlink_to(project)
    via = f"{tmp_path}/alias/.venv/bin/python/../../.."          # the project root, spelled another way
    for target in ("agentic_spine/shields.py", "pytz.py", "notes.md"):
        forms = protect_core._forms(None, f"{via}/{target}")
        assert not any(form == project or project in form.parents for form in forms)
        assert decision(protect_core.decide(edit(f"{via}/{target}"))) == "ask", target
    assert decision(protect_core.decide(bash(f"rm -rf {via}/agentic_spine", cwd=tmp_path))) == "ask"
    assert protect_core.decide(edit(f"{via}/docs/notes.md")) == {}


@pytest.mark.skipif(not Path("/System/Volumes/Data").is_dir(), reason="macOS data volume only")
def test_the_macos_data_volume_spelling_is_guarded(project):
    """On macOS every file is also reachable under /System/Volumes/Data, with no link and no `..` on the way."""
    data = Path(f"/System/Volumes/Data{project}")
    if not data.is_dir():
        pytest.skip("the project is not on the data volume")
    (project / "agentic_spine").mkdir()
    assert decision(protect_core.decide(edit(data / "agentic_spine" / "shields.py"))) == "ask"
    assert decision(protect_core.decide(bash(f"echo x > {data}/agentic_spine/shields.py", cwd=project))) == "ask"


def test_known_limit_a_hard_link_to_a_guarded_file_is_not_recognised(project, tmp_path):
    """Pinned so that the README's statement stays true: identity is checked for directories on the way."""
    (project / "agentic_spine").mkdir()
    (project / "agentic_spine" / "shields.py").write_text("")
    os.link(project / "agentic_spine" / "shields.py", tmp_path / "shields.py")
    assert protect_core.decide(edit(tmp_path / "shields.py")) == {}


def test_a_root_declared_through_a_link_and_a_linked_guarded_entry_are_guarded(project, tmp_path, monkeypatch):
    (tmp_path / "declared").symlink_to(project)
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path / "declared"))
    assert decision(protect_core.decide(edit(f"{tmp_path}/declared/agentic_spine/shields.py"))) == "ask"
    (tmp_path / "venv-target" / "bin").mkdir(parents=True)
    (project / ".venv").symlink_to(tmp_path / "venv-target")      # a linked .venv, as in a git worktree
    assert decision(protect_core.decide(edit(tmp_path / "venv-target" / "bin" / "activate"))) == "ask"
    assert decision(protect_core.decide(bash(f"rm -rf {tmp_path}/venv-target", cwd=tmp_path))) == "ask"
    # Only the declared spelling sees this word: it resolves outside the root and its entry does not exist yet.
    word = f"{tmp_path}/declared/.venv/bin/../../.harness-state/order_audit.jsonl"
    assert decision(protect_core.decide(bash(f"rm {word}", cwd=tmp_path))) == "ask"


def test_a_guarded_link_whose_target_does_not_exist_yet_is_guarded(project, tmp_path):
    """Whoever creates the target of a dangling .venv link chooses the interpreter the hooks run."""
    (project / ".venv").symlink_to(tmp_path / "not-yet")
    assert decision(protect_core.decide(edit(tmp_path / "not-yet" / "bin" / "python"))) == "ask"


@pytest.mark.parametrize("path, cwd", [
    ("notes/x.txt", None),               # relative, and the payload has no cwd
    (" /tmp/notes.txt", "/tmp"),         # padded: the tool may trim it, or not
    ("/tmp/notes.txt ", "/tmp"),
    ("~/notes.txt", "/tmp"),             # the hook does not know whose home that is
    ("", "/tmp"),
    (None, "/tmp"),
    (7, "/tmp"),
    ("notes/x.txt", 7),
])
def test_a_path_that_cannot_be_resolved_counts_as_guarded(path, cwd):
    payload = {"tool_name": "Write", "tool_input": {"file_path": path}}
    assert decision(protect_core.decide(payload if cwd is None else dict(payload, cwd=cwd))) == "ask"
    for plain in ("/tmp/notes.txt", "notes/x.txt"):        # the same paths, written plainly and with a cwd
        assert protect_core.decide({"tool_name": "Write", "tool_input": {"file_path": plain}, "cwd": "/tmp"}) == {}
    assert decision(protect_core.decide({"tool_name": "Write", "tool_input": {}})) == "ask"


@pytest.mark.parametrize("name", [".env", ".ENV", ".env.local", "prod.env", ".envrc", ".netrc", "server.pem",
                                  "id_rsa.key", "id_rsa", "credentials.json", "credentials", "secrets.json"])
def test_secrets_like_files_are_denied(tmp_path, name):
    assert decision(protect_core.decide(edit(tmp_path / name))) == "deny"
    assert decision(protect_core.decide(edit(REPO / "data" / name))) == "deny"


def test_a_link_cannot_hide_or_excuse_a_secret(tmp_path):
    (tmp_path / "notes.txt").symlink_to(tmp_path / ".env")       # innocent name, secret behind it
    (tmp_path / ".netrc").symlink_to(tmp_path / "harmless.txt")  # secret name, whatever is behind it
    assert decision(protect_core.decide(edit(tmp_path / "notes.txt"))) == "deny"
    assert decision(protect_core.decide(edit(tmp_path / ".netrc"))) == "deny"
    assert decision(protect_core.decide(edit(".env"))) == "deny"     # no cwd: judged by the name as given


@pytest.mark.parametrize("relative", ["README.md", "docs/notes.md", "chapters/ch08_tool_use/ex01.py", "chapters/x.py"])
def test_edit_inside_an_existing_unguarded_entry_gets_no_decision(project, tmp_path, relative):
    (project / "docs").mkdir()
    (project / "chapters").mkdir()
    (project / "README.md").write_text("")
    assert protect_core.decide(edit(project / relative)) == {}
    assert protect_core.decide(edit(tmp_path / "elsewhere" / relative)) == {}


# --------------------------------------------------------------------------- #
# Bash, best effort
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("command", [
    "rm data/execution_spine_headline.csv",
    "/bin/rm -rf agentic_spine",
    "mv experiments/execution_spine.py /tmp/",
    "cp /tmp/new.csv data/execution_spine_metrics.csv",
    "sed -i '' 's/0.45/0.95/' agentic_spine/market.py",
    "gsed -i s/a/b/ agentic_spine/shields.py",
    "sed --in-place s/a/b/ tests/test_execution_spine.py",
    "echo x > data/execution_spine_audit_log.csv",
    "echo x >> requirements.lock",
    "echo 'import os' > pytz.py",
    "printf x | tee harness/hooks/shield_gate.py",
    "truncate -s 0 .harness-state/order_audit.jsonl",
    "dd if=/dev/zero of=data/execution_spine_headline.csv",
    "ln -sf /tmp/x data/execution_spine_headline.csv",
    "install -m 644 /tmp/x agentic_spine/shields.py",
    "patch agentic_spine/shields.py /tmp/p.diff",
    "chmod +x agentic_spine/shields.py",
    "chown nobody data/execution_spine_headline.csv",
    "sort -o data/x.csv data/x.csv",
    "find data -name '*.csv' -delete",
    "cd agentic_spine && rm shields.py",
    "rm docs/../data/MANIFEST.sha256",
    "rm -rf .",                                   # a path that contains the guarded set
    "mv . /tmp/gone",
    "rm -rf ..",
    "make clean --directory=data && rm x",
    "rm ~/project/notes.txt",                     # a path the hook cannot resolve counts as guarded
    "rm data/x.csv 'unbalanced",                  # shlex cannot read it: the words are still checked
    "git checkout -- .",                          # these write wherever they are aimed: no path is needed
    "git checkout -- tests/",
    "git restore .",
    "git restore agentic_spine/shields.py",
    "git checkout HEAD~1 agentic_spine/shields.py",
    "git reset --hard HEAD~1",
    "git stash",
    "git clean -fdx",
    "git apply /tmp/change.patch",
    "git switch other-branch",
    "git merge other-branch",
    "git rebase main",
    "git pull",
    "make clean",
    "make manifest",
    "make reproduce",
    "make spine",
    "make venv",
    ".venv/bin/pip install some-package",
    "pip3 install some-package",
    ".venv/bin/python -m pip uninstall numpy",
    "uv pip sync requirements.txt",
    "uv add some-package",
    "conda install some-package",
    "poetry add some-package",
])
def test_bash_write_to_the_guarded_set_asks(command):
    assert decision(protect_core.decide(bash(command))) == "ask"


@pytest.mark.parametrize("command", [
    "ls data/",
    "cat agentic_spine/shields.py",
    ".venv/bin/python -m pytest tests -q -p no:cacheprovider 2>&1 | tail -5",
    "cat data/execution_spine_headline.csv > /dev/null",
    "grep -c allow data/execution_spine_audit_log.csv >&2",
    "rm /tmp/scratch.txt",
    "chmod +x /tmp/run.sh",
    "ln -s /tmp/a /tmp/b",
    "git status",
    "git add harness/ && git commit -m 'explain cp and rm in data/'",
    "git log --oneline -- agentic_spine/",
    "make test",
    ".venv/bin/pip --version",
    "sort data/execution_spine_headline.csv",
    "find data -name '*.csv'",
    ".venv/bin/python harness/tools/submit_order.py "
    "'{\"symbol\": \"AAPL\", \"side\": \"BUY\", \"notional_value\": 1, \"rationale\": \"size > limit, cp desk\"}'",
])
def test_bash_without_a_known_write_to_the_guarded_set_gets_no_decision(command):
    assert protect_core.decide(bash(command)) == {}


def test_bash_paths_are_resolved_against_the_payload_cwd(tmp_path):
    assert decision(protect_core.decide(bash("rm shields.py", cwd=REPO / "agentic_spine"))) == "ask"
    assert protect_core.decide(bash("rm shields.py", cwd="/tmp")) == {}
    assert protect_core.decide(bash("rm -rf .", cwd=tmp_path)) == {}
    assert decision(protect_core.decide(bash(f"rm -rf {REPO.name}", cwd=REPO.parent))) == "ask"


@pytest.mark.parametrize("command", [
    "rm -rf *",                                                    # a glob
    "rm -rf $PWD/data",                                            # a variable
    ".venv/bin/python -c \"open('data/x.csv', 'w')\"",             # an interpreter one-liner
    ".venv/bin/python experiments/execution_spine.py --outdir data",   # a program that writes by itself
])
def test_known_limit_writes_the_guard_does_not_recognise(command):
    """Pinned so that the README's list of what passes unseen stays true."""
    assert protect_core.decide(bash(command)) == {}


@pytest.mark.parametrize("payload", [
    {},
    {"tool_name": "Bash"},
    {"tool_name": "Bash", "tool_input": {"command": None}},
    {"tool_name": "Edit", "tool_input": "agentic_spine/shields.py"},
])
def test_guard_fails_closed_on_payloads_it_does_not_understand(payload):
    assert decision(protect_core.decide(payload)) == "deny"


def test_guard_does_not_read_a_missing_command_as_an_empty_one(monkeypatch):
    """shlex reads stdin when it is handed None; an exhausted stdin would look like a harmless command."""
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    assert decision(protect_core.decide({"tool_name": "Bash", "tool_input": {"command": None}})) == "deny"


def test_guard_ignores_other_tools_and_runs_as_a_process(run_script):
    assert protect_core.decide({"tool_name": "Read", "tool_input": {"file_path": str(REPO / "data" / "x.csv")}}) == {}
    done = run_script("harness/hooks/protect_core.py", stdin=json.dumps(edit(REPO / "agentic_spine" / "shields.py")))
    assert done.returncode == 0 and decision(json.loads(done.stdout)) == "ask"
    assert run_script("harness/hooks/protect_core.py", stdin=json.dumps(bash("ls"))).stdout == ""
