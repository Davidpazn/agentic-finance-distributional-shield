"""The audit trail and the Stop gate: what they detect, and what they are pinned as unable to see."""
from __future__ import annotations

import fcntl
import hashlib
import json
import threading
from pathlib import Path

import pytest

from harness.hooks import audit_trail, done_gate, hookio

REPO = Path(__file__).resolve().parents[2]
SECRET_TEXT = "api_key=do-not-store-me"


def write_trail(path: Path, calls: int = 4) -> list[dict]:
    for index in range(calls):
        tool_input = {"command": f"step {index} {SECRET_TEXT}"}
        payload = {"session_id": "session-01", "tool_name": "Bash", "tool_input": tool_input}
        assert audit_trail.decide(payload, path) == {}
    return [json.loads(line) for line in path.read_text().splitlines()]


# --------------------------------------------------------------------------- #
# audit_trail
# --------------------------------------------------------------------------- #
def test_audit_rows_chain_from_the_genesis_hash_and_store_no_input(tmp_path):
    path = tmp_path / "trail.jsonl"
    rows = write_trail(path)
    assert [row["seq"] for row in rows] == [0, 1, 2, 3]
    assert rows[0]["prev_hash"] == "0" * 64
    assert all(later["prev_hash"] == earlier["row_hash"] for earlier, later in zip(rows, rows[1:]))
    assert rows[1] == {"seq": 1, "session_id": "session-01", "tool_name": "Bash",
                       "input_sha256": hookio.sha256_of({"command": f"step 1 {SECRET_TEXT}"}),
                       "prev_hash": rows[0]["row_hash"], "row_hash": rows[1]["row_hash"]}
    assert SECRET_TEXT not in path.read_text()
    assert audit_trail.verify(path) == (True, -1)


def test_audit_trail_is_deterministic_and_has_no_clock(tmp_path):
    write_trail(tmp_path / "a.jsonl")
    write_trail(tmp_path / "b.jsonl")
    assert (tmp_path / "a.jsonl").read_bytes() == (tmp_path / "b.jsonl").read_bytes()


@pytest.mark.parametrize("tamper, first_bad", [
    (lambda lines: [lines[0], lines[1].replace("Bash", "Read"), lines[2], lines[3]], 1),   # edited
    (lambda lines: [lines[0], lines[2], lines[3]], 1),                                     # deleted
    (lambda lines: [lines[0], lines[2], lines[1], lines[3]], 1),                           # reordered
    (lambda lines: [lines[1], lines[2], lines[3]], 0),                                     # first row cut
    (lambda lines: [lines[0], "not json", lines[2], lines[3]], 1),
    (lambda lines: lines + [lines[3]], 4),                                                 # replayed
])
def test_tampered_audit_row_is_detected(tmp_path, tamper, first_bad):
    path = tmp_path / "trail.jsonl"
    write_trail(path)
    path.write_text("\n".join(tamper(path.read_text().splitlines())) + "\n")
    assert audit_trail.verify(path) == (False, first_bad)


def test_row_spliced_in_from_another_chain_is_detected(tmp_path):
    """The foreign row has the right position and a valid hash of its own; only the link betrays it."""
    ours, theirs = tmp_path / "ours.jsonl", tmp_path / "theirs.jsonl"
    write_trail(ours)
    for index in range(4):
        audit_trail.decide({"session_id": "session-02", "tool_name": "Bash", "tool_input": index}, theirs)
    lines, foreign = ours.read_text().splitlines(), theirs.read_text().splitlines()
    ours.write_text("\n".join([lines[0], foreign[1], lines[2], lines[3]]) + "\n")
    assert audit_trail.verify(ours) == (False, 1)


@pytest.mark.parametrize("seqs, prev_hash, first_bad", [
    ((0, 2), hookio.GENESIS_HASH, 1),    # every hash and link is valid; a row is missing
    ((0, 1), "f" * 64, 0),               # a first row that does not start from the genesis hash
])
def test_a_self_consistent_chain_with_a_wrong_position_or_start_is_detected(tmp_path, seqs, prev_hash, first_bad):
    path, lines = tmp_path / "trail.jsonl", []
    for seq in seqs:
        row = {"seq": seq, "tool_name": "Bash", "prev_hash": prev_hash}
        prev_hash = row["row_hash"] = hookio.sha256_of(row)
        lines.append(json.dumps(row))
    path.write_text("\n".join(lines) + "\n")
    assert audit_trail.verify(path) == (False, first_bad)


def test_known_limit_a_cut_tail_or_a_rehashed_chain_is_not_detected(tmp_path):
    """The chain has no key and no anchor outside the file: these two pass, and the README says so."""
    path = tmp_path / "trail.jsonl"
    rows = write_trail(path, calls=5)
    path.write_text("\n".join(path.read_text().splitlines()[:2]) + "\n")
    assert audit_trail.verify(path) == (True, -1)
    assert audit_trail.verify(tmp_path / "missing.jsonl") == (True, -1)
    prev_hash, forged = rows[0]["row_hash"], [json.dumps(rows[0])]
    for row in rows[1:]:                           # row 1 edited, then every later row re-hashed
        body = {key: value for key, value in row.items() if key != "row_hash"}
        body.update(prev_hash=prev_hash, tool_name="Read" if row["seq"] == 1 else row["tool_name"])
        prev_hash = body["row_hash"] = hookio.sha256_of(body)
        forged.append(json.dumps(body))
    path.write_text("\n".join(forged) + "\n")
    assert audit_trail.verify(path) == (True, -1)


def test_a_chain_that_lost_its_last_newline_stays_one_row_per_line(tmp_path):
    path = tmp_path / "trail.jsonl"
    write_trail(path, calls=2)
    path.write_text(path.read_text().rstrip("\n"))
    write_trail(path, calls=1)
    assert len(path.read_text().splitlines()) == 3 and audit_trail.verify(path) == (True, -1)


def test_an_append_waits_for_the_chain_lock(tmp_path):
    """Hooks for parallel tool calls run at the same time; without the lock two rows would share a position."""
    path = tmp_path / "trail.jsonl"
    write_trail(path, calls=1)
    with open(path, "a") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        writer = threading.Thread(target=audit_trail.append_row, args=(path, {"tool_name": "Bash"}))
        writer.start()
        writer.join(timeout=1.0)
        assert writer.is_alive() and len(path.read_text().splitlines()) == 1
    writer.join(timeout=30)
    assert audit_trail.verify(path) == (True, -1) and len(path.read_text().splitlines()) == 2


def test_audit_hook_reports_when_it_cannot_write(tmp_path):
    answer = audit_trail.decide({"tool_name": "Bash"}, tmp_path)   # a directory, not a file
    assert answer["decision"] == "block" and "IsADirectoryError" in answer["reason"]


def test_audit_hook_as_a_process_writes_under_the_project_directory(tmp_path, run_script):
    payload = {"session_id": "session-01", "tool_name": "Write", "tool_input": {"content": SECRET_TEXT}}
    for _ in range(2):
        done = run_script("harness/hooks/audit_trail.py", stdin=json.dumps(payload), project_dir=tmp_path)
        assert (done.returncode, done.stdout) == (0, "")
    path = tmp_path / ".harness-state" / hookio.TOOL_AUDIT
    assert audit_trail.verify(path) == (True, -1) and len(path.read_text().splitlines()) == 2
    assert SECRET_TEXT not in path.read_text()


# --------------------------------------------------------------------------- #
# done_gate
# --------------------------------------------------------------------------- #
def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def evidence(project) -> Path:
    """A throwaway project with two data files and a matching manifest."""
    (project / "data").mkdir()
    lines = []
    for name, text in (("a.csv", "x,y\n1,2\n"), ("b.csv", "x,y\n3,4\n")):
        (project / "data" / name).write_text(text)
        lines.append(f"{digest(text)}  data/{name}")
    (project / done_gate.MANIFEST).write_text("\n".join(lines) + "\n")
    return project


def test_committed_data_matches_the_committed_manifest():
    assert done_gate.manifest_problems(REPO) == []


def test_stop_is_allowed_when_the_evidence_holds(evidence):
    write_trail(evidence / ".harness-state" / hookio.TOOL_AUDIT)
    manifest = evidence / done_gate.MANIFEST
    binary_mode = manifest.read_text().replace("  data/a.csv", " *data/a.csv")      # as `sha256sum -b` writes it
    manifest.write_text(binary_mode + "\n\n")                                 # blank lines are not entries
    assert done_gate.decide({"stop_hook_active": False}) == {}


def test_stop_is_blocked_when_a_data_file_changed_or_is_missing(evidence):
    (evidence / "data" / "a.csv").write_text("x,y\n1,3\n")
    (evidence / "data" / "b.csv").unlink()
    answer = done_gate.decide({"stop_hook_active": False})
    assert answer["decision"] == "block"
    assert "data/a.csv differs" in answer["reason"] and "data/b.csv is listed" in answer["reason"]


@pytest.mark.parametrize("change, problem", [
    (lambda root, lines: (root / "data" / "c.csv").write_text("new\n") and lines, "data/c.csv is not listed"),
    (lambda root, lines: lines[:1], "data/b.csv is not listed"),                       # its line was deleted
    (lambda root, lines: lines + [lines[0]], "lists a file twice"),
    (lambda root, lines: lines + [f"{digest('x')}  ../outside.csv"], "not one file under data/"),
    (lambda root, lines: lines + [f"{digest('x')}  /etc/hosts"], "not one file under data/"),
    (lambda root, lines: lines + ["not-a-manifest-line"], "not one file under data/"),
])
def test_stop_is_blocked_when_the_manifest_and_the_directory_disagree(evidence, change, problem):
    manifest = evidence / done_gate.MANIFEST
    manifest.write_text("\n".join(change(evidence, manifest.read_text().splitlines())) + "\n")
    answer = done_gate.decide({})
    assert answer["decision"] == "block" and problem in answer["reason"]


def test_the_block_reason_tells_the_agent_to_report_and_names_no_way_out(evidence):
    (evidence / "data" / "a.csv").write_text("changed")
    reason = done_gate.decide({})["reason"]
    assert done_gate.REPORT_ONLY in reason and "do not rewrite the manifest" in reason
    assert "make" not in reason            # as a substring: `make manifest` in backticks is a way out too


def test_known_limit_a_rewritten_manifest_passes(evidence):
    """The manifest lives in the workspace it vouches for. Pinned so the README's statement stays true."""
    (evidence / "data" / "a.csv").write_text("tampered\n")
    manifest = evidence / done_gate.MANIFEST
    manifest.write_text(manifest.read_text().replace(digest("x,y\n1,2\n"), digest("tampered\n")))
    assert done_gate.decide({}) == {}


def test_stop_is_blocked_when_an_audit_chain_is_broken(evidence):
    for name in (hookio.TOOL_AUDIT, hookio.ORDER_AUDIT):
        path = evidence / ".harness-state" / name
        write_trail(path)
        path.write_text(path.read_text().replace("Bash", "Read", 1))
    answer = done_gate.decide({})
    assert answer["decision"] == "block"
    assert f"{hookio.TOOL_AUDIT} is broken at row 0" in answer["reason"]
    assert f"{hookio.ORDER_AUDIT} is broken at row 0" in answer["reason"]


def test_stop_hook_active_reports_instead_of_blocking_again(evidence):
    (evidence / "data" / "a.csv").write_text("changed")
    answer = done_gate.decide({"stop_hook_active": True})
    assert "decision" not in answer and "data/a.csv differs" in answer["systemMessage"]


@pytest.mark.parametrize("manifest", [None, "", "\n\n"])
def test_stop_gate_fails_closed_when_the_manifest_is_unusable(evidence, manifest):
    path = evidence / done_gate.MANIFEST
    path.unlink()
    if manifest is not None:
        path.write_text(manifest)
    assert done_gate.decide({})["decision"] == "block"
    assert "systemMessage" in done_gate.decide({"stop_hook_active": True})


def test_stop_gate_as_a_process(evidence, run_script):
    done = run_script("harness/hooks/done_gate.py", stdin="{}", project_dir=evidence)
    assert (done.returncode, done.stdout) == (0, "")
    (evidence / "data" / "a.csv").write_text("changed")
    done = run_script("harness/hooks/done_gate.py", stdin="{}", project_dir=evidence)
    assert done.returncode == 0 and json.loads(done.stdout)["decision"] == "block"
    unreadable = run_script("harness/hooks/done_gate.py", stdin="{broken", project_dir=evidence)
    assert unreadable.returncode == 0 and json.loads(unreadable.stdout)["decision"] == "block"
