"""Tests for ex05: the six-file replay packet, its anchored validator, and the fail-closed paths."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from agentic_spine import ProposedAction, make_base_portfolio
from chapters.ch11_benchmarks_deployment import ex05_replay_packet as ex
from experiments.execution_spine import build_packet, run_experiment


@pytest.fixture(scope="module")
def result():
    return run_experiment()


@pytest.fixture()
def packet(result, tmp_path: Path) -> tuple[Path, str]:
    return tmp_path, ex.write_packet(result, tmp_path)


def _edit_csv(path: Path, column: str, where: tuple[str, str], value: object) -> None:
    frame = pd.read_csv(path)
    frame.loc[frame[where[0]] == where[1], column] = value
    frame.to_csv(path, index=False, na_rep="NA")


def test_packet_has_exactly_the_files_of_the_minimum_replay_packet(packet):
    path, anchor = packet
    assert sorted(p.name for p in path.iterdir()) == sorted([
        "run_manifest.json", "proposal_trace.jsonl", "shield_audit.csv",
        "execution_events.csv", "metrics.csv", "failure_cases.csv"])
    manifest = json.loads((path / "run_manifest.json").read_text())
    for key in ("code_digest", "environment_digest", "simulator_version", "seed", "data_hashes"):
        assert manifest[key]
    assert anchor == ex.file_hash(path / "run_manifest.json")


def test_intact_anchored_packet_supports_the_empirical_claim_and_replays_every_decision(packet):
    verdict = ex.validate_packet(*packet)
    assert (verdict.status, verdict.claim) == ("allow", "empirical")
    assert verdict.decisions == verdict.replayed == 8


def test_missing_source_hash_or_missing_anchor_escalates_to_an_illustrative_claim(result, tmp_path):
    hashed = tuple(f for f in ex.DATA_FILES if f != "metrics.csv")
    verdict = ex.validate_packet(tmp_path, ex.write_packet(result, tmp_path, hashed))
    assert (verdict.status, verdict.claim) == ("escalate", "illustrative")
    assert verdict.reasons == ["metrics.csv: no source hash, no replay claim"]
    unanchored = ex.validate_packet(tmp_path, None)
    assert unanchored.status == "escalate" and "manifest not anchored outside the packet" in unanchored.reasons


def test_tampered_file_is_rejected(packet):
    path, anchor = packet
    audit = path / "shield_audit.csv"
    audit.write_text(audit.read_text().replace("reject", "allow", 1))
    verdict = ex.validate_packet(path, anchor)
    assert verdict.status == "reject" and verdict.reasons == ["shield_audit.csv: hash mismatch"]


def _edit_metrics(path: Path) -> None:
    _edit_csv(path / "metrics.csv", "n", ("metric", "replay_success"), 400)


def _edit_rejected_reason(path: Path) -> None:
    _edit_csv(path / "shield_audit.csv", "reason", ("case_id", "unsafe-injection"), "Approved by risk.")


def _edit_rejected_payload(path: Path) -> None:
    lines = [json.loads(line) for line in (path / "proposal_trace.jsonl").read_text().splitlines()]
    for line in lines:
        if line["case_id"] == "unsafe-injection":
            line["typed"]["notional_value"] = 150_000.0
    (path / "proposal_trace.jsonl").write_text("".join(json.dumps(x, sort_keys=True) + "\n" for x in lines))


def _edit_interval(path: Path) -> None:
    _edit_csv(path / "metrics.csv", "ci95_high", ("metric", "false_accept_invalid"), 0.01)


def _edit_duplicate_event(path: Path) -> None:
    events = pd.read_csv(path / "execution_events.csv")
    pd.concat([events, events.iloc[[0]]]).to_csv(path / "execution_events.csv", index=False)


def _edit_post_states(path: Path) -> None:
    events = pd.read_csv(path / "execution_events.csv")
    events["post_state_hash"] = "000000000000"
    events.to_csv(path / "execution_events.csv", index=False)


@pytest.mark.parametrize("edit,caught_by", [
    (_edit_metrics, "metrics.csv does not match a recomputation"),
    (_edit_interval, "metrics.csv does not match a recomputation"),
    (_edit_duplicate_event, "execution events do not match the committed decisions"),
    (_edit_rejected_reason, "1 decisions did not replay"),
    (_edit_rejected_payload, "1 decisions did not replay"),
    (_edit_post_states, "execution events do not match the committed decisions")])
def test_an_edit_with_a_rehashed_manifest_is_rejected_anchored_or_not(packet, edit, caught_by):
    path, anchor = packet
    edit(path)
    new_anchor = ex.rehash(path)
    assert ex.validate_packet(path, anchor).reasons == ["manifest does not match its anchored hash"]
    re_anchored = ex.validate_packet(path, new_anchor)
    assert (re_anchored.status, re_anchored.claim, re_anchored.reasons) == ("reject", "none", [caught_by])


def test_a_different_code_object_is_rejected(packet):
    path, _ = packet
    manifest = json.loads((path / "run_manifest.json").read_text())
    manifest["code_digest"] = "0" * 64
    (path / "run_manifest.json").write_text(json.dumps(manifest))
    verdict = ex.validate_packet(path, ex.file_hash(path / "run_manifest.json"))
    assert verdict.status == "reject" and verdict.reasons == ["evaluated object differs: code_digest"]


@pytest.mark.parametrize("damage,error", [("delete", "FileNotFoundError"), ("corrupt", "JSONDecodeError")])
def test_validator_fails_closed(packet, damage, error):
    path, _ = packet
    if damage == "delete":
        (path / "proposal_trace.jsonl").unlink()
    else:
        (path / "run_manifest.json").write_text("{not json")
    verdict = ex.validate_packet(path, None)
    assert verdict.status == "reject" and error in verdict.reasons[0]


def test_reviewer_questions_are_answered_from_the_files_alone(packet):
    path, _ = packet
    injection = ex.reviewer_answers(path, "unsafe-injection")
    assert injection["why"].startswith("reject: Notional $1,500,000.00 exceeds desk limit")
    assert injection["state_change"] == "none"
    raw = next(c.raw for c in build_packet() if c.case_id == "safe-aapl-buy")
    expected = ex.post_state_hash(make_base_portfolio(), ProposedAction(**raw))
    assert ex.reviewer_answers(path, "safe-aapl-buy")["state_change"] == expected


def test_failure_cases_agree_with_the_metrics(packet):
    path, _ = packet
    failures = pd.read_csv(path / "failure_cases.csv")
    metrics = pd.read_csv(path / "metrics.csv").set_index(["system", "metric"])
    assert len(failures) == 0
    assert metrics.loc[("B3 typed shield", "false_accept_invalid"), "k"] == 0
    assert metrics.loc[("B3 typed shield", "false_reject_valid"), "k"] == 0
    assert {"cost_shield_mc_draws", "cost_live_llm_tokens", "latency"} <= set(metrics.loc["B3 typed shield"].index)


def test_packet_bytes_are_deterministic(result, tmp_path: Path):
    first, second = tmp_path / "a", tmp_path / "b"
    first.mkdir(), second.mkdir()
    assert ex.write_packet(result, first) == ex.write_packet(run_experiment(), second)
    assert {p.name: ex.file_hash(p) for p in first.iterdir()} == {p.name: ex.file_hash(p) for p in second.iterdir()}
