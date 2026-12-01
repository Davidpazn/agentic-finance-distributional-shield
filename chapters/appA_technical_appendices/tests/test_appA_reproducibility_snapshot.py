"""Tests for ex04: snapshot fields, environment record and the evidentiary verdict, on temporary checkouts."""
from __future__ import annotations

import hashlib
from importlib import metadata
from pathlib import Path

import pytest

from experiments.execution_spine import audit_frame, headline_frame, metrics_frame, run_experiment
from chapters.appA_technical_appendices.ex04_reproducibility_snapshot import (
    LOCKFILE, MANIFEST, SPINE_CSVS, EnvironmentRecord, GitState, SnapshotManifest, assess, collect_snapshot)

CLEAN = GitState("fixture-commit", False)
NO_LOCK, NO_MANIFEST = "no dependency lock (requirements.lock)", "no hash manifest (data/MANIFEST.sha256)"


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """A temporary checkout holding freshly regenerated execution-spine CSVs, as `make reproduce` writes them."""
    (tmp_path / "data").mkdir()
    result = run_experiment()
    for frame, name in ((headline_frame, "headline"), (metrics_frame, "metrics"), (audit_frame, "audit_log")):
        frame(result).to_csv(tmp_path / f"data/execution_spine_{name}.csv", index=False, na_rep="NA")
    return tmp_path


def freeze(root: Path) -> None:
    """Add what the integrator will commit: a lock file matching this environment and a hash manifest."""
    pins = [f"{name}=={metadata.version(name)}" for name in ("numpy", "pandas", "pydantic", "scipy")]
    (root / LOCKFILE).write_text("# pinned by the fixture\n" + "\n".join(pins) + "\n")
    lines = [f"{hashlib.sha256((root / p).read_bytes()).hexdigest()}  {p}" for p in SPINE_CSVS]
    (root / MANIFEST).write_text("\n".join(lines) + "\n")


def test_fields_follow_the_printed_tables():
    assert list(SnapshotManifest.model_fields) == [
        "repository_url", "release_identifier", "environment", "input_data", "policy_file", "output_artifacts",
        "reproduction_command"]
    assert list(EnvironmentRecord.model_fields) == [
        "code_commit", "container_digest", "dependency_lock", "simulator_version", "data_version", "random_seeds",
        "hardware_class"]


def test_snapshot_records_the_printed_contents(checkout):
    snapshot, record = collect_snapshot(checkout, CLEAN)
    assert snapshot.reproduction_command == "make test && make reproduce"
    assert set(snapshot.input_data) == {"market_seed", "n_simulations", "covariance", "portfolio_state",
                                        "proposed_actions"}
    assert snapshot.policy_file["max_symbol_weight"] == 0.45 and snapshot.policy_file["restricted_list"] == ["GME", "AMC"]
    assert snapshot.policy_file["loss_limit"] == 80_000.0  # the level the tail-probability threshold refers to
    assert all(snapshot.output_artifacts[p] for p in SPINE_CSVS)
    assert record.random_seeds == [20260131] and record.container_digest is None


def test_without_lock_file_and_manifest_the_run_is_not_evidence(checkout):
    assert assess(checkout, CLEAN) == [NO_LOCK, NO_MANIFEST]
    snapshot, record = collect_snapshot(checkout, CLEAN)
    assert snapshot.environment["lockfile"] is None and record.data_version is None


def test_with_lock_file_and_manifest_the_run_is_evidence(checkout):
    freeze(checkout)
    assert assess(checkout, CLEAN) == []
    _, record = collect_snapshot(checkout, CLEAN)
    assert record.dependency_lock is not None and record.data_version is not None


def test_missing_or_dirty_commit_fails(checkout):
    freeze(checkout)
    assert assess(checkout, GitState(None, True)) == ["no release identifier (commit hash)"]
    assert assess(checkout, GitState("  ", False)) == ["no release identifier (commit hash)"]
    assert assess(checkout, GitState("fixture-commit", True)) == ["working tree differs from the recorded commit"]


def test_tampered_csv_breaks_the_manifest(checkout):
    freeze(checkout)
    headline = checkout / SPINE_CSVS[0]
    headline.write_text(headline.read_text().replace("B3 typed shield,0.875,4", "B3 typed shield,0.875,5"))
    assert assess(checkout, CLEAN) == ["data/execution_spine_headline.csv does not match the manifest"]


def test_manifest_must_list_every_spine_csv(checkout):
    freeze(checkout)
    manifest = checkout / MANIFEST
    manifest.write_text("".join(manifest.read_text().splitlines(keepends=True)[:2]))
    assert assess(checkout, CLEAN) == ["data/execution_spine_audit_log.csv not in the manifest"]


def test_integration_formats_comment_header_and_every_data_csv(checkout):
    """requirements.lock: comment header, blank lines, name==version pins; manifest: every data/*.csv."""
    pd_frame = checkout / "data" / "agentic_rag_queries.csv"
    pd_frame.write_text("query_id,user_question\nQ001,example\n")
    header = "".join(f"# lock header line {i}\n" for i in range(6))
    pins = [f"{name}=={metadata.version(name)}" for name in ("numpy", "pandas", "pydantic", "scipy", "typing_extensions")]
    (checkout / LOCKFILE).write_text(header + "\n" + "\n".join(pins) + "\n\n")
    csvs = sorted(p.relative_to(checkout).as_posix() for p in (checkout / "data").glob("*.csv"))
    (checkout / MANIFEST).write_text("".join(
        f"{hashlib.sha256((checkout / p).read_bytes()).hexdigest()}  {p}\n" for p in csvs))
    assert len(csvs) == 4 and assess(checkout, CLEAN) == []
    pd_frame.write_text("query_id,user_question\nQ001,edited\n")
    assert assess(checkout, CLEAN) == ["data/agentic_rag_queries.csv does not match the manifest"]


@pytest.mark.parametrize("lock_text, reasons", [
    ("# header only\n\n", ["lock file pins no package"]),
    (f"pytest=={metadata.version('pytest')}\n", [f"lock does not pin {name}" for name in ("numpy", "pandas", "pydantic", "scipy")]),
])
def test_lock_file_must_pin_what_the_run_imports(checkout, lock_text, reasons):
    freeze(checkout)
    (checkout / LOCKFILE).write_text(lock_text)
    assert assess(checkout, CLEAN) == reasons


def test_lock_names_match_whatever_their_case(checkout):
    freeze(checkout)
    pins = "".join(f"{name.capitalize()}=={metadata.version(name)}\n" for name in ("numpy", "pandas", "pydantic", "scipy"))
    (checkout / LOCKFILE).write_text(pins)
    assert assess(checkout, CLEAN) == []


def test_lock_file_that_does_not_match_the_environment_fails(checkout):
    freeze(checkout)
    pins = "".join(f"{name}=={metadata.version(name)}\n" for name in ("pandas", "pydantic", "scipy"))
    (checkout / LOCKFILE).write_text("numpy==0.0.1\n" + pins)
    assert assess(checkout, CLEAN) == [f"lock pins numpy==0.0.1, {metadata.version('numpy')} installed"]


def test_committed_decision_that_does_not_regenerate_fails(checkout):
    audit = checkout / SPINE_CSVS[2]
    rows = audit.read_text().splitlines(keepends=True)
    rows[1] = rows[1].replace(",allow,True,", ",reject,False,", 1)
    audit.write_text("".join(rows))
    freeze(checkout)  # the manifest matches the edited file, so only regeneration can catch it
    assert assess(checkout, CLEAN) == ["decisions differ from the regenerated audit log for safe-aapl-buy"]


def test_garbled_audit_csv_fails_on_schema(checkout):
    (checkout / SPINE_CSVS[2]).write_bytes(b"\x00\x01 not a csv")
    assert assess(checkout, CLEAN)[2] == "committed audit CSV has another schema or row count than the regenerated one"


def test_check_that_raises_fails_closed_with_the_exception_type(checkout):
    (checkout / SPINE_CSVS[2]).write_text("")
    assert assess(checkout, CLEAN) == [NO_LOCK, NO_MANIFEST, "regeneration check failed closed: EmptyDataError"]


def test_snapshot_is_deterministic(checkout):
    assert collect_snapshot(checkout, CLEAN) == collect_snapshot(checkout, CLEAN)
