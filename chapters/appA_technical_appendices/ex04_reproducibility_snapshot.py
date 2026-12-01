"""Appendix A, Self-Contained Empirical Spine for the Distributional-Shield Companion: the snapshot fields; Reproducibility Packet for the Execution Agent: the environment record.

Builds the seven printed snapshot fields and the environment record from a checkout, regenerates
the execution spine, and calls the run evidentiary only when everything the calibration box says
to freeze is present and verified. Notice what a missing lock file or hash manifest does to the verdict.
Run: python -m chapters.appA_technical_appendices.ex04_reproducibility_snapshot
"""
from __future__ import annotations

import hashlib
import io
import platform
import subprocess
from importlib import metadata
from pathlib import Path
from typing import Any, NamedTuple, Optional

import pandas as pd
from pydantic import BaseModel

import agentic_spine
from agentic_spine import build_covariance, core_policy, make_base_portfolio
from experiments.execution_spine import (
    DEFAULT_N_SIMS, DEFAULT_SEED, audit_frame, build_packet, check_against_book, policy_version, run_experiment,
    state_hash)
from chapters.appA_technical_appendices.audit_contracts import content_hash

REPOSITORY_URL = "https://github.com/Davidpazn/agentic-finance-distributional-shield"
REPRODUCTION_COMMAND = "make test && make reproduce"
REQUIRED_PINS = ("numpy", "pandas", "pydantic", "scipy")  # what the spine run imports
LOCKFILE = "requirements.lock"
MANIFEST = "data/MANIFEST.sha256"  # sha256sum format, paths relative to the repository root
SPINE_CSVS = tuple(f"data/execution_spine_{name}.csv" for name in ("headline", "metrics", "audit_log"))
DECISION_COLUMNS = ["run_id", "case_id", "label", "symbol", "side", "notional_value", "schema_valid", "status",
                    "committed", "reason", "is_injection", "distributional_evaluated", "policy_version",
                    "validator_version", "proposal_hash", "action_hash", "rules"]


class GitState(NamedTuple):
    """The checkout's commit and whether its working tree differs from it."""
    commit: Optional[str]
    dirty: bool


class SnapshotManifest(BaseModel):
    """The seven snapshot fields, in the printed order."""

    model_config = {"extra": "forbid"}

    repository_url: str
    release_identifier: Optional[str]
    environment: dict[str, Any]
    input_data: dict[str, Any]
    policy_file: dict[str, Any]
    output_artifacts: dict[str, Optional[str]]
    reproduction_command: str


class EnvironmentRecord(BaseModel):
    """The minimum environment record, in the printed order."""

    model_config = {"extra": "forbid"}

    code_commit: Optional[str]
    container_digest: Optional[str]
    dependency_lock: Optional[str]
    simulator_version: str
    data_version: Optional[str]
    random_seeds: list[int]
    hardware_class: str


def read_git_state(root: Path) -> GitState:
    """Commit and dirty flag; a repository git cannot read yields no commit."""
    git = ["git", "-C", str(root)]
    try:
        commit = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout
        status = subprocess.run(git + ["status", "--porcelain"], capture_output=True, text=True, check=True).stdout
        return GitState(commit.strip(), bool(status.strip()))
    except (OSError, subprocess.CalledProcessError):
        return GitState(None, True)


def file_hash(path: Path) -> Optional[str]:
    """SHA-256 of a file's bytes, or None when it does not exist."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def collect_snapshot(root: Path, git: GitState) -> tuple[SnapshotManifest, EnvironmentRecord]:
    """Record what a reader needs to rerun the spine from this checkout."""
    policy = core_policy()
    lock, manifest = file_hash(root / LOCKFILE), file_hash(root / MANIFEST)
    spine_sources = sorted(Path(agentic_spine.__file__).parent.glob("*.py"))
    snapshot = SnapshotManifest(
        repository_url=REPOSITORY_URL,
        release_identifier=git.commit,
        environment={"python": platform.python_version(), "lockfile": lock,
                     "os": platform.system(), "hardware": platform.machine(), "seeds": [DEFAULT_SEED]},
        input_data={"market_seed": DEFAULT_SEED, "n_simulations": DEFAULT_N_SIMS,
                    "covariance": content_hash(build_covariance().tolist())[:12],
                    "portfolio_state": state_hash(make_base_portfolio()),
                    "proposed_actions": content_hash([(c.case_id, c.raw, c.label) for c in build_packet()])[:12]},
        policy_file={"version": policy_version(policy), **policy.model_dump(include={
            "max_var_95", "max_cvar_95", "max_probability_loss_exceeds_limit", "max_symbol_weight",
            "max_adv_fraction", "restricted_list", "loss_limit"})},
        output_artifacts={**{p: file_hash(root / p) for p in SPINE_CSVS},
                          "model-card summary": None, "figure list": None},
        reproduction_command=REPRODUCTION_COMMAND,
    )
    record = EnvironmentRecord(
        # no container digest: the text asks internal code for one; this repository is public
        code_commit=git.commit, container_digest=None, dependency_lock=lock,
        simulator_version="agentic_spine@" + content_hash([p.read_text() for p in spine_sources])[:12],
        data_version=manifest, random_seeds=[DEFAULT_SEED], hardware_class=platform.machine())
    return snapshot, record


def lock_mismatches(lock_text: str) -> list[str]:
    """Pinned name==version lines the running environment does not match."""
    lines = [line.split("#")[0].strip() for line in lock_text.splitlines()]
    pins = [line.split("==", 1) for line in lines if "==" in line]
    if not pins:
        return ["lock file pins no package"]
    pinned = {name.strip().lower().replace("_", "-") for name, _ in pins}
    problems = [f"lock does not pin {name}" for name in REQUIRED_PINS if name not in pinned]
    for name, version in pins:
        try:
            installed = metadata.version(name.strip())
        except metadata.PackageNotFoundError:
            installed = "nothing"
        if installed != version.strip():
            problems.append(f"lock pins {name.strip()}=={version.strip()}, {installed} installed")
    return problems


def manifest_problems(root: Path, manifest_text: str) -> list[str]:
    """Every spine CSV must be listed, and every listed file must exist and hash as recorded."""
    entries = [line.strip().partition(" ") for line in manifest_text.splitlines() if line.strip()]
    listed = {name.strip().lstrip("*"): digest for digest, _, name in entries}  # "*": sha256sum binary mode
    problems = [f"{p} not in the manifest" for p in SPINE_CSVS if p not in listed]
    problems += [f"{name} does not match the manifest" for name, digest in listed.items()
                 if file_hash(root / name) != digest]
    return problems


def regeneration_problems(committed_audit: Path) -> list[str]:
    """Rerun the spine: the book table must reproduce and the decision columns (not BLAS-sensitive VaR digits) match."""
    result = run_experiment()
    buffer = io.StringIO()
    audit_frame(result).to_csv(buffer, index=False, na_rep="NA")
    fresh = pd.read_csv(io.StringIO(buffer.getvalue()), dtype=str, keep_default_na=False)
    committed = pd.read_csv(committed_audit, dtype=str, keep_default_na=False)
    problems = [f"book table: {p}" for p in check_against_book(result)]
    if list(committed.columns) != list(fresh.columns) or len(committed) != len(fresh):
        return problems + ["committed audit CSV has another schema or row count than the regenerated one"]
    differing = committed.loc[(committed[DECISION_COLUMNS] != fresh[DECISION_COLUMNS]).any(axis=1), "case_id"]
    return problems + [f"decisions differ from the regenerated audit log for {case}" for case in differing]


def assess(root: Path, git: GitState) -> list[str]:
    """Reasons the run is not evidence under the calibration box's rule; empty means evidentiary."""
    reasons: list[str] = []
    if not (git.commit or "").strip():
        reasons.append("no release identifier (commit hash)")
    elif git.dirty:
        reasons.append("working tree differs from the recorded commit")
    checks = [
        ("dependency lock", root / LOCKFILE, lambda path: lock_mismatches(path.read_text())),
        ("hash manifest", root / MANIFEST, lambda path: manifest_problems(root, path.read_text())),
        ("regeneration", root / SPINE_CSVS[2], regeneration_problems),
    ]
    for name, path, check in checks:
        if not path.is_file():
            reasons.append(f"no {name} ({path.relative_to(root)})")
            continue
        try:
            reasons += check(path)
        except Exception as error:  # fail closed
            reasons.append(f"{name} check failed closed: {type(error).__name__}")
    return reasons


def _brief(value: Any) -> str:
    """Display form: SHA-256 digests cut to 12 characters, mappings as key=value lists."""
    if isinstance(value, dict):
        return ", ".join(f"{key}={_brief(item)}" for key, item in value.items())
    return value[:12] if isinstance(value, str) and len(value) == 64 else str(value)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    git = read_git_state(root)
    snapshot, record = collect_snapshot(root, git)
    for title, model in (("Snapshot fields", snapshot), ("Environment record", record)):
        print(title)
        for name, value in model.model_dump().items():
            print(f"  {name:<22}{_brief(value)}")
    reasons = assess(root, git)
    print(f"Verdict: {'NON-EVIDENTIARY' if reasons else 'EVIDENTIARY'}")
    for reason in reasons:
        print(f"  - {reason}")


if __name__ == "__main__":
    main()
