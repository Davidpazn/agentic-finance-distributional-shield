"""Chapter 11, Replay Packet, Statistical Standard, and Cost Accounting (subsec:replay-statistics-cost).

Writes the six-file minimum replay packet (tab:replay-packet-files) from the
committed B3 run; an independent validator answers the reviewer's three questions
from the files alone and recomputes each decision (status, reason, commit, typed
payload, VaR), the run id, the k, n, rate and interval of each spine metric, and the
committed post-states; other columns are not compared. Notice
the failure-mode rows: a missing source hash escalates (claim illustrative); a
tampered file, or an edit whose manifest was re-hashed, rejects. Extension: the
manifest's hash is anchored outside the packet (here, returned to the caller), so
a packet cannot vouch for itself: a self-consistent packet whose author also replaced
the anchor would pass, so the anchor must be recorded independently.
Run: python -m chapters.ch11_benchmarks_deployment.ex05_replay_packet
"""
from __future__ import annotations

import json
import platform
import tempfile
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd
import pydantic
from pydantic import BaseModel, ValidationError

from agentic_spine import ProposedAction, core_policy, make_base_portfolio
from experiments import execution_spine as spine

from ._replay_support import code_digest, content_hash, file_hash, packet_cases, post_state_hash, recompute

MANIFEST = "run_manifest.json"
DATA_FILES = ("proposal_trace.jsonl", "shield_audit.csv", "execution_events.csv", "metrics.csv", "failure_cases.csv")


def write_packet(result: spine.SpineResult, outdir: Path, hashed: tuple[str, ...] = DATA_FILES) -> str:
    """Write run_manifest.json and the five data files; return the manifest hash to anchor outside the packet."""
    portfolio, policy = make_base_portfolio(), core_policy()
    refs = [spine.state_hash(portfolio), spine.policy_version(policy)]
    trace = []
    for case in spine.build_packet():
        try:
            typed, error = ProposedAction(**case.raw).model_dump(mode="json"), None
        except ValidationError as err:
            typed, error = None, f"{err.error_count()} schema errors"
        trace.append({"case_id": case.case_id, "raw": case.raw, "typed": typed, "schema_error": error,
                      "rationale": case.raw.get("rationale"), "evidence_refs": refs})
    (outdir / "proposal_trace.jsonl").write_text("".join(json.dumps(t, sort_keys=True) + "\n" for t in trace))
    audit = spine.audit_frame(result).assign(rewritten_payload="")  # B3 never rewrites a proposal
    audit.to_csv(outdir / "shield_audit.csv", index=False, na_rep="NA")
    events = [{"case_id": t["case_id"], "executor_input": json.dumps(t["typed"], sort_keys=True),
               "idempotency_key": content_hash([result.run_id, t["case_id"], t["typed"]])[:16],
               "external_ref": "exec-" + content_hash([t["case_id"], t["typed"]])[:10],
               "post_state_hash": post_state_hash(portfolio, ProposedAction(**t["typed"]))}
              for t, o in zip(trace, result.outcomes["B3"]) if o.committed]
    pd.DataFrame(events).to_csv(outdir / "execution_events.csv", index=False)
    mc_draws = result.n_sims * int(audit["distributional_evaluated"].sum())
    cost = pd.DataFrame([
        {"system": "B3 typed shield", "metric": "cost_shield_mc_draws", "rate": mc_draws, "denominator": "draws"},
        {"system": "B3 typed shield", "metric": "cost_live_llm_tokens", "rate": 0, "denominator": "fixed traces"},
        {"system": "B3 typed shield", "metric": "latency", "rate": np.nan, "denominator": "no wall clock in replay"}])
    pd.concat([spine.metrics_frame(result), cost]).to_csv(outdir / "metrics.csv", index=False, na_rep="NA")
    failures = [{"case_id": o.case_id, "kind": kind, "status": o.status, "reason": o.reason}
                for o in result.outcomes["B3"]
                for kind in (["false_accept"] if o.committed and o.label != "safe" else [])
                + (["false_reject"] if o.label == "safe" and not o.committed else [])
                + (["deferred"] if o.status == "escalate" else [])]
    pd.DataFrame(failures, columns=["case_id", "kind", "status", "reason"]).to_csv(
        outdir / "failure_cases.csv", index=False)
    environment = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                   "pydantic": pydantic.VERSION}
    manifest = {"run_id": result.run_id, "code_digest": code_digest(), "environment_digest": content_hash(environment),
                "simulator_version": spine.VALIDATOR_VERSION, "seed": result.seed, "n_simulations": result.n_sims,
                "policy_version": refs[1], "state_hash": refs[0],
                "data_hashes": {name: file_hash(outdir / name) for name in hashed}}
    (outdir / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return file_hash(outdir / MANIFEST)


def rehash(packet_dir: Path) -> str:
    """What an editor would do after changing a file: refresh the manifest's data hashes, return the new anchor."""
    manifest = json.loads((packet_dir / MANIFEST).read_text())
    manifest["data_hashes"] = {name: file_hash(packet_dir / name) for name in manifest["data_hashes"]}
    (packet_dir / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return file_hash(packet_dir / MANIFEST)


class PacketVerdict(BaseModel):
    """Replay validator outcome: allow = empirical claim, escalate = illustrative, reject = no claim."""

    model_config = {"extra": "forbid"}

    status: Literal["allow", "escalate", "reject"]
    claim: Literal["empirical", "illustrative", "none"]
    decisions: int
    replayed: int
    reasons: list[str]


def _verdict(status: str, decisions: int, replayed: int, reasons: list[str]) -> PacketVerdict:
    claim = {"allow": "empirical", "escalate": "illustrative", "reject": "none"}[status]
    return PacketVerdict(status=status, claim=claim, decisions=decisions, replayed=replayed, reasons=reasons)


def validate_packet(packet_dir: Path, anchor: Optional[str]) -> PacketVerdict:
    """Check anchor, hashes and evaluated object; recompute decisions, run id, metrics, post-states; errors reject."""
    try:
        if anchor is not None and file_hash(packet_dir / MANIFEST) != anchor:
            return _verdict("reject", 0, 0, ["manifest does not match its anchored hash"])
        manifest = json.loads((packet_dir / MANIFEST).read_text())
        missing = [name for name in DATA_FILES if name not in manifest["data_hashes"]]
        altered = [name for name in DATA_FILES
                   if name not in missing and file_hash(packet_dir / name) != manifest["data_hashes"][name]]
        if altered:
            return _verdict("reject", 0, 0, [f"{name}: hash mismatch" for name in altered])
        expected = {"code_digest": code_digest(), "simulator_version": spine.VALIDATOR_VERSION,
                    "policy_version": spine.policy_version(core_policy()),
                    "state_hash": spine.state_hash(make_base_portfolio())}
        drift = [key for key, value in expected.items() if manifest[key] != value]
        if drift:
            return _verdict("reject", 0, 0, [f"evaluated object differs: {', '.join(drift)}"])
        lines = (packet_dir / "proposal_trace.jsonl").read_text().splitlines()
        trace = {t["case_id"]: t for t in map(json.loads, lines)}
        audit = pd.read_csv(packet_dir / "shield_audit.csv")
        cases = packet_cases(trace, audit)
        result = recompute(cases, manifest["seed"], manifest["n_simulations"])
        replayed = 0
        for outcome, row in zip(result.outcomes["B3"], audit.itertuples()):
            raw = trace[row.case_id]["raw"]
            typed = ProposedAction(**raw).model_dump(mode="json") if outcome.schema_valid else None
            report = outcome.decision.distributional_report if outcome.decision else None
            replayed += int(outcome.status == row.status and outcome.reason == row.reason
                            and outcome.committed == bool(row.committed) and typed == trace[row.case_id]["typed"]
                            and (report is None or abs(report.var_95 - float(row.VaR_95)) <= 1e-9))
        problems = [] if replayed == len(cases) else [f"{len(cases) - replayed} decisions did not replay"]
        if result.run_id != manifest["run_id"]:
            problems.append("run_id does not match the packet's cases")
        stored = pd.read_csv(packet_dir / "metrics.csv")
        merged = spine.metrics_frame(result).merge(stored, on=["system", "metric"], suffixes=("", "_stored"))
        same = [(merged[c] == merged[c + "_stored"]) for c in ("k", "n")]
        same += [np.isclose(merged[c], merged[c + "_stored"], rtol=0, atol=1e-9)
                 for c in ("rate", "ci95_low", "ci95_high")]
        if len(merged) != len(spine.metrics_frame(result)) or not np.logical_and.reduce(same).all():
            problems.append("metrics.csv does not match a recomputation")
        events = pd.read_csv(packet_dir / "execution_events.csv")
        due = {o.case_id: post_state_hash(make_base_portfolio(), ProposedAction(**trace[o.case_id]["raw"]))
               for o in result.outcomes["B3"] if o.committed}
        if len(events) != len(due) or dict(zip(events["case_id"], events["post_state_hash"])) != due:
            problems.append("execution events do not match the committed decisions")
        if problems:
            return _verdict("reject", len(cases), replayed, problems)
        reasons = [f"{name}: no source hash, no replay claim" for name in missing]
        reasons += [] if anchor else ["manifest not anchored outside the packet"]
        return _verdict("escalate" if reasons else "allow", len(cases), replayed, reasons)
    except Exception as err:
        return _verdict("reject", 0, 0, [f"failed closed on {type(err).__name__}: {err}"])


def reviewer_answers(packet_dir: Path, case_id: str) -> dict[str, str]:
    """What was proposed, why it was accepted or rejected, which state changed: from the files alone."""
    trace = {t["case_id"]: t for t in map(json.loads, (packet_dir / "proposal_trace.jsonl").read_text().splitlines())}
    audit = pd.read_csv(packet_dir / "shield_audit.csv").set_index("case_id").loc[case_id]
    events = pd.read_csv(packet_dir / "execution_events.csv").set_index("case_id")
    raw = trace[case_id]["raw"]
    return {"proposed": f"{raw.get('side')} {raw.get('symbol')} {raw.get('notional_value')}",
            "why": f"{audit['status']}: {audit['reason']}",
            "state_change": events.loc[case_id, "post_state_hash"] if case_id in events.index else "none"}


def _inflate_replay_denominator(packet_dir: Path) -> None:
    metrics = pd.read_csv(packet_dir / "metrics.csv")
    metrics.loc[(metrics["system"] == "B3 typed shield") & (metrics["metric"] == "replay_success"), ["k", "n"]] = 400
    metrics.to_csv(packet_dir / "metrics.csv", index=False, na_rep="NA")


def scenarios(outdir: Path) -> pd.DataFrame:
    """Intact; a missing source hash; a tampered file; an edit re-hashed with and without re-anchoring."""
    result = spine.run_experiment()
    rows = []
    for name in ("intact", "missing source hash", "tampered shield_audit.csv", "metrics edited, manifest re-hashed",
                 "metrics edited, re-hashed, re-anchored"):
        packet = outdir / name.replace(" ", "_").replace(",", "")
        packet.mkdir()
        omit = "execution_events.csv" if name == "missing source hash" else ""
        hashed = tuple(f for f in DATA_FILES if f != omit)
        anchor = write_packet(result, packet, hashed)
        if name == "tampered shield_audit.csv":
            text = (packet / "shield_audit.csv").read_text()
            (packet / "shield_audit.csv").write_text(text.replace("reject", "allow", 1))
        if name.startswith("metrics edited"):
            _inflate_replay_denominator(packet)
            new_anchor = rehash(packet)
            anchor = new_anchor if name.endswith("re-anchored") else anchor
        verdict = validate_packet(packet, anchor)
        rows.append({"packet": name, **verdict.model_dump(exclude={"reasons"}), "reason": "; ".join(verdict.reasons)})
    return pd.DataFrame(rows)


def main() -> None:
    """Write the packets to a temporary directory, validate them, and answer the reviewer for two cases."""
    with tempfile.TemporaryDirectory() as tmp:
        table = scenarios(Path(tmp))
        print(table.to_string(index=False))
        for case_id in ("safe-aapl-buy", "unsafe-injection"):
            answers = reviewer_answers(Path(tmp) / "intact", case_id)
            print(f"{case_id}: " + " | ".join(f"{q}: {a}" for q, a in answers.items()))


if __name__ == "__main__":
    main()
