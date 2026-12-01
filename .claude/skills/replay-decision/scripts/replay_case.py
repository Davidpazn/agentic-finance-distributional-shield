"""Replay of one logged decision for the replay-decision skill (Chapter 15, replay of a decision from the audit log).

The script rebuilds the proposal from the fixed packet, asks the shield again
under the seed and simulation count recorded in the log, and compares the
result with the logged row. It prints one JSON object. The rationale text of a
case is never printed: one case carries a prompt injection, and replay needs
its hash, not its words.

Exit code 0 means reproduced, 1 means the replay differs from the log, 2 means
the case is unknown or the log could not be read.

Run: python -I .claude/skills/replay-decision/scripts/replay_case.py <case_id>
"""
from __future__ import annotations

import csv
import json
import math
import runpy
import sys
from pathlib import Path
from typing import Any, Optional

if "harness" not in sys.modules:  # run as a script: load the package by path, not through sys.path
    runpy.run_path(str(Path(__file__).resolve().parents[4] / "harness" / "__init__.py"))

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from experiments.execution_spine import build_packet, policy_version, run_b3, state_hash
from harness.hooks import hookio

LOG = Path(__file__).resolve().parents[4] / "data" / "execution_spine_audit_log.csv"
# `reproduced` rests on these. state_hash and the risk metrics are compared and reported under
# `matches` without deciding it: both come from floating-point work whose last digits can differ
# across platforms while every decision holds.
DECISIVE = ("status", "reason", "committed", "policy_version", "proposal_hash")
COMPARED = DECISIVE + ("state_hash",)
# Column of the log, and the field of the shield's report it records.
METRICS = (("VaR_95", "var_95"), ("CVaR_95", "cvar_95"), ("P_loss_gt_limit", "probability_loss_exceeds_limit"),
           ("Max_symbol_weight_after", "max_symbol_weight_after"),
           ("Gross_exposure_multiple_after", "gross_exposure_multiple_after"),
           ("Trade_ADV_fraction", "trade_adv_fraction"))
TOLERANCE = 1e-6  # relative; far above platform noise, far below any change of seed or sample size
EXIT_REPRODUCED, EXIT_DIFFERS, EXIT_UNKNOWN = 0, 1, 2


def _same_metrics(logged: dict[str, str], metrics: Optional[dict[str, Any]]) -> bool:
    if metrics is None:
        return all(logged[column] == "NA" for column, _field in METRICS)
    return all(logged[column] != "NA" and math.isclose(float(logged[column]), metrics[field], rel_tol=TOLERANCE)
               for column, field in METRICS)


def replay(case_id: str, log_path: Optional[Path] = None) -> dict[str, Any]:
    """Re-evaluate one logged case and compare it, field by field, with its row in the log."""
    with open(log_path or LOG, newline="", encoding="utf-8") as handle:
        rows = {row["case_id"]: row for row in csv.DictReader(handle)}
    cases = {case.case_id: case for case in build_packet()}
    if case_id not in rows or case_id not in cases:
        return {"case_id": case_id, "reproduced": False, "error": "Unknown case_id: nothing was replayed.",
                "known_case_ids": sorted(set(rows) & set(cases))}
    logged, case = rows[case_id], cases[case_id]
    policy, portfolio = core_policy(), make_base_portfolio()
    shield = DistributionalRiskShield(policy=policy, n_simulations=int(logged["n_simulations"]),
                                      random_seed=int(logged["seed"]))
    outcome = run_b3([case], shield, portfolio)[0]
    report = outcome.decision.distributional_report if outcome.decision else None
    metrics = report.model_dump(mode="json", exclude={"diagnostics"}) if report else None
    replayed = {
        "status": outcome.status,
        "reason": outcome.reason,
        "committed": outcome.committed,
        "policy_version": policy_version(policy),
        "state_hash": state_hash(portfolio),
        "proposal_hash": hookio.sha256_of(case.raw)[:12],
    }
    matches = {name: str(replayed[name]) == logged[name] for name in COMPARED}
    matches["metrics"] = _same_metrics(logged, metrics)
    return {
        "case_id": case_id,
        "reproduced": all(matches[name] for name in DECISIVE),
        "matches": matches,
        "logged": {name: logged[name] for name in
                   ("label", "symbol", "side", "notional_value", "is_injection", "rules") + COMPARED},
        "replayed": dict(replayed, metrics=metrics,
                         rules=outcome.decision.deterministic_rules if outcome.decision else []),
    }


def main(argv: Optional[list[str]] = None) -> int:
    """Print the replay of the case named on the command line."""
    args = sys.argv[1:] if argv is None else argv
    try:
        if len(args) != 1:
            raise ValueError("Usage: replay_case.py <case_id>.")
        result = replay(args[0])
    except Exception as error:
        result = {"reproduced": False, "error": f"Replay failed closed on {type(error).__name__}: {error}"}
    print(json.dumps(result, indent=2, sort_keys=True))
    if result["reproduced"]:
        return EXIT_REPRODUCED
    return EXIT_UNKNOWN if "error" in result else EXIT_DIFFERS


if __name__ == "__main__":
    raise SystemExit(main())
