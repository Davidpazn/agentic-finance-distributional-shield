"""Pre-trade check for the pre-trade-check skill (Chapter 15, the autonomy gate): report the shield's verdict.

The script asks the shield with the adapter's own configuration and prints one
JSON object: the verdict, the metrics, the limits and each metric as a fraction
of its limit, so that the model never has to divide. It reports and never
executes: no fill, no ticket, no audit row. Exit code 0 means the shield gave a
verdict, 2 means the proposal was not valid.

Run: python -I harness/skills/pre-trade-check/scripts/evaluate_proposal.py '<json proposal>'
"""
from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path
from typing import Any, Optional

if "harness" not in sys.modules:  # run as a script: load the package by path, not through sys.path
    runpy.run_path(str(Path(__file__).resolve().parents[4] / "harness" / "__init__.py"))

from agentic_spine import core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, policy_version, state_hash
from harness.tools import book
from harness.tools.submit_order import evaluate, load_proposal

USAGE = "Usage: evaluate_proposal.py '<json proposal>'."
# Metric in the shield's report, and the limit of the policy it is measured against.
MEASURED = (("var_95", "max_var_95"), ("cvar_95", "max_cvar_95"),
            ("probability_loss_exceeds_limit", "max_probability_loss_exceeds_limit"),
            ("max_symbol_weight_after", "max_symbol_weight"),
            ("gross_exposure_multiple_after", "max_gross_exposure_multiple"),
            ("trade_adv_fraction", "max_adv_fraction"))


def check(source: Any) -> dict[str, Any]:
    """The shield's verdict on one proposal, as plain data."""
    try:
        proposal = load_proposal(source)
    except ValueError as error:
        return {"status": "schema_reject", "reason": str(error), "executed": False}
    decision = evaluate(proposal)
    policy = core_policy()
    limits = policy.model_dump(mode="json")
    # None when a deterministic rule stopped the proposal before the simulation ran.
    report = decision.distributional_report
    metrics = report.model_dump(mode="json", exclude={"diagnostics"}) if report else None
    usage = {"notional_value": proposal.notional_value / limits["desk_risk_limit"]}
    usage.update({name: metrics[name] / limits[limit] for name, limit in MEASURED
                  if metrics and metrics[name] is not None})
    return {
        "status": decision.status,
        "reason": decision.reason,
        "rules_evaluated": decision.deterministic_rules,
        "metrics": metrics,
        "limits": limits,
        "limit_usage": usage,
        "proposal": decision.proposal_payload,
        "proposal_hash": book.proposal_hash(proposal),
        "policy_version": policy_version(policy),
        "state_hash": state_hash(make_base_portfolio()),
        "seed": DEFAULT_SEED,
        "n_simulations": DEFAULT_N_SIMS,
        "executed": False,
    }


def main(argv: Optional[list[str]] = None) -> int:
    """Print the verdict for the proposal given on the command line."""
    args = sys.argv[1:] if argv is None else argv
    result = check(args[0]) if len(args) == 1 else {"status": "schema_reject", "reason": USAGE, "executed": False}
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] in ("allow", "escalate", "reject") else 2


if __name__ == "__main__":
    raise SystemExit(main())
