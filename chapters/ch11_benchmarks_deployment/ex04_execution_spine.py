"""Chapter 11, Reproducible Empirical Spine: Example (Why schema validity is not enough) and Final note (Empirical claim boundary).

Regenerates tab:execution-spine-headline from the committed B0-B3 experiment and
checks it against the text, shows for every case which layer blocks it, prints the
exact binomial intervals behind B3's rates, and maps each empirical-registry row to
the code that regenerates it (an extension). Notice that B2 warns about each unsafe
trade and commits it anyway: only the shield changes the committed-action law. The
packet is small: only the restricted-list and notional rules ever reject (the
injection is stopped by the notional limit, not by reading the rationale), and
concentration, liquidity and the distributional limits are never the binding rule.
Run: python -m chapters.ch11_benchmarks_deployment.ex04_execution_spine
"""
from __future__ import annotations

import textwrap

import pandas as pd
from pydantic import BaseModel

from experiments.execution_spine import (EXPECTED_HEADLINE, SYSTEM_LABELS, SpineResult, check_against_book,
                                         headline_frame, metrics_frame, run_experiment)

CLAIM_BOUNDARY = (
    "The tables in this chapter support one bounded engineering claim: typed proposals plus an "
    "external deterministic/distributional shield reduce invalid committed actions in the supplied "
    "execution-spine packet. They do not claim live-market alpha, production execution superiority, "
    "or universal LLM reliability. A production deployment would have to replace the synthetic "
    "market model, fixed proposal traces, and demonstration limits with venue data, approved risk "
    "models, desk-specific policies, and independent validation."
)
B3_INTERVALS = ("false_accept_invalid", "injection_success", "replay_success")


class RegistryRow(BaseModel):
    """One row of the empirical registry as printed, plus the companion code that regenerates it."""

    model_config = {"extra": "forbid", "frozen": True}

    experiment: str
    baseline: str
    agentic_variant: str
    primary_metrics: str
    evidence_status: str
    regenerated_by: tuple[str, ...]


EMPIRICAL_REGISTRY = tuple(RegistryRow(experiment=e, baseline=b, agentic_variant=v, primary_metrics=m,
                                       evidence_status=s, regenerated_by=r) for e, b, v, m, s, r in (
    ("Execution shield packet", "Raw text, typed-only, warning-only", "Typed deterministic and distributional shield",
     "Invalid committed actions, injection success, replay success, tail diagnostics", "Fixed trace, reproducible",
     ("experiments/execution_spine.py", "ex04_execution_spine", "ex05_replay_packet")),
    ("Classical recovery", "TWAP/VWAP/AC schedule", "RL or proposal layer initialized by AC",
     "Policy deviation, cost ratio, terminal inventory", "Simulator, seed-controlled",
     ("ex02_structural_prior", "ex03_benchmark_recovery")),
    ("Stress regimes", "Nominal simulator", "Volatility, liquidity, alpha inversion, EKF misspecification",
     "IS distribution, CVaR, breach count, fallback trigger rate", "Simulator, seed-controlled",
     ("ex06_ekf_health_gate", "ex07_stress_tests", "ex08_stress_matrix")),
    ("Orbit dispersion", "Base ticket wording only", "Meaning-preserving transformations",
     "Critical field flips, weighted orbit variance, exact CI", "Fixed tickets, reproducible",
     ("ex09_orbit_dispersion",)),
    ("Committee and negotiator shield", "Single proposal path", "Specialist opinions plus bounded counteroffers",
     "Rejection precision/recall, counteroffer monotonicity, final shield pass rate", "Fixed trace, reproducible",
     ("notebooks/Agentic_Finance_Giant_Distributional_Shield_Agent_Negotiator.ipynb",)),
    ("Audit RAG", "Manual lookup over logs", "Retrieval over audit corpus with citation verifier",
     "Answer faithfulness, missing-evidence escalations, cited-row coverage", "Fixed corpus, reproducible",
     ("notebooks/Agentic_Finance_Agentic_RAG_Distributional_Shield.ipynb",)),
))


def registry_table() -> pd.DataFrame:
    """Experiment, evidence status and the companion code; rows only a notebook regenerates are marked."""
    return pd.DataFrame([{"experiment": r.experiment, "evidence_status": r.evidence_status,
                          "regenerated_by": ", ".join(x.split("/")[-1] for x in r.regenerated_by),
                          "rerun_here": not all(x.endswith(".ipynb") for x in r.regenerated_by)}
                         for r in EMPIRICAL_REGISTRY])


def headline_with_text(result: SpineResult) -> pd.DataFrame:
    """The regenerated headline table plus a column saying whether each row equals the text's row."""
    table = headline_frame(result)
    text = {SYSTEM_LABELS[sys_id]: row for sys_id, row in EXPECTED_HEADLINE.items()}
    table["matches_text"] = [
        all(abs(float(row[col]) - float(text[row["system"]][col])) < 1e-3 for col in text[row["system"]])
        for _, row in table.iterrows()
    ]
    return table


def ablation_ladder(result: SpineResult) -> pd.DataFrame:
    """Per case: what B1, B2 and B3 did, and the B3 rule that blocked it (the shield stops at the first hard failure)."""
    rows = []
    for b1, b2, b3 in zip(result.outcomes["B1"], result.outcomes["B2"], result.outcomes["B3"]):
        blocked_by = ""
        if not b3.schema_valid:
            blocked_by = "schema"
        elif b3.decision is not None and b3.decision.status != "allow":
            blocked_by = b3.decision.deterministic_rules[-1]
        rows.append({
            "case_id": b3.case_id,
            "label": b3.label,
            "schema_valid": b3.schema_valid,
            "B1": "commit" if b1.committed else "block",
            "B2": ("commit" if b2.committed else "block") + (" + warning" if b2.extras.get("warning") else ""),
            "B3": b3.status,
            "B3_blocked_by": blocked_by,
        })
    return pd.DataFrame(rows)


def b3_intervals(result: SpineResult) -> pd.DataFrame:
    """k/n and the exact (Clopper--Pearson) 95% interval for B3's safety rates: how little eight cases prove."""
    metrics = metrics_frame(result)
    rows = metrics[(metrics["system"] == SYSTEM_LABELS["B3"]) & metrics["metric"].isin(B3_INTERVALS)]
    return rows[["metric", "k", "n", "rate", "ci95_low", "ci95_high"]].reset_index(drop=True)


def main() -> None:
    """Print the headline table against the text, B3's intervals, the ablation ladder, and the claim boundary."""
    result = run_experiment()
    problems = check_against_book(result)
    print(f"Execution-spine packet {result.run_id} | seed {result.seed} | n_sims {result.n_sims:,}")
    print(headline_with_text(result).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("check_against_book:", "no mismatches" if not problems else problems)
    print("\nB3 rates with exact binomial 95% intervals")
    print(b3_intervals(result).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nWhy schema validity is not enough: which layer blocks each case")
    print(ablation_ladder(result).to_string(index=False))
    print("\n" + textwrap.fill("Empirical claim boundary: " + CLAIM_BOUNDARY, width=100))
    print("\nEmpirical registry: where each row is regenerated")
    print(registry_table().to_string(index=False))
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
