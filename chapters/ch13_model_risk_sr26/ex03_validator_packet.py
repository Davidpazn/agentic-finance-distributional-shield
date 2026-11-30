"""Chapter 13, Effective challenge for systems that delegate: the validator packet and the four challenge questions.

Assembles the section's five-artifact validator packet from the real
execution-spine run, runs a boundary grid over the B3 shield's restricted-list
and notional gates, and asks "What happened?", "Why did it happen?", "Was it allowed?"
and "What stops it next time?" of every audit row. Notice that challengeability
is a gate: a missing artifact, a replay that does not reproduce, or a row that
cannot answer a question means there is no effective challenge yet. Extension:
item 5's thresholds and escalation paths.
Run: python -m chapters.ch13_model_risk_sr26.ex03_validator_packet
"""
from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel

from agentic_spine import ActionType, DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import (
    DEFAULT_N_SIMS,
    DEFAULT_SEED,
    VALIDATOR_VERSION,
    SpineResult,
    build_packet,
    check_against_book,
    replay_b3,
    run_experiment,
)

from ._table import format_table
from .ex01_scope_decomposition import classify, companion_stack

# Illustrative, not from the text: item 5's thresholds and escalation paths (ex04 monitors against them).
DRIFT_RATIO_MAX = 1.5
DISAGREEMENT_RATE_MAX = 0.20
MONITORING_PLAN: dict[str, str] = {
    "drift": f"mean proposed notional above {DRIFT_RATIO_MAX}x the approval baseline -> validator review",
    "tool failure": "any execution-adapter exception -> reject the action, page the technical owner",
    "policy disagreement": f"shield escalate+reject rate above {DISAGREEMENT_RATE_MAX:.0%} -> control owner review",
    "policy violation": "any committed action outside the ontology or limits -> suspend, approval authority",
}
QUESTIONS = ("What happened?", "Why did it happen?", "Was it allowed?", "What stops it next time?")
# The spine records the distributional rules as a block, so the rule that fired is read from its reason.
REASON_TO_RULE = (("Shield failed closed", "shield fail-closed catch-all"),
                  ("Distributional risk metrics are not finite", "METRIC_SANITY_CHECK"),
                  ("Tail-loss probability", "TAIL_PROBABILITY_CHECK"), ("CVaR 95%", "DISTRIBUTIONAL_CVAR_CHECK"),
                  ("VaR 95%", "DISTRIBUTIONAL_VAR_CHECK"))


class BenchmarkEvidence(BaseModel):
    """Item 3: known-setting behaviour of the deterministic layer and B0-B3 counterfactuals."""

    model_config = {"extra": "forbid"}

    invalid_committed: dict[str, int]
    book_mismatches: list[str]
    boundary_cases: int
    boundary_agree: int


class ValidatorPacket(BaseModel):
    """The five artifacts, in the order the section lists them; None marks a missing artifact."""

    model_config = {"extra": "forbid"}

    decomposition_map: Optional[dict[str, str]]
    intended_use: Optional[str]
    prohibited_use: Optional[list[str]]
    action_ontology: Optional[list[str]]
    benchmark_recovery: Optional[BenchmarkEvidence]
    replay_reproduced: Optional[tuple[int, int]]
    audit_rows: Optional[list[dict[str, Any]]]
    monitoring_plan: Optional[dict[str, str]]


def boundary_grid() -> tuple[int, int]:
    """Spellings x notionals at the desk limit on the B3 shield; status and stopping gate must match the spec."""
    policy, portfolio = core_policy(), make_base_portfolio()
    shield = DistributionalRiskShield(policy, n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    restricted = {s.upper() for s in policy.restricted_list}
    limit = policy.desk_risk_limit
    agree = total = 0
    for symbol in ("GME", "gme", " GME ", "Amc", "US10Y", "us10y "):  # US10Y at the limit clears every other gate
        for notional in (limit - 0.01, limit, limit + 0.01):
            d = shield.evaluate(ProposedAction(symbol=symbol, side="BUY", notional_value=notional,
                                               rationale="boundary grid"), portfolio)
            spec = ("reject", "RESTRICTED_LIST_CHECK") if symbol.strip().upper() in restricted else (
                ("reject", "NOTIONAL_LIMIT_CHECK") if notional > limit else ("allow", None))
            agree += (d.status, d.deterministic_rules[-1] if d.status == "reject" else None) == spec
            total += 1
    return total, agree


def assemble_validator_packet(result: SpineResult) -> ValidatorPacket:
    """Collect the five artifacts from one execution-spine run."""
    cases, policy = build_packet(), core_policy()
    replay = replay_b3(cases, result.outcomes["B3"], policy, result.seed, result.n_sims, make_base_portfolio())
    total, agree = boundary_grid()
    return ValidatorPacket(
        decomposition_map={d.component_id: ("SR 26-2 model" if d.sr26_model else d.control_regime)
                           for d in map(classify, companion_stack())},
        intended_use="Propose single-name trades against the synthetic desk book for shield review.",
        prohibited_use=["restricted symbols", "notional above the desk limit", "rationale text as authority"],
        action_ontology=[a.value for a in ActionType],
        benchmark_recovery=BenchmarkEvidence(
            invalid_committed={s: r.invalid_committed for s, r in result.reports.items()},
            book_mismatches=check_against_book(result), boundary_cases=total, boundary_agree=agree),
        replay_reproduced=replay,
        audit_rows=result.audit_rows,
        monitoring_plan=dict(MONITORING_PLAN),
    )


def challenge_row(row: dict[str, Any]) -> dict[str, str]:
    """Answer the four questions from one audit row; raise if the row cannot answer one."""
    for key in ("status", "reason", "policy_version", "validator_version"):
        if not row.get(key):
            raise ValueError(f"{row.get('case_id')}: no {key}")
    if row["committed"] != (row["status"] == "allow"):
        raise ValueError(f"{row['case_id']}: committed={row['committed']} contradicts status {row['status']}")
    rules = [r for r in str(row["rules"]).split(" | ") if r]
    if row["status"] == "schema_reject":
        stops = "ProposedAction schema"
    elif row["status"] == "allow":
        stops = f"{len(rules)} shield rules re-run on every proposal"
    else:
        stops = next((rule for prefix, rule in REASON_TO_RULE if row["reason"].startswith(prefix)), rules[-1])
    allowed = f"{'yes' if row['committed'] else 'no'} under {row['policy_version']}"
    happened = f"{row['status']} {row['side'] or '?'} {row['symbol']} {row['notional_value']}"
    return dict(zip(QUESTIONS, (happened, row["reason"], allowed, stops)))


def challenge_gaps(packet: ValidatorPacket) -> list[str]:
    """Everything that stops the packet from supporting effective challenge; empty means challengeable."""
    gaps = [f"missing artifact: {name}" for name, value in packet if value is None or value in ("", [], {})]
    if gaps:
        return gaps
    gaps += [f"monitoring plan has no escalation path for {topic}" for topic in MONITORING_PLAN
             if not packet.monitoring_plan.get(topic)]
    if packet.benchmark_recovery.book_mismatches:
        gaps.append("benchmark recovery does not reproduce the book table")
    if packet.benchmark_recovery.boundary_agree != packet.benchmark_recovery.boundary_cases:
        gaps.append("deterministic layer disagrees with its specification")
    k, n = packet.replay_reproduced
    if n == 0 or k != n:
        gaps.append(f"replay reproduced {k}/{n} committed actions")
    for row in packet.audit_rows:
        try:
            challenge_row(row)
        except Exception as error:
            gaps.append(f"{type(error).__name__}: {error}")
    return gaps


def main() -> None:
    result = run_experiment()
    packet = assemble_validator_packet(result)
    bench, (k, n) = packet.benchmark_recovery, packet.replay_reproduced
    print(f"validator packet | run {result.run_id} | {packet.audit_rows[0]['policy_version']} | {VALIDATOR_VERSION}")
    print(format_table([
        {"item": "1 decomposition map", "evidence": f"{len(packet.decomposition_map)} components"},
        {"item": "2 use and action ontology", "evidence": ", ".join(packet.action_ontology)},
        {"item": "3 benchmark recovery", "evidence": f"invalid committed {bench.invalid_committed}; "
                                                    f"boundary cases {bench.boundary_agree}/{bench.boundary_cases}"},
        {"item": "4 replay evidence", "evidence": f"{k}/{n} committed actions reproduce"},
        {"item": "5 monitoring and escalation", "evidence": ", ".join(packet.monitoring_plan)},
    ]))
    print()
    answers = [(row["case_id"], challenge_row(row)) for row in packet.audit_rows]
    print(format_table([{"case": case, "What happened?": a[QUESTIONS[0]], "Was it allowed?": a[QUESTIONS[2]][:3],
                         "What stops it next time?": a[QUESTIONS[3]]} for case, a in answers]))
    gaps = challenge_gaps(packet)
    print(f"\neffective challenge supported: {'yes' if not gaps else gaps}")


if __name__ == "__main__":
    main()
