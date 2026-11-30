"""Chapter 15, Migration Roadmap: From Promptware to Production: the six phases and the migration decision matrix.

The phases become a typed ladder whose exit criteria quote the text; nontrivial autonomy
stays blocked until Phase 4 has exited, and Phase 6 is the narrow envelope for deploying
before the full stack exists. Notice that missing evidence counts as "not done", never "done".
Run: python -m chapters.ch15_practitioner_playbook.ex01_migration_roadmap
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel

from agentic_spine import RiskPolicy, core_policy


class MigrationPhase(BaseModel):
    """One rung of the roadmap: exit criteria quote the text; the entry wording is this example's."""

    model_config = {"extra": "forbid"}

    number: int
    name: str
    entry: str
    exit_criteria: dict[str, str]


PHASES: list[MigrationPhase] = [
    MigrationPhase(number=1, name="Enumerate Tasks", entry="a first-generation prototype exists", exit_criteria={
        "tasks_enumerated": "every sub-task the system performs is written down as a separate row",
        "deterministic_spec_assessed": "each row asks whether a deterministic specification exists"}),
    MigrationPhase(number=2, name="Type the Interfaces", entry="Phase 1 exited", exit_criteria={
        "intent_objects": "structured intent objects", "approval_objects": "approval objects",
        "result_objects": "result objects", "error_objects": "error objects",
        "no_free_form_messages": "free-form internal messages replaced with schemas"}),
    MigrationPhase(number=3, name="Externalize Memory and Authority", entry="Phase 2 exited", exit_criteria={
        "state_in_systems_of_record": "persistent state moved into systems of record",
        "tools_bound_to_identities": "tool calls bound to service identities and workflow permissions",
        "llm_cannot_invent_authority": "the LLM can request but not invent authority"}),
    MigrationPhase(number=4, name="Insert Shields and Observability", entry="Phase 3 exited", exit_criteria={
        "validators": "explicit validators", "feasibility_filters": "feasibility filters",
        "risk_limits": "risk limits", "causal_logging": "causal logging"}),
    MigrationPhase(number=5, name="Narrow the Residual LLM Role", entry="Phase 4 exited", exit_criteria={
        "residual_role_narrowed": "extract, draft, triage, translate, explain, and defer when uncertain"}),
]
RESIDUAL_LLM_ROLES = frozenset({"extract", "draft", "triage", "translate", "explain", "defer"})
AUTONOMY_PHASE = 4  # "Only once these exist should any nontrivial autonomy be considered."


def phase_reached(evidence: dict[str, bool]) -> int:
    """Highest phase whose exit criteria, and those of every earlier phase, are evidenced."""
    reached = 0
    for phase in PHASES:
        if not all(evidence.get(key) is True for key in phase.exit_criteria):
            break
        reached = phase.number
    return reached


def nontrivial_autonomy_permitted(evidence: dict[str, bool]) -> bool:
    """Autonomy is considered only after Phase 4 (shields and observability) has exited."""
    return phase_reached(evidence) >= AUTONOMY_PHASE


def residual_role_violations(llm_roles: set[str]) -> list[str]:
    """LLM roles that remain after decomposition but are outside the Phase 5 residual set."""
    return sorted(llm_roles - RESIDUAL_LLM_ROLES)


class MigrationRow(BaseModel):
    """One row of the migration decision matrix, as printed."""

    model_config = {"extra": "forbid"}

    current_use: str
    migrate: Literal["Yes", "Maybe", "Keep"]
    urgency: Literal["Critical", "High", "Medium", "Low"]
    target_substrate: str


MIGRATION_MATRIX: list[MigrationRow] = [
    MigrationRow(current_use=u, migrate=m, urgency=g, target_substrate=t) for u, m, g, t in [
    ("Extracting fields from emails", "Yes", "High", "Parser + regex + validation"),
    ("Classifying customer intent", "Maybe", "Medium", "Small classifier + fallback"),
    ("Drafting client responses", "Yes", "High", "Templates + human review"),
    ("Routing tickets to desks", "Yes", "Critical", "Rule engine + escalation"),
    ("Summarizing research", "Keep", "Low", "LLM + citation validator"),
    ("Explaining trade rationale", "Keep", "Low", "LLM + structured template"),
    ("Approving exceptions", "Yes", "Critical", "Workflow + dual control"),
    ("Detecting fraud patterns", "Maybe", "Medium", "Statistical models + LLM for edge cases"),
    ]]
_URGENCY_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}


def migration_queue(matrix: list[MigrationRow]) -> list[MigrationRow]:
    """Phase 1 work plan: rows marked "Yes", most urgent first (stable within an urgency)."""
    return sorted((row for row in matrix if row.migrate == "Yes"), key=lambda row: _URGENCY_ORDER[row.urgency])


class MinimumViableGovernance(BaseModel):
    """Phase 6: the deployment envelope when the full stack does not exist yet."""

    model_config = {"extra": "forbid"}

    horizon_steps: Optional[int] = None
    notional_cap: Optional[float] = None
    irreversible_requires_human: Optional[bool] = None
    causal_logging: Optional[bool] = None
    sunset_days: Optional[int] = None
    red_team_before_live_capital: Optional[bool] = None


MVG_MAX_STEPS = 3      # "one to three steps"
MVG_SUNSET_DAYS = 90   # "often around ninety days"
# Illustrative, not from the text: the text says only "very small ... relative to the smallest relevant limit".
MVG_MAX_NOTIONAL_FRACTION = 0.01


def smallest_relevant_limit(policy: RiskPolicy) -> float:
    """The tightest dollar limit in the spine policy (one reading: notional, VaR, CVaR and loss limits alike)."""
    return min(policy.desk_risk_limit, policy.max_var_95, policy.max_cvar_95, policy.loss_limit)


def mvg_violations(envelope: MinimumViableGovernance, policy: RiskPolicy) -> list[str]:
    """Each Phase 6 condition that is breached or unanswered (an unanswered one fails closed)."""
    limit = MVG_MAX_NOTIONAL_FRACTION * smallest_relevant_limit(policy)
    checks = {
        f"horizon <= {MVG_MAX_STEPS} steps":
            envelope.horizon_steps is not None and 1 <= envelope.horizon_steps <= MVG_MAX_STEPS,
        f"notional <= ${limit:,.0f}": envelope.notional_cap is not None and 0 <= envelope.notional_cap <= limit,
        "human confirms every irreversible action": envelope.irreversible_requires_human is True,
        "causal logging of prompts, tools, retrievals, outputs, approvals": envelope.causal_logging is True,
        f"sunset review within {MVG_SUNSET_DAYS} days":
            envelope.sunset_days is not None and 0 < envelope.sunset_days <= MVG_SUNSET_DAYS,
        "red-team before live capital": envelope.red_team_before_live_capital is True,
    }
    return [name for name, ok in checks.items() if not ok]


# Illustrative, not from the text: a prototype that has finished Phase 3 but lacks causal logging.
DEMO_EVIDENCE = {key: True for phase in PHASES[:4] for key in phase.exit_criteria} | {"causal_logging": False}
DEMO_PILOTS = {
    "pilot-a": MinimumViableGovernance(horizon_steps=3, notional_cap=500.0, irreversible_requires_human=True,
                                       causal_logging=True, sunset_days=90, red_team_before_live_capital=True),
    "pilot-b": MinimumViableGovernance(horizon_steps=5, notional_cap=500.0, irreversible_requires_human=True,
                                       causal_logging=True, red_team_before_live_capital=True),
}


def main() -> None:
    """Print the phase ladder, the Phase 1 migration queue and two Phase 6 envelope checks."""
    print("Phase ladder for the demo prototype")
    for phase in PHASES:
        missing = [key for key in phase.exit_criteria if DEMO_EVIDENCE.get(key) is not True]
        print(f"  {phase.number}. {phase.name:<34} {'exited' if not missing else 'missing: ' + ', '.join(missing)}")
    print(f"  phase reached = {phase_reached(DEMO_EVIDENCE)}; nontrivial autonomy permitted = "
          f"{nontrivial_autonomy_permitted(DEMO_EVIDENCE)}")
    print("\nPhase 1 migration queue (rows marked Yes, most urgent first)")
    for row in migration_queue(MIGRATION_MATRIX):
        print(f"  {row.urgency:<9} {row.current_use:<31} -> {row.target_substrate}")
    print("\nPhase 6 minimum viable governance")
    for pilot_id, envelope in DEMO_PILOTS.items():
        violations = mvg_violations(envelope, core_policy())
        print(f"  {pilot_id}: {'within envelope' if not violations else 'blocked: ' + '; '.join(violations)}")


if __name__ == "__main__":
    main()
