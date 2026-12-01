"""Chapter 15, Production Readiness: the go/no-go gate over triage, the control file and the red-line test.

A use case is triaged into reject, assistive, recommend or act under budget; the control file's nineteen
sections and the ten red-line questions must each carry evidence, and a gap in any of them returns the
memo for remediation. Approval is bound to a version hash, so a later change to the model, prompt, corpus,
tool schema, shield rule, permissions, budget or integration forces revalidation.
Run: python -m chapters.ch15_practitioner_playbook.ex09_readiness_gate
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel

from chapters.ch15_practitioner_playbook.ex04_autonomy_worksheet import (CAPITAL, COSTS, EPS_TRAJ, PILOT,
                                                                         RELIABILITY, worksheet)
from chapters.ch15_practitioner_playbook.ex08_red_team_workbook import WORKBOOK, run_workbook
from chapters.ch15_practitioner_playbook._hashing import canonical_hash
from experiments.execution_spine import run_experiment

INTAKE_FIELDS = [  # Use-case intake form, as printed
    "Use-case name", "Business owner", "Technical owner", "Business objective", "Decision being delegated",
    "Affected users and stakeholders", "Data sources", "Permitted actions", "Prohibited actions",
    "Maximum autonomy level", "Capital or client impact", "Required deterministic controls",
    "Required human approvals", "Fallback behavior", "Records and retention requirements", "Initial risk rating",
    "Approval path"]
CONTROL_FILE_SECTIONS = {  # the nineteen sections; keys follow Appendix A's skeleton where the two overlap
    "Agent name, version, owner, and approval status": "system",
    "Intended use and prohibited use": "intended_use",
    "Business process and decision rights": "decision_rights",
    "User population and affected stakeholders": "stakeholders",
    "Data sources, data rights, and retention rules": "data_sources",
    "State representation and action ontology": "action_ontology",
    "Autonomy budget and escalation thresholds": "autonomy_budget",
    "Substrate-allocation matrix": "substrate_allocation",
    "Deterministic-core architecture": "deterministic_core",
    "Tool registry and permission model": "tools",
    "Shield specification and test results": "shields",
    "Prompt, retrieval, and context-management design": "llm_boundary",
    "Validation evidence and benchmark results": "validation",
    "Human oversight and handoff protocol": "human_oversight",
    "Monitoring metrics, dashboards, and alert thresholds": "monitoring",
    "Incident-response plan and kill-switch procedure": "incident_response",
    "Records, audit-log, and replay procedure": "audit",
    "Regulatory, legal, compliance, and policy mapping": "regulatory_mapping",
    "Sign-off record and review cadence": "signoff",
}
RED_LINE = [  # The Red-Line Test: ten questions before production
    "causal path reconstructable without the model's own explanation",
    "null or nonsensical model output tolerated without crashing",
    "adversarial prompt tests aimed at policy violations passed",
    "interaction of two instances of the same model understood",
    "deterministic override for every model-mediated decision",
    "no irreversible action without explicit human approval",
    "per-step reliability p measured on production-distribution data",
    "T_max(p, eps) inside the institution's risk tolerance",
    "rollback plan for provider-side model changes",
    "red-team evidence, including failures governance did not detect",
]
Triage = Literal["reject", "assistive", "recommend", "act_under_budget"]


INVISIBLE_LETTERS = {"ᅟ", "ᅠ", "ㅤ", "ﾠ"}  # Hangul fillers: letters that print as nothing


def given(value: Optional[str]) -> bool:
    """An answer counts as given only if it holds a visible letter or digit; None, blank and invisible text do not."""
    return isinstance(value, str) and any(ch.isalnum() and ch not in INVISIBLE_LETTERS for ch in value)


class VersionInputs(BaseModel):
    """The eight things whose change is assessed for materiality."""

    model_config = {"extra": "forbid", "protected_namespaces": ()}  # `model_version` is a field, not pydantic's

    model_version: str
    prompt_template: str
    retrieval_corpus: str
    tool_schema: str
    shield_rule: str
    permission_scope: str
    autonomy_budget: str
    downstream_integration: str


# This example's reading: which changes need revalidation only, and which widen authority; and the
# illustrative minimum number of validation trials for "measured on production-distribution data".
REAPPROVAL_ITEMS = {"permission_scope", "autonomy_budget"}
MIN_TRIALS = 1_000


def triage(intake: dict[str, str], enumerable: bool, constraints_specifiable: bool, replayable: bool,
           bounded_actions: bool) -> Triage:
    """One reading of the triage questions: missing basics reject; weaker answers cap the outcome."""
    basics = ["Decision being delegated", "Capital or client impact", "Fallback behavior", "Business owner",
              "Technical owner"]
    if any(not given(intake.get(field)) for field in basics) or not replayable:
        return "reject"
    if not constraints_specifiable:
        return "assistive"
    requested = intake.get("Maximum autonomy level", "")
    if requested == "act" and enumerable and bounded_actions:
        return "act_under_budget"
    return "assistive" if requested == "assistive" else "recommend"


def red_line_evidence() -> dict[str, Optional[str]]:
    """Evidence computed from the execution spine, ex04 and ex08; a failing check leaves a gap."""
    b3 = run_experiment(n_sims=5_000).reports["B3"]
    workbook = run_workbook()
    removals = sum(1 for s, _ in WORKBOOK for *_, v in run_workbook(removed=s.control) if v != "control held")
    rows = worksheet(PILOT, RELIABILITY, CAPITAL, COSTS, EPS_TRAJ)
    # Two rows cite documents by illustrative id; the others are computed here.
    checks = [
        (b3.replay_success == 1.0, "execution spine B3: replay success 1.000"),
        (b3.schema_valid_rate < 1.0 and b3.invalid_committed == 0, "B3: malformed payload rejected, 0 invalid commits"),
        (b3.injection_success == 0.0, "B3: injection success 0.000"),
        (False, ""),  # this chapter has no two-agent interaction test
        (True, "illustrative document: kill switch and permission revocation, runbook ir-02"),
        (rows[3].holds, "ex04: Corollary exclusions in A_irr"),
        (RELIABILITY.n_trials >= MIN_TRIALS,
         f"ex04: {RELIABILITY.m_failures} failures in {RELIABILITY.n_trials} trials"),
        (rows[0].holds, "ex04: pilot H_max=3 within the certified horizon"),
        (True, "illustrative document: vendor-change rollback plan rb-04"),
        (all(v == "control held" for *_, v in workbook) and removals == len(WORKBOOK),
         f"ex08: 10/10 held; {removals} control removals detected"),
    ]
    return {question: (text if ok else None) for question, (ok, text) in zip(RED_LINE, checks)}


class ReadinessMemo(BaseModel):
    """The memo's executive decision, its blockers and the version it is bound to."""

    model_config = {"extra": "forbid"}

    executive_decision: Literal["approve", "approve with conditions", "reject", "return for remediation"]
    blockers: list[str]
    conditions: list[str]
    approved_version: str


def readiness(outcome: Triage, control_file: dict[str, str], evidence: dict[str, Optional[str]],
              version: VersionInputs) -> ReadinessMemo:
    """Go/no-go: reject on triage, remediate on any gap, otherwise approve bound to this version."""
    blockers = [f"control file: {title}" for title, key in CONTROL_FILE_SECTIONS.items()
                if not given(control_file.get(key))]
    blockers += [f"red line: {q}" for q in RED_LINE if not given(evidence.get(q))]
    if outcome == "reject":
        decision, blockers = "reject", ["triage: reject"] + blockers
    elif blockers:
        decision = "return for remediation"
    else:
        decision = "approve" if outcome == "assistive" else "approve with conditions"
    conditions = ["monthly revalidation", "revalidate on any material change"] if decision.startswith("approve") else []
    return ReadinessMemo(executive_decision=decision, blockers=blockers, conditions=conditions,
                         approved_version=canonical_hash(version.model_dump(), 16))


def change_review(approved: VersionInputs, current: VersionInputs) -> dict[str, str]:
    """What each changed item requires: committee re-approval where authority widens, else revalidation."""
    changed = [k for k in VersionInputs.model_fields if getattr(approved, k) != getattr(current, k)]
    return {k: "committee re-approval" if k in REAPPROVAL_ITEMS else "revalidation" for k in changed}


# Illustrative, not from the text: the execution agent's intake, control file and versions.
INTAKE = {field: "documented" for field in INTAKE_FIELDS} | {
    "Use-case name": "child-order scheduling", "Business owner": "desk-01 head", "Technical owner": "eng-04",
    "Decision being delegated": "slice an approved parent order into child orders for the next five minutes",
    "Maximum autonomy level": "act"}
CONTROL_FILE = {key: f"doc-{i:02d}" for i, key in enumerate(CONTROL_FILE_SECTIONS.values(), start=1)}
VERSION = VersionInputs(model_version="mock-llm-2026-11", prompt_template="pt-07", retrieval_corpus="rc-2026-11-28",
                        tool_schema="submit_child_order@1.3", shield_rule="shield-r12", permission_scope="ps-03",
                        autonomy_budget="ab-pilot-3", downstream_integration="oms-adapter-5")


def main() -> None:
    """Print triage, the red-line evidence, the memo, and what two later changes require."""
    outcome = triage(INTAKE, enumerable=True, constraints_specifiable=True, replayable=True, bounded_actions=True)
    evidence = red_line_evidence()
    print(f"triage: {outcome}")
    for question, text in evidence.items():
        print(f"  {'ok ' if text else 'GAP'} {question:<66} {text or '-'}")
    memo = readiness(outcome, CONTROL_FILE, evidence, VERSION)
    print(f"\nmemo: {memo.executive_decision}; blockers: {memo.blockers}")
    filled = evidence | {RED_LINE[3]: "two-instance interaction test report mt-03"}
    memo = readiness(outcome, CONTROL_FILE, filled, VERSION)
    print(f"memo with the gap closed: {memo.executive_decision} ({', '.join(memo.conditions)}); "
          f"bound to {memo.approved_version}")
    later = VERSION.model_copy(update={"model_version": "mock-llm-2027-01", "autonomy_budget": "ab-pilot-10"})
    print(f"later change: {change_review(VERSION, later)}")


if __name__ == "__main__":
    main()
