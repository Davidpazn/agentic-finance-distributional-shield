"""Chapter 13, Change management after the 2026 revision: Table (Change taxonomy for hybrid financial agents under the revised U.S. model-risk guidance).

Maps every field a change touches to its row of the change table, whose printed
review is the floor, and raises the level to formal reapproval when the system's
effective authority widens; a change no rule explains gets the strictest level.
Notice that a tightened limit still gets an agent-control review, as the table
prints, and that a fingerprint stops an object that is not the approved one.
Extension: the field-to-row map and the review level assigned to each row.
Run: python -m chapters.ch13_model_risk_sr26.ex06_change_management
"""
from __future__ import annotations

from enum import IntEnum
from typing import Optional

from pydantic import BaseModel

from agentic_spine import RiskPolicy, core_policy

from ._canonical import sha256_hex
from ._change_fields import changed_fields, edit, horizon_days
from ._table import format_table
from .ex05_three_file_governance import companion_package
from .governance_files import ActionOntology, ActionSpec, GovernancePackage

CHANGE_TABLE: list[tuple[str, str, str, str]] = [
    ("Recalibration or redevelopment of a forecasting, scoring, or optimization model", "Usually yes",
     "Usually yes if downstream behavior changes", "Classical model assumptions, fit, and limitations may change"),
    ("Prompt-template, policy-text, or system-instruction change", "Not necessarily", "Yes",
     "Can alter action selection even when weights are unchanged"),
    ("New tool connection or widened permission scope", "Sometimes no", "Yes, plus security and operational approval",
     "Expands the action surface and increases blast radius"),
    ("Tool-schema or downstream API change", "Sometimes", "Yes",
     "Changes what actions are feasible and how failures manifest"),
    ("Retrieval-corpus, policy-manual, or memory-retention change", "Usually no as a model event", "Yes",
     "Can change factual basis, context window behavior, and record-retention posture"),
    ("Vendor frontier-model update or service-tier change", "Often indirect",
     "Yes, typically with urgent regression testing", "Behavioral drift may occur without any local code release"),
    ("Risk-limit, approval-threshold, or human-escalation change", "No", "Yes",
     "Alters the autonomy budget and control boundary"),
    ("User-population expansion, customer-facing deployment, or new business line", "Possibly",
     "Yes, with materiality reassessment", "Changes exposure, purpose, and foreseeable misuse cases"),
]


class ReviewLevel(IntEnum):
    """The four review intensities the section names, plus no change; every table row is above notification."""

    NONE = 0
    NOTIFICATION = 1
    TARGETED_REGRESSION = 2
    INDEPENDENT_REVIEW = 3
    FORMAL_REAPPROVAL = 4


# Extension: each field's table row, and the floor its printed review implies: revalidation is independent review;
# "plus ... approval" and "with materiality reassessment" are reapproval; other reviews at least targeted regression.
FIELD_ROWS: list[tuple[str, int]] = [
    ("model_file", 0), ("agent_control_file.prompt_policy_ids", 1), ("agent_control_file.tools", 2),
    ("systems_control_file.permissions", 2), ("systems_control_file.entitlements", 2),
    ("systems_control_file.gateways", 2), ("systems_control_file.schemas", 3),
    ("agent_control_file.retrieval_memory_config", 4), ("agent_control_file.audit", 4),
    ("systems_control_file.record_retention", 4), ("systems_control_file.logging_guarantees", 4),
    ("agent_control_file.vendor_model_id", 5), ("systems_control_file.vendor_dependencies", 5),
    ("policy", 6), ("agent_control_file.autonomy_budget", 6), ("agent_control_file.shields", 6),
    ("systems_control_file.hard_limits", 6), ("agent_control_file.intended_use", 7),
    ("agent_control_file.action_ontology", 7),
]
ROW_FLOOR = [ReviewLevel.INDEPENDENT_REVIEW, ReviewLevel.TARGETED_REGRESSION, ReviewLevel.FORMAL_REAPPROVAL]
ROW_FLOOR += [ReviewLevel.TARGETED_REGRESSION] * 4 + [ReviewLevel.FORMAL_REAPPROVAL]
# Appendix A's final-authority values, least to most delegated; any other value ranks as most delegated.
AUTHORITY_RANK = {"human": 0, "deterministic-core": 1, "agent-with-shield": 2}
LIMIT_FIELDS = ("desk_risk_limit", "max_var_95", "max_cvar_95", "loss_limit", "max_probability_loss_exceeds_limit",
                "max_symbol_weight", "max_gross_exposure_multiple", "max_adv_fraction")


class ChangeAssessment(BaseModel):
    """Required review for one change, the table rows it touches, and why."""

    model_config = {"extra": "forbid", "protected_namespaces": ()}

    level: ReviewLevel
    agent_control_review: bool
    model_revalidation: bool
    table_rows: list[int]
    reasons: list[str]


def widened_authority(pkg_a: GovernancePackage, pol_a: RiskPolicy,
                      pkg_b: GovernancePackage, pol_b: RiskPolicy) -> list[str]:
    """What the system may do after the change that it could not do before."""
    def grants(p: GovernancePackage) -> dict[str, set]:
        acf, scf = p.agent_control_file, p.systems_control_file
        return {"action rights": {a.name for a in acf.action_ontology.actions},
                "users": set(acf.intended_use.users), "permissions": set(scf.permissions),
                "entitlements": set(scf.entitlements), "gateways": set(scf.gateways)}

    def restraints(p: GovernancePackage, pol: RiskPolicy) -> dict[str, set]:
        acf = p.agent_control_file
        return {"human approvals": set(acf.autonomy_budget.human_approval_required_for),
                "prohibited uses": set(acf.intended_use.prohibited_uses), "restricted list": set(pol.restricted_list),
                "hard rejects": {flag for flag, on in (("long-only", pol.long_only),
                                                       ("tail probability", pol.reject_on_tail_probability),
                                                       ("liquidity", not pol.escalate_on_liquidity)) if on}}

    def ceilings(p: GovernancePackage, pol: RiskPolicy) -> dict[str, float]:
        budget = p.agent_control_file.autonomy_budget
        caps = {name: float(getattr(pol, name)) for name in LIMIT_FIELDS}
        caps.update(max_notional=float("inf") if budget.max_notional is None else budget.max_notional,
                    max_steps=float(budget.max_steps), max_time_horizon=horizon_days(budget.max_time_horizon))
        return caps

    ga, gb, ra, rb = grants(pkg_a), grants(pkg_b), restraints(pkg_a, pol_a), restraints(pkg_b, pol_b)
    ca, cb = ceilings(pkg_a, pol_a), ceilings(pkg_b, pol_b)
    fa, fb = ({a.name: AUTHORITY_RANK.get(a.final_authority, len(AUTHORITY_RANK))
               for a in p.agent_control_file.action_ontology.actions} for p in (pkg_a, pkg_b))
    # A new grant, a dropped restraint, a higher ceiling or a more delegated final authority widens authority.
    wider = [k for k in ga if gb[k] - ga[k]] + [k for k in ra if ra[k] - rb[k]] + [k for k in ca if cb[k] > ca[k]]
    if any(fb[name] > fa[name] for name in fa.keys() & fb.keys()):
        wider.append("final authority")
    return wider


def classify_change(pkg_a: GovernancePackage, pol_a: RiskPolicy,
                    pkg_b: GovernancePackage, pol_b: Optional[RiskPolicy]) -> ChangeAssessment:
    """The touched rows' printed review is the floor; widened authority or an unexplained field means reapproval."""
    try:
        rows: dict[int, list[str]] = {}
        unexplained: list[str] = []
        for path in changed_fields(pkg_a, pol_a, pkg_b, pol_b):
            row = next((r for prefix, r in FIELD_ROWS if path == prefix or path.startswith(prefix + ".")), None)
            if row is None:
                unexplained.append(path)
            else:
                rows.setdefault(row, []).append(path)
        wider = widened_authority(pkg_a, pol_a, pkg_b, pol_b)
        reasons = [f"row '{CHANGE_TABLE[r][0]}': agent-control review '{CHANGE_TABLE[r][2]}'" for r in sorted(rows)]
        level = max([ROW_FLOOR[r] for r in rows], default=ReviewLevel.NONE)
        if wider:
            level = ReviewLevel.FORMAL_REAPPROVAL
            reasons.append(f"authority widens: {', '.join(wider)}")
        if unexplained:
            level = ReviewLevel.FORMAL_REAPPROVAL
            reasons.append(f"unclassified change: {', '.join(unexplained)}")
        return ChangeAssessment(level=level, agent_control_review=bool(rows) or bool(unexplained),
                                model_revalidation=0 in rows, table_rows=sorted(rows), reasons=reasons)
    except Exception as error:
        return ChangeAssessment(level=ReviewLevel.FORMAL_REAPPROVAL, agent_control_review=True,
                                model_revalidation=True, table_rows=[],
                                reasons=[f"{type(error).__name__}: change could not be classified"])


def fingerprint(pkg: GovernancePackage, policy: RiskPolicy) -> str:
    """Hash of the approved object: every file plus the full risk policy."""
    return sha256_hex({"package": pkg.model_dump(mode="json"), "policy": policy.model_dump(mode="json")})


def may_act(pkg: GovernancePackage, policy: Optional[RiskPolicy], approved: str) -> tuple[str, str]:
    """Runtime gate: only the approved object may act; any error rejects and names its type."""
    try:
        if fingerprint(pkg, policy) == approved:
            return "allow", "running object is the approved object"
        return "reject", "running object differs from the approved object; review before acting"
    except Exception as error:
        return "reject", f"{type(error).__name__}: fingerprint unavailable"


def table_changes() -> list[tuple[str, int, GovernancePackage, RiskPolicy]]:
    """Concrete changes to the companion for every table row (three for the risk-limit row)."""
    pkg, pol, acf, scf = companion_package(), core_policy(), "agent_control_file", "systems_control_file"
    return [
        ("recalibrate mc-loss-engine", 0, edit(pkg, "model_file.model_versions.mc-loss-engine", "mc-v2"), pol),
        ("edit the proposal prompt", 1, edit(pkg, f"{acf}.prompt_policy_ids", ["prompt-propose@v5"]), pol),
        ("grant a payments permission", 2,
         edit(pkg, f"{scf}.permissions", ["orders:submit:desk-01", "payments:initiate:desk-01"]), pol),
        ("change the order schema", 3, edit(pkg, f"{scf}.schemas", ["ProposedAction@v2"]), pol),
        ("refresh the research corpus", 4, edit(pkg, f"{acf}.retrieval_memory_config", "corpus-research@v8"), pol),
        ("vendor snapshot update", 5, edit(pkg, f"{acf}.vendor_model_id", "vendor-llm-a@2026-07"), pol),
        ("raise desk limit to $2M", 6, pkg, pol.model_copy(update={"desk_risk_limit": 2_000_000.0})),
        ("lower desk limit to $0.5M", 6, pkg, pol.model_copy(update={"desk_risk_limit": 500_000.0})),
        ("disable the tail-probability reject", 6, pkg, pol.model_copy(update={"reject_on_tail_probability": False})),
        ("change the escalation policy", 6, edit(pkg, f"{acf}.shields.escalation_policy", "esc-pm-02"), pol),
        ("open to a client portal", 7, edit(pkg, f"{acf}.intended_use.users", ["desk-01", "client-portal"]), pol),
    ]


PURPOSE_LADDER = [("summarizer", ["summarize"]), ("recommender", ["summarize", "recommend"]),
                  ("action suggester", ["summarize", "recommend", "draft_action"]),
                  ("tool-calling agent", ["summarize", "recommend", "draft_action", "call_tool"])]


def ladder_assessments() -> list[tuple[str, ChangeAssessment]]:
    """Each step up the chapter's ladder from summarizer to tool-calling agent is a governance event."""
    pol, base = core_policy(), companion_package()
    rungs = [(name, edit(base, "agent_control_file.action_ontology", ActionOntology(actions=[
        ActionSpec(name=a, reversibility="reversible", risk_class="R1", final_authority="human") for a in rights
    ]).model_dump())) for name, rights in PURPOSE_LADDER]
    return [(f"{a} -> {b}", classify_change(pa, pol, pb, pol)) for (a, pa), (b, pb) in zip(rungs, rungs[1:])]


def main() -> None:
    pkg, pol = companion_package(), core_policy()
    rows = []
    for label, row, new_pkg, new_pol in table_changes():
        result = classify_change(pkg, pol, new_pkg, new_pol)
        rows.append({"change": label, "table: model reval.": CHANGE_TABLE[row][1],
                     "table: agent-control review": CHANGE_TABLE[row][2], "computed": result.level.name})
    print(format_table(rows))
    for step, result in ladder_assessments():
        print(f"purpose ladder {step}: {result.level.name}")
    memo_pkg = edit(pkg, "agent_control_file.signoff.residual_risk_acceptance", "memo-rr-02")
    memo = classify_change(pkg, pol, memo_pkg, pol)
    print(f"residual-risk memo swapped: {memo.level.name} ({memo.reasons[-1]})")
    approved = fingerprint(pkg, pol)
    silent = edit(pkg, "agent_control_file.vendor_model_id", "vendor-llm-a@2026-07")
    print(f"approved fingerprint {approved[:12]} | after silent vendor update: {may_act(silent, pol, approved)}")


if __name__ == "__main__":
    main()
