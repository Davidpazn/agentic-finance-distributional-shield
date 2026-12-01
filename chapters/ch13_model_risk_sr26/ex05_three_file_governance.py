"""Chapter 13, A three-file governance architecture for agentic finance: Principle (Three-file governance for hybrid financial agents).

Documents the companion stack in a model file, an agent control file and a
systems control file, then lints the package: each component in exactly one file
the text allows, cross-links that resolve, the four named owners, and an owner
with the printed role for every part of the tuple. Notice that a single "AI model"
memo fails. Extensions: the placement map, the governing file per tuple part, and
the synthetic owners, ids and periods.
Run: python -m chapters.ch13_model_risk_sr26.ex05_three_file_governance
"""
from __future__ import annotations

from datetime import date
from typing import Any

from agentic_spine import ActionType, ProposedAction, core_policy
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, VALIDATOR_VERSION, policy_version

from ._canonical import sha256_hex
from ._table import format_table
from .ex01_scope_decomposition import GOVERNANCE_REVIEW, Component, ComponentKind, classify, companion_stack
from .governance_files import (
    ActionOntology, ActionSpec, AgentControlFile, Audit, AutonomyBudget, GovernancePackage, IntendedUse, ModelFile,
    NamedOwners, Shields, Signoff, SystemsControlFile, Tools, TupleOwner, Validation,
)

FILES = ("model_file", "agent_control_file", "systems_control_file")

# Extension: the files the text allows per scope-table row. Mixed rows accept either file the text names:
# memory and retrieval sit in the agent control file, logs and vendor dependencies in the systems control file,
# human approval in the agent control file and incident response in the systems control file.
_MODEL, _AGENT, _SYSTEMS = {"model_file"}, {"agent_control_file"}, {"systems_control_file"}
KIND_TO_FILES: dict[ComponentKind, set[str]] = {
    ComponentKind.QUANT_FORECASTER: _MODEL, ComponentKind.NONGEN_CLASSIFIER: _MODEL,
    ComponentKind.LLM_SUMMARIZER: _AGENT, ComponentKind.AGENTIC_PLANNER: _AGENT,
    ComponentKind.DETERMINISTIC_CONTROL: _SYSTEMS, ComponentKind.DATA_STORE: _AGENT | _SYSTEMS,
    ComponentKind.VENDOR_ENDPOINT: _AGENT | _SYSTEMS, ComponentKind.HUMAN_CONTROL: _AGENT | _SYSTEMS,
}

# "Mapping back to A" as printed: model owners for rho and pi, control owners for Pi and E, risk owners for M and J.
TUPLE_OWNER_ROLE = {"rho": "model owner", "pi": "model owner", "Pi": "control owner", "E": "control owner",
                    "M": "risk owner", "J": "risk owner"}
# Extension: the file governing each part in the companion stack. Role and governing file are separate attributes.
TUPLE_GOVERNING_FILE = {"rho": "model_file", "pi": "agent_control_file", "Pi": "systems_control_file",
                        "E": "systems_control_file", "M": "systems_control_file", "J": "agent_control_file"}
TUPLE_OWNER_IDS = {"rho": "owner-model-01", "pi": "owner-model-02", "Pi": "owner-ctrl-01", "E": "owner-ctrl-01",
                   "M": "owner-risk-01", "J": "owner-risk-01"}


def companion_package() -> GovernancePackage:
    """The shield companion in three files; owners, ids and periods are synthetic."""
    limits = policy_version(core_policy())
    return GovernancePackage(
        agent_id="agent-exec-01", agent_version="1.0.0",
        owners=NamedOwners(business_owner="owner-desk-01", technical_owner="owner-tech-01",
                           control_owner="owner-ctrl-01", approval_authority="committee-01"),
        tuple_owners={part: TupleOwner(role=role, owner=TUPLE_OWNER_IDS[part], governing_file=TUPLE_GOVERNING_FILE[part])
                      for part, role in TUPLE_OWNER_ROLE.items()},
        model_file=ModelFile(
            component_ids=["risk-covariance", "mc-loss-engine"],
            model_versions={"risk-covariance": "synthetic-v1", "mc-loss-engine": f"mc-{DEFAULT_N_SIMS}-{DEFAULT_SEED}"},
            purpose="loss distribution of the book after a proposed trade",
            theory="multivariate normal or Student-t daily returns under a fixed covariance",
            assumptions=["zero-mean daily returns", "static covariance"], data="agentic_spine.market synthetic book",
            developmental_testing="seed stability of VaR and CVaR", limitations=["no regime switching"],
            validation="val-report-01", monitoring="VaR backtest exceptions", inventory_id="inv-mrm-0007"),
        agent_control_file=AgentControlFile(
            component_ids=["llm-trade-proposer", "vendor-llm-endpoint", "pm-escalation"],
            intended_use=IntendedUse(description="propose single-name trades for shield review", users=["desk-01"],
                                     prohibited_uses=["restricted symbols", "client communication", "limit changes"]),
            tools=Tools(registry_ref="tools-v3"),
            action_ontology=ActionOntology(actions=[
                ActionSpec(name=a.value, reversibility="irreversible", risk_class="R3",
                           final_authority="agent-with-shield") for a in ActionType]),
            autonomy_budget=AutonomyBudget(max_steps=1, max_notional=core_policy().desk_risk_limit,
                                           max_time_horizon="1d", human_approval_required_for=["shield escalate"]),
            shields=Shields(rule_set_version=limits, escalation_policy="esc-pm-01"),
            prompt_policy_ids=["prompt-propose@v4"], retrieval_memory_config="corpus-research@v7; no memory",
            vendor_model_id="vendor-llm-a@2026-03",
            audit=Audit(log_schema_version=VALIDATOR_VERSION, replay_procedure="replay_b3", retention_period="7y"),
            validation=Validation(benchmark_recovery="execution-spine B0-B3", red_team_report="rt-01",
                                  shadow_mode_report="shadow-01"),
            signoff=Signoff(approvals=["committee-01"], residual_risk_acceptance="memo-rr-01"),
            legal_review_date=date(2026, 6, 2),
            legal_calendar_assumption="EU AI Act general application 2026-08-02; Digital Omnibus 2027-12-02 "
                                      "(Annex III stand-alone), 2028-08-02 (product-integrated); designed to the "
                                      "stricter standard now"),
        systems_control_file=SystemsControlFile(
            component_ids=["shield-gates", "restricted-list-gate", "proposal-schema", "audit-log"],
            schemas=[f"ProposedAction@{sha256_hex(sorted(ProposedAction.model_fields))[:12]}"],  # field names: stable
            gateways=["order-gateway-01"], permissions=["orders:submit:desk-01"], entitlements=["desk-01:trade"],
            hard_limits=limits, logging_guarantees="append-only, hash-chained (ex08)", record_retention="7y",
            incident_response="runbook-ir-01", vendor_dependencies=["vendor-llm-endpoint"],
            service_health="health-01", business_continuity="bcp-01"))


def lint(package: GovernancePackage, components: list[Component]) -> list[str]:
    """Findings that block approval; an empty list means the package is approvable."""
    findings: list[str] = []
    files = {name: set(getattr(package, name).component_ids) for name in FILES}
    for decision in map(classify, components):
        cid, found = decision.component_id, [name for name in FILES if decision.component_id in files[name]]
        if decision.kind is None or decision.control_regime == GOVERNANCE_REVIEW:
            findings.append(f"{cid}: unclassified, cannot be placed")
        elif not found:
            findings.append(f"{cid}: in no file (out of scope is not out of governance)")
        elif len(found) > 1:
            findings.append(f"{cid}: documented in {' and '.join(found)}")
        elif found[0] not in KIND_TO_FILES[decision.kind]:
            findings.append(f"{cid}: belongs in {' or '.join(sorted(KIND_TO_FILES[decision.kind]))}, found in {found[0]}")
    known = {c.component_id for c in components}
    findings += [f"{cid}: in {name} but not in the inventory" for name in FILES for cid in sorted(files[name] - known)]
    mf, acf, scf = package.model_file, package.agent_control_file, package.systems_control_file
    if set(mf.model_versions) != set(mf.component_ids):
        findings.append("cross-link: model file versions do not match its models")
    if acf.shields.rule_set_version != scf.hard_limits:
        findings.append("cross-link: shield rule set differs from the systems file's hard limits")
    findings += [f"cross-link: vendor dependency {v} is not documented in any file"
                 for v in scf.vendor_dependencies if not any(v in ids for ids in files.values())]
    findings += [f"named owner missing: {role}" for role, who in package.owners if not who.strip()]
    findings += [f"tuple part unknown: {part}" for part in sorted(set(package.tuple_owners) - set(TUPLE_OWNER_ROLE))]
    for part, role in TUPLE_OWNER_ROLE.items():
        entry = package.tuple_owners.get(part)
        if entry is None or not entry.owner.strip():
            findings.append(f"tuple owner missing: {part} ({role})")
        elif entry.role != role or entry.governing_file not in FILES:
            findings.append(f"tuple owner of {part}: role must be '{role}' and the file one of the three")
    return findings


def review(data: dict[str, Any], components: list[Component]) -> list[str]:
    """Parse then lint raw package data; a package that cannot be parsed or linted fails closed."""
    try:
        return lint(GovernancePackage.model_validate(data), components)
    except Exception as error:
        return [f"{type(error).__name__}: package cannot be reviewed"]


def single_model_memo(package: GovernancePackage) -> GovernancePackage:
    """The anti-pattern: every component documented as if the agent were only a model."""
    every = [c.component_id for c in companion_stack()]
    return package.model_copy(update={
        "model_file": package.model_file.model_copy(update={"component_ids": every}),
        "agent_control_file": package.agent_control_file.model_copy(update={"component_ids": []}),
        "systems_control_file": package.systems_control_file.model_copy(update={"component_ids": []}),
        "owners": package.owners.model_copy(update={"control_owner": ""}),
    })


def main() -> None:
    package, components = companion_package(), companion_stack()
    print(format_table([{"file": name.replace("_", " "), "components": ", ".join(getattr(package, name).component_ids)}
                        for name in FILES]))
    print()
    print(format_table([{"part": part, "owner role (as printed)": role,
                         "governing file": package.tuple_owners[part].governing_file.replace("_", " "),
                         "owner": package.tuple_owners[part].owner} for part, role in TUPLE_OWNER_ROLE.items()]))
    print(f"\ncompanion package: {len(review(package.model_dump(), components))} findings")
    memo = review(single_model_memo(package).model_dump(), components)
    print(f'single "AI model" memo: {len(memo)} findings')
    for finding in memo:
        print(f"  {finding}")


if __name__ == "__main__":
    main()
