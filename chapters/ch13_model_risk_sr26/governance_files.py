"""Chapter 13, A three-file governance architecture for agentic finance: the three files as contracts.

The model file, agent control file and systems control file of the Principle
(Three-file governance for hybrid financial agents), with each file's fields in
the order its paragraph lists them. Where the agent control file overlaps the
Appendix A skeleton, the appendix key names are used as printed.
Used by ex05 (lint), ex06 (change control) and ex07 (legal currency); not run on its own.
"""
from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel


class _Strict(BaseModel):
    # Fields such as model_versions are book vocabulary, not Pydantic API; older Pydantic warns without this.
    model_config = {"extra": "forbid", "protected_namespaces": ()}


class ModelFile(_Strict):
    """(i) In-scope quantitative models: the classical model-risk objects."""

    component_ids: list[str]
    model_versions: dict[str, str]
    purpose: str
    theory: str
    assumptions: list[str]
    data: str
    developmental_testing: str
    limitations: list[str]
    validation: str
    monitoring: str
    inventory_id: str


class IntendedUse(_Strict):
    """Appendix key `intended_use`."""

    description: str
    users: list[str]
    prohibited_uses: list[str]


class ActionSpec(_Strict):
    """One entry of appendix key `action_ontology.actions`."""

    name: str
    reversibility: str
    risk_class: str
    final_authority: str


class ActionOntology(_Strict):
    """Appendix key `action_ontology`."""

    actions: list[ActionSpec]


class AutonomyBudget(_Strict):
    """Appendix key `autonomy_budget`; it carries the human-approval requirements."""

    max_steps: int
    max_notional: Optional[float]
    max_time_horizon: str
    human_approval_required_for: list[str]


class Tools(_Strict):
    """Appendix key `tools` (the tool registry)."""

    registry_ref: str


class Shields(_Strict):
    """Appendix key `shields` (the escalation points)."""

    rule_set_version: str
    escalation_policy: str


class Audit(_Strict):
    """Appendix key `audit` (the replay instructions)."""

    log_schema_version: str
    replay_procedure: str
    retention_period: str


class Validation(_Strict):
    """Appendix key `validation` (red-team findings among them)."""

    benchmark_recovery: str
    red_team_report: str
    shadow_mode_report: str


class Signoff(_Strict):
    """Appendix key `signoff` (residual-risk acceptance)."""

    approvals: list[str]
    residual_risk_acceptance: str


class AgentControlFile(_Strict):
    """(ii) Delegated, language-mediated or autonomy-bearing behaviour: the boundary instrument."""

    component_ids: list[str]
    intended_use: IntendedUse
    tools: Tools
    action_ontology: ActionOntology
    autonomy_budget: AutonomyBudget
    shields: Shields
    prompt_policy_ids: list[str]  # the chapter's "prompt or policy identifiers"; no appendix key
    retrieval_memory_config: str  # the chapter's "retrieval and memory configuration"; no appendix key
    vendor_model_id: str  # the vendor-exposed model identifier or snapshot (Agent Audit Trail section)
    audit: Audit
    validation: Validation
    signoff: Signoff
    legal_review_date: date  # Calibration box (Legal-currency date): record the review date here
    legal_calendar_assumption: str  # EU AI Act section: record the legal-calendar assumption here


class SystemsControlFile(_Strict):
    """(iii) Deterministic software, entitlements, logging, safeguards (PRA section: deterministic-control file)."""

    component_ids: list[str]
    schemas: list[str]
    gateways: list[str]
    permissions: list[str]
    entitlements: list[str]
    hard_limits: str
    logging_guarantees: str
    record_retention: str
    incident_response: str
    vendor_dependencies: list[str]
    service_health: str
    business_continuity: str


class NamedOwners(_Strict):
    """The four roles a financial agent needs even when one person holds several."""

    business_owner: str
    technical_owner: str
    control_owner: str
    approval_authority: str


class TupleOwner(_Strict):
    """Owner of one part of the tuple: the role as "Mapping back to A" prints it, and its governing file."""

    role: str
    owner: str
    governing_file: str


class GovernancePackage(_Strict):
    """One agent's three linked files, its named owners, and an owner for each part of the tuple."""

    agent_id: str
    agent_version: str
    owners: NamedOwners
    tuple_owners: dict[str, TupleOwner]
    model_file: ModelFile
    agent_control_file: AgentControlFile
    systems_control_file: SystemsControlFile
