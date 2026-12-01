"""Appendix A, Agent Control File Template: Compact machine-readable skeleton.

The printed pseudo-YAML skeleton as typed Pydantic models, every section, key and order as in the
listing. Extensions: the OP13 fallback (a stored default action the skeleton has no key for), and
human_approval_required_for narrowed from free-text conditions to reversibility and risk classes so
a gate can evaluate it. Notice that an unknown key, environment or authority invalidates the file.
Run: python -m chapters.appA_technical_appendices.control_file
"""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, model_validator

CONTROL_FILE = Path(__file__).parent / "control_files" / "execution_agent.json"
Reversibility = Literal["reversible", "externally-visible", "irreversible"]
RiskClass = Literal["R0", "R1", "R2", "R3", "R4"]


class _Section(BaseModel):
    """Every section forbids keys the listing does not print."""

    model_config = {"extra": "forbid"}


class System(_Section):
    """system: name, release identifier and deployment environment."""

    name: str
    version: str
    environment: Literal["dev", "shadow", "limited-production", "production"]


class Owners(_Section):
    """owners: an opaque id per accountable role."""

    # model_risk is the printed key; pydantic < 2.10 reserves the model_ prefix unless told otherwise.
    model_config = {"extra": "forbid", "protected_namespaces": ()}

    business: str
    technical: str
    model_risk: str
    compliance: str


class IntendedUse(_Section):
    """intended_use: the business process, its users and the blocked uses."""

    description: str
    users: list[str]
    prohibited_uses: list[str]


class Action(_Section):
    """One typed action with its reversibility, risk class and final authority."""

    name: str
    reversibility: Reversibility
    risk_class: RiskClass
    final_authority: Literal["human", "deterministic-core", "agent-with-shield"]


class ActionOntology(_Section):
    """action_ontology: the actions that exist at all."""

    actions: list[Action] = Field(min_length=1)


class AutonomyBudget(_Section):
    """autonomy_budget: steps, notional and time the agent may consume."""

    max_steps: int = Field(ge=0)
    max_notional: Optional[float] = Field(ge=0.0)  # "amount or none"
    max_time_horizon: timedelta
    human_approval_required_for: list[Union[Reversibility, RiskClass]]  # extension: printed as "<condition>"


class SubstrateAllocation(_Section):
    """substrate_allocation: which substrate owns which task."""

    deterministic_core: list[str]
    classical_models: list[str]
    llm_boundary_roles: list[Literal["extract", "draft", "summarize", "classify", "propose"]]
    human_judgment: list[str]


class Tools(_Section):
    """tools: registry, sandbox and egress references."""

    registry_ref: str
    sandbox_profile: str
    egress_policy: str


class Shields(_Section):
    """shields: the shield rule-set version this file was approved against."""

    rule_set_version: str
    escalation_policy: str


class Validation(_Section):
    """validation: the evidence reports behind deployment."""

    benchmark_recovery: str
    red_team_report: str
    shadow_mode_report: str


class Audit(_Section):
    """audit: log schema, replay procedure and retention."""

    log_schema_version: str
    replay_procedure: str
    retention_period: str


class ChangeManagement(_Section):
    """change_management: what forces a review, and how to roll back."""

    material_change_triggers: list[str]
    rollback_plan: str


class Signoff(_Section):
    """signoff: dated owner approvals and the residual-risk memo."""

    approvals: list[str]  # "<owner/date>"
    residual_risk_acceptance: str


class AgentControlFile(_Section):
    """The printed skeleton: every section, key and order as in the listing."""

    system: System
    owners: Owners
    intended_use: IntendedUse
    action_ontology: ActionOntology
    autonomy_budget: AutonomyBudget
    substrate_allocation: SubstrateAllocation
    tools: Tools
    shields: Shields
    validation: Validation
    audit: Audit
    change_management: ChangeManagement
    signoff: Signoff


class Fallback(_Section):
    """Extension: the stored default action (OP13)."""

    default_action: str


class AgentControlFileWithFallback(AgentControlFile):
    """Extension for OP13: the skeleton plus a stored, pre-approved, deterministic default action."""

    fallback: Fallback

    @model_validator(mode="after")
    def default_action_is_deterministic(self) -> "AgentControlFileWithFallback":
        spec = next((a for a in self.action_ontology.actions if a.name == self.fallback.default_action), None)
        if spec is None or spec.final_authority != "deterministic-core" or spec.reversibility != "reversible":
            raise ValueError("fallback.default_action must be a reversible deterministic-core action in the ontology.")
        return self


def load_control_file(path: Path = CONTROL_FILE, model: type = AgentControlFile) -> AgentControlFile:
    """Parse and validate a system-of-record file (the printed model, or the fallback extension); errors propagate."""
    return model.model_validate(json.loads(path.read_text())["agent_control_file"])


def amended(control: AgentControlFile, section: str, **changes: Any) -> AgentControlFile:
    """A re-validated copy with some keys of one section changed (a new candidate version)."""
    data = control.model_dump()
    data[section] = {**data[section], **changes}
    return type(control).model_validate(data)


def main() -> None:
    control = load_control_file()
    print(f"{CONTROL_FILE.name}: {control.system.name} {control.system.version} ({control.system.environment})")
    for section in AgentControlFile.model_fields:
        print(f"  {section:<22}{', '.join(type(getattr(control, section)).model_fields)}")


if __name__ == "__main__":
    main()
