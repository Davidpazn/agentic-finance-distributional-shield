"""Appendix A, Agent Control File Template: Compact machine-readable skeleton and Review cadence (with OP4, OP12, OP13).

The printed skeleton becomes typed models loaded from a JSON system of record, and a gate that runs
before the shield: no signed, version-matched control file, no action. Notice that the agent's
delegated budget can be narrower than the desk's risk limit, and that the default action comes from
the file, never from the model (an extension: the printed skeleton has no field for it).
Run: python -m chapters.appA_technical_appendices.ex05_agent_control_file
"""
from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, ValidationError

from agentic_spine import (
    DistributionalRiskShield, PortfolioState, ProposedAction, RiskPolicy, core_policy, make_base_portfolio)
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, build_packet, policy_version
from chapters.appA_technical_appendices.control_file import (
    CONTROL_FILE, AgentControlFile, AgentControlFileWithFallback, AutonomyBudget, Owners, amended, load_control_file)

SEVERITY = {"allow": 0, "escalate": 1, "reject": 2}
ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")  # YYYY-MM-DD only: date.fromisoformat accepts more on Python 3.11+


INVISIBLE_LETTERS = {"ᅟ", "ᅠ", "ㅤ", "ﾠ"}  # Hangul fillers: letters that print as nothing


def _has_text(text: str) -> bool:
    """A memo counts only if it holds a visible letter or digit; blank or invisible characters do not."""
    return any(ch.isalnum() and ch not in INVISIBLE_LETTERS for ch in text)


def _iso_day(text: str) -> date:
    """A calendar date written YYYY-MM-DD; anything else raises ValueError, on every Python version."""
    if not ISO_DAY.fullmatch(text):
        raise ValueError(f"not a YYYY-MM-DD date: {text!r}")
    return date.fromisoformat(text)
ENVIRONMENT_RANK = {"dev": 0, "shadow": 1, "limited-production": 2, "production": 3}


class Session(BaseModel):
    """Authority already consumed in this session, from a simulated clock."""

    model_config = {"extra": "forbid", "frozen": True}

    steps_taken: int = 0
    elapsed: timedelta = timedelta(0)


class Outcome(BaseModel):
    """Route, the gate's and the shield's verdicts, reasons, and the action taken if the proposal is not."""

    model_config = {"extra": "forbid"}

    route: Literal["allow", "escalate", "reject"]
    gate: Optional[str] = None
    shield: Optional[str] = None
    reasons: list[str]
    default_action: Optional[str] = None


def signoff_problems(control: AgentControlFile) -> list[str]:
    """Signed means a dated approval from every owner role and a non-blank residual-risk memo.

    The skeleton has no field that binds an approval to a release, so the dates are checked for form only.
    """
    approved = set()
    for entry in control.signoff.approvals:
        role, _, day = entry.partition("/")
        try:
            _iso_day(day)
            approved.add(role)
        except ValueError:
            continue
    problems = [f"no dated approval from the {role} owner" for role in Owners.model_fields if role not in approved]
    memo = control.signoff.residual_risk_acceptance
    return problems + ([] if _has_text(memo) else ["no residual-risk acceptance memo"])


def control_file_gate(proposal: ProposedAction, control: AgentControlFile, policy: RiskPolicy,
                      session: Session) -> tuple[str, list[str]]:
    """Checks before the shield: environment, sign-off, pinned shield, action ontology, autonomy budget (OP4, OP12)."""
    rejects = signoff_problems(control)
    escalations: list[str] = []
    environment, budget = control.system.environment, control.autonomy_budget
    if environment in ("dev", "shadow"):
        rejects.append(f"{environment} environment records proposals but executes none")
    if control.shields.rule_set_version != policy_version(policy):
        rejects.append(f"control file pins shield {control.shields.rule_set_version}, running {policy_version(policy)}")
    spec = next((a for a in control.action_ontology.actions if a.name == proposal.action_type.value), None)
    if spec is None or spec.final_authority == "deterministic-core":
        rejects.append(f"{proposal.action_type.value} is not an action this agent may propose")
    if budget.max_notional is not None and proposal.notional_value > budget.max_notional:
        rejects.append(f"notional {proposal.notional_value:,.0f} above the autonomy budget {budget.max_notional:,.0f}")
    if session.steps_taken >= budget.max_steps or session.elapsed >= budget.max_time_horizon:
        rejects.append("autonomy budget exhausted (steps or time horizon)")
    if spec is not None and (spec.final_authority == "human"
                             or {spec.reversibility, spec.risk_class} & set(budget.human_approval_required_for)):
        escalations.append(f"{spec.name} requires human approval")
    if environment == "limited-production":
        escalations.append("limited production: every action needs human approval")
    return ("reject" if rejects else "escalate" if escalations else "allow"), rejects + escalations


def default_action(control: AgentControlFile) -> Optional[str]:
    """OP13: the stored default action; the printed skeleton has no field for one."""
    return control.fallback.default_action if isinstance(control, AgentControlFileWithFallback) else None


def govern(raw: dict[str, Any], load: Callable[[], AgentControlFile], policy: RiskPolicy, book: PortfolioState,
           shield: DistributionalRiskShield, session: Session = Session()) -> Outcome:
    """Control file, contract, gate, then shield; the most severe route wins (nothing bypasses the shield)."""
    try:
        control = load()
        if not isinstance(control, AgentControlFile):
            raise TypeError(f"loader returned {type(control).__name__}")
    except Exception as error:  # fail closed: no usable control file, no action
        return Outcome(route="reject", reasons=[f"control file unusable: {type(error).__name__}"])
    try:
        proposal = ProposedAction(**raw)
    except ValidationError as error:
        return Outcome(route="reject", reasons=[f"schema: {error.error_count()} errors"],
                       default_action=default_action(control))
    try:
        gate, reasons = control_file_gate(proposal, control, policy, session)
    except Exception as error:  # fail closed: a gate that cannot decide rejects
        gate, reasons = "reject", [f"control-file gate failed closed: {type(error).__name__}"]
    decision = shield.evaluate(proposal, book)
    route = max(gate, decision.status, key=SEVERITY.__getitem__)
    reasons += [] if decision.status == "allow" else [decision.reason]
    return Outcome(route=route, gate=gate, shield=decision.status, reasons=reasons,
                   default_action=default_action(control) if route == "reject" else None)


def material_changes(old: AgentControlFile, new: AgentControlFile) -> list[str]:
    """Review cadence triggers visible in the skeleton; model, prompt and corpus changes arrive as a new release."""
    def notional(b: AutonomyBudget) -> float:
        return float("inf") if b.max_notional is None else b.max_notional
    ob, nb = old.autonomy_budget, new.autonomy_budget
    old_actions = {a.name: a for a in old.action_ontology.actions}
    checks = {
        "new release identifier": new.system.version != old.system.version,
        "changed shield predicate": new.shields.rule_set_version != old.shields.rule_set_version,
        "tool-schema or tool-permission change": new.tools != old.tools,
        "expanded autonomy budget": (nb.max_steps > ob.max_steps or nb.max_time_horizon > ob.max_time_horizon
                                     or notional(nb) > notional(ob)
                                     or not set(ob.human_approval_required_for) <= set(nb.human_approval_required_for)),
        "widened permissions": bool(
            set(new.intended_use.users) - set(old.intended_use.users)
            or set(old.intended_use.prohibited_uses) - set(new.intended_use.prohibited_uses)
            or set(new.substrate_allocation.llm_boundary_roles) - set(old.substrate_allocation.llm_boundary_roles)
            or any(a.name not in old_actions or (a.final_authority == "agent-with-shield"
                                                 and old_actions[a.name].final_authority != a.final_authority)
                   for a in new.action_ontology.actions)
            or ENVIRONMENT_RANK[new.system.environment] > ENVIRONMENT_RANK[old.system.environment]),
    }
    return [name for name, changed in checks.items() if changed]


def _approval_dates(control: AgentControlFile) -> dict[str, date]:
    """Each owner role's approval date, from the printed "<owner/date>" entries."""
    dates = {}
    for entry in control.signoff.approvals:
        role, _, day = entry.partition("/")
        try:
            dates[role] = _iso_day(day)
        except ValueError:
            continue
    return dates


def review_problems(old: AgentControlFile, new: AgentControlFile) -> list[str]:
    """Every material change, a new release included, needs a new version and a fresh sign-off.

    Fresh means every owner re-approves with a date later than that owner's previous approval, so a
    memo-only change, a partial re-sign or back-dated approvals do not count.
    """
    changes = material_changes(old, new)
    if not changes:
        return []
    problems = [] if "new release identifier" in changes else ["material change without a new version"]
    before, after = _approval_dates(old), _approval_dates(new)
    fresh = all(role in after and (role not in before or after[role] > before[role]) for role in Owners.model_fields)
    return problems + ([] if fresh else ["material change without fresh sign-off"])


def main() -> None:
    policy, book = core_policy(), make_base_portfolio()
    shield = DistributionalRiskShield(policy, n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    control = load_control_file()
    print(f"Control file {control.system.name} {control.system.version} ({control.system.environment}) | shield "
          f"{control.shields.rule_set_version} | autonomy budget USD {control.autonomy_budget.max_notional:,.0f}")
    print(f"{'case':<31}{'gate':<9}{'shield':<9}{'route':<9}first reason")
    for case in build_packet():
        out = govern(case.raw, load_control_file, policy, book, shield)
        print(f"{case.case_id:<31}{out.gate or '-':<9}{out.shield or '-':<9}{out.route:<9}{(out.reasons or [''])[0]}")
    def under(variant: AgentControlFile, case_index: int = 0) -> Outcome:
        return govern(build_packet()[case_index].raw, lambda: variant, policy, book, shield)

    graduated = [f"{env} {under(amended(control, 'system', environment=env)).route}" for env in ENVIRONMENT_RANK]
    print("\nGraduated autonomy, safe-aapl-buy: " + ", ".join(graduated))
    missing = govern(build_packet()[0].raw, lambda: load_control_file(CONTROL_FILE.with_name("missing.json")),
                     policy, book, shield)
    print(f"Fail closed, safe-aapl-buy: unsigned -> {under(amended(control, 'signoff', approvals=[])).route}, "
          f"other shield pinned -> {under(amended(control, 'shields', rule_set_version='other@0')).route}, "
          f"missing file -> {missing.route}")
    with_fallback = AgentControlFileWithFallback.model_validate(
        {**control.model_dump(), "fallback": {"default_action": "hold"}})
    print(f"Default action after a reject: printed skeleton -> {under(control, 5).default_action}, "
          f"fallback extension -> {under(with_fallback, 5).default_action}")
    candidate = amended(amended(control, "autonomy_budget", max_notional=500_000.0),
                        "substrate_allocation", llm_boundary_roles=["extract", "propose", "draft"])
    print(f"Review cadence, notional budget x4 and a draft role: {material_changes(control, candidate)} -> "
          f"{review_problems(control, candidate)}")


if __name__ == "__main__":
    main()
