"""Chapter 13, Materiality, inherent risk, and aggregate exposure: Principle (Materiality follows decision impact, not algorithmic glamour).

Two inventory views over one synthetic set of workflows. The entity view tiers
each workflow from exposure, purpose, reversibility, propagation speed and
fallback independence; sophistication is recorded but carries zero weight, so a
simple limit engine outranks a frontier-model note taker. The dependency view
finds shared services whose joint failure is material even when the workflows
that use them are not. The tier rule is an extension: the text names the drivers,
not a formula.
Run: python -m chapters.ch13_model_risk_sr26.ex02_materiality_aggregate_risk
"""
from __future__ import annotations

from enum import IntEnum
from typing import Optional

from pydantic import BaseModel

from ._table import format_table


class Tier(IntEnum):
    """Ordinal materiality tier."""

    LOW = 0
    MODERATE = 1
    HIGH = 2
    CRITICAL = 3


# Illustrative, not supervisory: the ordinal rule's parameters.
AGGRAVATION_STEP = 1
MATERIAL_TIER = Tier.HIGH
AGGREGATE_FANOUT = 3
AGGREGATE_MIN_MATERIAL = 2


class Workflow(BaseModel):
    """One inventory row; None marks a driver nobody has assessed."""

    model_config = {"extra": "forbid"}

    workflow_id: str
    owner: Optional[str]
    influences: str
    exposure: Optional[Tier]
    purpose: Optional[Tier]
    reversible: Optional[bool]
    fast_propagation: Optional[bool]
    independent_fallback: Optional[bool]
    sophistication: str  # recorded for the inventory; the tier rule never reads it
    failure_mode: str
    stopping_control: str
    depends_on: list[str]


class DependencyRow(BaseModel):
    """Dependency-view row: who shares a service and what their joint failure is worth."""

    model_config = {"extra": "forbid"}

    dependency: str
    dependents: list[str]
    max_dependent_tier: Tier
    material_dependents: int
    aggregate_tier: Tier
    escalate: bool


def materiality_tier(w: Workflow) -> tuple[Tier, str]:
    """Purpose with exposure sets the base; irreversibility, speed or a shared fallback raise it one tier."""
    try:
        drivers = {"exposure": w.exposure, "purpose": w.purpose, "reversible": w.reversible,
                   "fast_propagation": w.fast_propagation, "independent_fallback": w.independent_fallback}
        missing = [name for name, value in drivers.items() if value is None]
        if missing:
            raise ValueError(f"missing input: {', '.join(missing)}")
        aggravated = (not w.reversible) or w.fast_propagation or (not w.independent_fallback)
        base = max(w.exposure, w.purpose)
        return Tier(min(Tier.CRITICAL, base + (AGGRAVATION_STEP if aggravated else 0))), ""
    except Exception as error:
        return Tier.CRITICAL, f"{type(error).__name__}: {error}"


def dependency_view(workflows: list[Workflow]) -> list[DependencyRow]:
    """Aggregate risk: correlation of failure through shared services, not headline importance."""
    tiers = {w.workflow_id: materiality_tier(w)[0] for w in workflows}
    users: dict[str, list[str]] = {}
    for w in workflows:
        for dep in w.depends_on:
            users.setdefault(dep, []).append(w.workflow_id)
    rows = []
    for dep, dependents in sorted(users.items()):
        top = max(tiers[d] for d in dependents)
        material = sum(1 for d in dependents if tiers[d] >= MATERIAL_TIER)
        aggregate = Tier(min(Tier.CRITICAL, top + (1 if len(dependents) >= AGGREGATE_FANOUT else 0)))
        # The evidence table's trigger, plus the portfolio effect of a wide fan-out. Both only grow as
        # dependents are added, so a dependency that covers another escalating one escalates too.
        escalate = material >= AGGREGATE_MIN_MATERIAL or (
            len(dependents) >= AGGREGATE_FANOUT and aggregate >= MATERIAL_TIER)
        rows.append(DependencyRow(dependency=dep, dependents=dependents, max_dependent_tier=top,
                                  material_dependents=material, aggregate_tier=aggregate, escalate=escalate))
    return rows


def inventory_problems(workflows: list[Workflow], registered: set[str]) -> list[str]:
    """Necessary, not sufficient, for fitness: both views can be queried (owners named, services registered)."""
    problems = [f"{w.workflow_id}: no owner" for w in workflows if not w.owner]
    problems += [f"{w.workflow_id}: unregistered dependency {d}"
                 for w in workflows for d in w.depends_on if d not in registered]
    return problems


def board_questions(w: Workflow) -> dict[str, str]:
    """The four questions the chapter puts to boards and senior committees; an unassessed speed is said so."""
    speed = {True: "fast", False: "slow"}.get(w.fast_propagation, "not assessed")
    return {"what the system can influence": w.influences, "what could go wrong": w.failure_mode,
            "how quickly the error can spread": speed, "what control layer stops it": w.stopping_control}


REGISTERED_SERVICES = {"svc-entitlements", "corpus-research", "vendor-llm-a", "svc-positions"}


def synthetic_inventory() -> list[Workflow]:
    """Six workflows of a mid-size institution; ids are opaque, numbers synthetic."""
    t = Tier

    def w(wid: str, influences: str, exposure: Tier, purpose: Tier, reversible: bool, fast: bool,
          independent: bool, sophistication: str, failure: str, stop: str, deps: list[str]) -> Workflow:
        return Workflow(workflow_id=wid, owner=f"owner-{wid[3:]}", influences=influences, exposure=exposure,
                        purpose=purpose, reversible=reversible, fast_propagation=fast,
                        independent_fallback=independent, sophistication=sophistication, failure_mode=failure,
                        stopping_control=stop, depends_on=deps)

    return [
        w("wf-meeting-notes", "internal meeting notes", t.LOW, t.LOW, True, False, True, "frontier LLM",
          "wrong action item", "reader review", ["svc-entitlements", "vendor-llm-a"]),
        w("wf-research-digest", "analyst reading list", t.LOW, t.LOW, True, False, True, "frontier LLM + retrieval",
          "stale summary", "analyst review", ["svc-entitlements", "corpus-research", "vendor-llm-a"]),
        w("wf-client-drafts", "draft client e-mails, sent after review", t.MODERATE, t.MODERATE, True, False, True,
          "frontier LLM", "unsuitable wording", "supervisor sign-off",
          ["svc-entitlements", "corpus-research", "vendor-llm-a"]),
        w("wf-alert-triage", "suspicious-activity escalation queue", t.MODERATE, t.HIGH, True, False, True,
          "gradient-boosted ranker", "true alert ranked low", "second-line sampling", ["corpus-research"]),
        w("wf-hedge-agent", "hedges on the desk book", t.HIGH, t.HIGH, False, True, True,
          "frontier LLM + Monte-Carlo VaR", "oversized hedge", "distributional shield",
          ["vendor-llm-a", "corpus-research", "svc-positions"]),
        w("wf-shield-gates", "every order on the desk book", t.HIGH, t.CRITICAL, False, True, False,
          "if-then limit rules", "limit not applied", "PM escalation and kill switch", ["svc-positions"]),
    ]


def main() -> None:
    inventory = synthetic_inventory()
    entity = sorted(((materiality_tier(w)[0], w) for w in inventory), key=lambda pair: -pair[0])
    print(format_table([{"workflow": w.workflow_id, "tier": tier.name, "sophistication": w.sophistication}
                        for tier, w in entity]))
    print()
    print(format_table([{"dependency": r.dependency, "dependents": len(r.dependents),
                         "max dependent": r.max_dependent_tier.name, "material": r.material_dependents,
                         "aggregate": r.aggregate_tier.name, "escalate": "yes" if r.escalate else "no"}
                        for r in dependency_view(inventory)]))
    problems = inventory_problems(inventory, REGISTERED_SERVICES)
    print(f"\nboth inventory views queryable: {'yes' if not problems else problems}")
    gates = next(w for w in inventory if w.workflow_id == "wf-shield-gates")
    for question, answer in board_questions(gates).items():
        print(f"{gates.workflow_id} | {question}: {answer}")


if __name__ == "__main__":
    main()
