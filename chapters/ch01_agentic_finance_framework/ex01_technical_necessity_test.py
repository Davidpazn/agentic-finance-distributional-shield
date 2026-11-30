"""Chapter 1, Why finance technically needs agents: Design Principle (Technical necessity test for financial agents).

A workflow justifies an agentic architecture only when it needs all eight closed-loop
requirements. The principle says no more than that; routing a workflow that misses one to a
fallback substrate, the one the chapter names beside it, is this example's rule (an extension).
Notice that dropping any single requirement removes the justification.
Run: python -m chapters.ch01_agentic_finance_framework.ex01_technical_necessity_test
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel

AGENTIC = "agentic architecture"


class Requirement(str, Enum):
    """The eight closed-loop requirements, in the order the principle lists them."""

    BELIEF_FORMATION = "belief formation"
    EVIDENCE_ACQUISITION = "evidence acquisition"
    TOOL_USE = "tool use"
    PROPOSAL_GENERATION = "proposal generation"
    CONSTRAINT_CHECKING = "constraint checking"
    STATE_UPDATE = "state update"
    MONITORING = "monitoring"
    AUDIT_REPLAY = "audit replay"


class Substrate(str, Enum):
    """The six deterministic substrates that dominate when they fully specify the task."""

    DETERMINISTIC_PARSER = "deterministic parser"
    DATABASE_QUERY = "database query"
    PRICING_FORMULA = "pricing formula"
    CONVEX_PROGRAM = "convex program"
    RECONCILIATION_RULE = "reconciliation rule"
    APPROVAL_TABLE = "approval table"


class WorkflowProfile(BaseModel):
    """A workflow, the requirements it needs, and the substrate the chapter names for it."""

    model_config = {"extra": "forbid"}

    name: str
    requires: frozenset[Requirement]
    substrate: Substrate  # the fallback: the deterministic substrate the chapter names beside the workflow
    basis: str


def necessity_test(profile: WorkflowProfile) -> str:
    """The agentic architecture only if every requirement is needed; otherwise this example's fallback substrate."""
    return AGENTIC if set(Requirement) <= profile.requires else profile.substrate.value


ALL = frozenset(Requirement)
# Workflows the chapter names; `basis` quotes what it says beside each. Mapping "an optimizer" to a convex
# program and "a simple rule engine" to an approval table is ours (the README's notes say so).
WORKFLOWS: list[WorkflowProfile] = [
    WorkflowProfile(name="Execution desk child-order recommendation", requires=ALL,
                    substrate=Substrate.CONVEX_PROGRAM,
                    basis="an optimizer can produce an execution schedule if all parameters are known"),
    WorkflowProfile(name="Credit portfolio monitoring after adverse news", requires=ALL,
                    substrate=Substrate.DATABASE_QUERY, basis="a database query may list exposures"),
    WorkflowProfile(name="Treasury hedge exception", requires=ALL, substrate=Substrate.APPROVAL_TABLE,
                    basis="a simple rule engine can block the trade"),
    WorkflowProfile(name="Vanilla swap pricing", requires=frozenset(), substrate=Substrate.PRICING_FORMULA,
                    basis="not needed to price a vanilla swap once the curve and model are fixed"),
    WorkflowProfile(name="Well-specified reconciliation", requires=frozenset(), substrate=Substrate.RECONCILIATION_RULE,
                    basis="not needed to run a well-specified reconciliation rule"),
]


def drop_one(profile: WorkflowProfile) -> dict[Requirement, str]:
    """Route the workflow again with each requirement removed in turn."""
    return {r: necessity_test(profile.model_copy(update={"requires": profile.requires - {r}})) for r in Requirement}


def main() -> None:
    """Print each workflow's route, then the drop-one check for the treasury exception."""
    print(f"{'workflow':<48}{'missing':>8}  route")
    for profile in WORKFLOWS:
        missing = len(ALL - profile.requires)
        print(f"{profile.name:<48}{missing:>8}  {necessity_test(profile)}")
        print(f"    fallback {profile.substrate.value}; the text: \"{profile.basis}\"")
    treasury = WORKFLOWS[2]
    routes = set(drop_one(treasury).values())
    print(f"\n{treasury.name}, any one of the 8 requirements dropped: not justified as agentic; "
          f"fallback {', '.join(sorted(routes))}")


if __name__ == "__main__":
    main()
