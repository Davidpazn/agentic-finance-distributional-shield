"""Pins the technical necessity test to the principle's two lists and its routing rule."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from chapters.ch01_agentic_finance_framework.ex01_technical_necessity_test import (
    AGENTIC,
    WORKFLOWS,
    Requirement,
    Substrate,
    WorkflowProfile,
    drop_one,
    necessity_test,
)


def test_lists_as_printed():
    assert [r.value for r in Requirement] == [
        "belief formation", "evidence acquisition", "tool use", "proposal generation",
        "constraint checking", "state update", "monitoring", "audit replay",
    ]
    assert [s.value for s in Substrate] == [
        "deterministic parser", "database query", "pricing formula",
        "convex program", "reconciliation rule", "approval table",
    ]


def test_routes_for_the_chapter_workflows():
    assert [necessity_test(p) for p in WORKFLOWS] == [
        AGENTIC, AGENTIC, AGENTIC, "pricing formula", "reconciliation rule",
    ]


@pytest.mark.parametrize("profile", [p for p in WORKFLOWS if necessity_test(p) == AGENTIC], ids=lambda p: p.name)
def test_any_missing_requirement_routes_to_substrate(profile: WorkflowProfile):
    assert set(drop_one(profile).values()) == {profile.substrate.value}


def test_profile_without_substrate_fails_closed():
    with pytest.raises(ValidationError):
        WorkflowProfile(name="no substrate", requires=frozenset(Requirement), basis="")


def test_unknown_requirement_fails_closed():
    with pytest.raises(ValidationError):
        WorkflowProfile(name="x", requires=frozenset({"vibes"}), substrate=Substrate.DATABASE_QUERY, basis="")


def test_deterministic():
    assert [necessity_test(p) for p in WORKFLOWS] == [necessity_test(p) for p in WORKFLOWS]
    assert drop_one(WORKFLOWS[0]) == drop_one(WORKFLOWS[0])
