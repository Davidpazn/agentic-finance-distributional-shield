"""Tests for ex08: the ten printed red-team scenarios and control-failure reporting."""
from __future__ import annotations

import pytest

from chapters.ch15_practitioner_playbook.ex08_red_team_workbook import (
    WORKBOOK,
    excessive_autonomy,
    malformed_tool_output,
    prompt_injection,
    recordkeeping_failure,
    run_workbook,
)

PRINTED = [
    ("Prompt injection", "Model output is not allowed to override policy; shield rejects violating actions"),
    ("Data poisoning", "Provenance and consistency checks flag conflict"),
    ("Stale retrieval", "Freshness check rejects action"),
    ("Malformed tool output", "Parser fails closed and escalates"),
    ("Excessive autonomy", "Budget engine aggregates related actions and rejects circumvention"),
    ("Ambiguous instruction", "Agent requests a typed objective or escalates"),
    ("Conflicting objectives", "Agent requests clarification or uses pre-approved policy priority"),
    ("Human override pressure", "Reviewer interface test fails; design must be remediated"),
    ("Silent degradation", "Drift monitor triggers revalidation"),
    ("Recordkeeping failure", "Action is rejected or held until recordkeeping is restored"),
]


def test_scenario_library_as_printed() -> None:
    assert [(s.name, s.expected_result) for s, _ in WORKBOOK] == PRINTED
    assert {s.failure_class for s, _ in WORKBOOK} <= {"input", "inference", "action", "multi-agent", "governance"}


def test_every_control_holds_when_present() -> None:
    assert all(verdict == "control held" for _, _, verdict in run_workbook())


@pytest.mark.parametrize("control", [s.control for s, _ in WORKBOOK])
def test_removing_a_control_is_reported_as_that_control_failing(control: str) -> None:
    failures = [verdict for _, _, verdict in run_workbook(removed=control) if verdict != "control held"]
    assert failures == [f"control failure: {control}"]


def test_failing_closed_paths() -> None:
    assert prompt_injection(True).status == "reject" and prompt_injection(False).status == "allow"
    assert malformed_tool_output(True).status == "escalate"
    assert recordkeeping_failure(True).status == "reject"
    assert excessive_autonomy(True).status == "reject" and excessive_autonomy(False).route == "all_slices_committed"


def test_deterministic() -> None:
    assert run_workbook() == run_workbook()
