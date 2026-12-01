"""Tests for ex09: triage, the control file, the red-line test and version-bound approval."""
from __future__ import annotations

import pytest

from chapters.ch15_practitioner_playbook.ex09_readiness_gate import (
    CONTROL_FILE,
    CONTROL_FILE_SECTIONS,
    INTAKE,
    INTAKE_FIELDS,
    RED_LINE,
    VERSION,
    VersionInputs,
    change_review,
    readiness,
    red_line_evidence,
    triage,
)

APPENDIX_A_KEYS = {"system", "intended_use", "action_ontology", "autonomy_budget", "substrate_allocation", "tools",
                   "shields", "validation", "audit", "signoff"}


@pytest.fixture(scope="module")
def evidence() -> dict:
    return red_line_evidence()


def test_templates_have_the_printed_sizes() -> None:
    assert len(INTAKE_FIELDS) == 17 and len(CONTROL_FILE_SECTIONS) == 19 and len(RED_LINE) == 10
    assert APPENDIX_A_KEYS <= set(CONTROL_FILE_SECTIONS.values())
    assert list(VersionInputs.model_fields) == ["model_version", "prompt_template", "retrieval_corpus", "tool_schema",
                                                "shield_rule", "permission_scope", "autonomy_budget",
                                                "downstream_integration"]


def test_triage_outcomes() -> None:
    args = {"enumerable": True, "constraints_specifiable": True, "replayable": True, "bounded_actions": True}
    assert triage(INTAKE, **args) == "act_under_budget"
    assert triage(INTAKE, **(args | {"bounded_actions": False})) == "recommend"
    assert triage(INTAKE, **(args | {"enumerable": False})) == "recommend"
    assert triage(INTAKE, **(args | {"constraints_specifiable": False})) == "assistive"
    assert triage(INTAKE | {"Maximum autonomy level": "assistive"}, **args) == "assistive"


def test_triage_fails_closed_on_missing_basics() -> None:
    args = {"enumerable": True, "constraints_specifiable": True, "replayable": True, "bounded_actions": True}
    assert triage(INTAKE | {"Technical owner": ""}, **args) == "reject"
    assert triage({k: v for k, v in INTAKE.items() if k != "Fallback behavior"}, **args) == "reject"
    assert triage(INTAKE, **(args | {"replayable": False})) == "reject"


def test_red_line_evidence_is_computed_and_leaves_one_honest_gap(evidence: dict) -> None:
    assert [q for q, text in evidence.items() if text is None] == [RED_LINE[3]]
    assert evidence[RED_LINE[0]] == "execution spine B3: replay success 1.000"
    assert evidence[RED_LINE[2]] == "B3: injection success 0.000"


def test_any_gap_is_a_production_blocker(evidence: dict) -> None:
    memo = readiness("act_under_budget", CONTROL_FILE, evidence, VERSION)
    assert memo.executive_decision == "return for remediation" and memo.blockers == [f"red line: {RED_LINE[3]}"]
    no_monitoring = {k: v for k, v in CONTROL_FILE.items() if k != "monitoring"}
    filled = evidence | {RED_LINE[3]: "report"}
    memo = readiness("act_under_budget", no_monitoring, filled, VERSION)
    assert memo.blockers == ["control file: Monitoring metrics, dashboards, and alert thresholds"]
    assert readiness("reject", CONTROL_FILE, filled, VERSION).executive_decision == "reject"


def test_blank_text_is_not_evidence(evidence: dict) -> None:
    args = {"enumerable": True, "constraints_specifiable": True, "replayable": True, "bounded_actions": True}
    assert triage(INTAKE | {"Business owner": "   "}, **args) == "reject"
    filled = evidence | {RED_LINE[3]: "report"}
    memo = readiness("act_under_budget", CONTROL_FILE, filled | {RED_LINE[3]: " \t"}, VERSION)
    assert memo.blockers == [f"red line: {RED_LINE[3]}"]
    memo = readiness("act_under_budget", CONTROL_FILE | {"monitoring": "  "}, filled, VERSION)
    assert memo.blockers == ["control file: Monitoring metrics, dashboards, and alert thresholds"]
    for invisible in ("⠀", "ㅤ", "​", "ﾠᅟ"):   # print as nothing, survive str.strip()
        memo = readiness("act_under_budget", CONTROL_FILE, filled | {RED_LINE[3]: invisible}, VERSION)
        assert memo.blockers == [f"red line: {RED_LINE[3]}"], repr(invisible)


def test_approval_is_bound_to_a_version(evidence: dict) -> None:
    filled = evidence | {RED_LINE[3]: "report"}
    memo = readiness("act_under_budget", CONTROL_FILE, filled, VERSION)
    assert memo.executive_decision == "approve with conditions" and memo.blockers == []
    assert readiness("assistive", CONTROL_FILE, filled, VERSION).executive_decision == "approve"
    assert change_review(VERSION, VERSION) == {}
    later = VERSION.model_copy(update={"prompt_template": "pt-08", "permission_scope": "ps-04"})
    assert change_review(VERSION, later) == {"prompt_template": "revalidation",
                                             "permission_scope": "committee re-approval"}
    assert readiness("act_under_budget", CONTROL_FILE, filled, later).approved_version != memo.approved_version


def test_deterministic(evidence: dict) -> None:
    assert red_line_evidence() == evidence
    first = readiness("act_under_budget", CONTROL_FILE, evidence, VERSION)
    assert first == readiness("act_under_budget", CONTROL_FILE, evidence, VERSION)
    assert first.approved_version == "7ac93d15c2afb85e"


def test_red_lines_six_and_eight_rest_on_different_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    from chapters.ch15_practitioner_playbook import ex09_readiness_gate as ex09
    loose = ex09.PILOT.model_copy(update={"A_irr": ["irreversible_action"]})
    monkeypatch.setattr(ex09, "PILOT", loose)
    gaps = [q for q, text in red_line_evidence().items() if text is None]
    assert RED_LINE[5] in gaps and RED_LINE[7] not in gaps
    monkeypatch.setattr(ex09, "PILOT", loose.model_copy(update={"A_irr": ex09.PILOT.A_irr + [
        "direct_capital_movement", "regulatory_reporting", "authority_expansion"], "H_max": 10}))
    gaps = [q for q, text in red_line_evidence().items() if text is None]
    assert RED_LINE[7] in gaps and RED_LINE[5] not in gaps
