"""ex06: the change table as the floor, authority as the raise, fail-closed classification, the approved-object gate."""
from __future__ import annotations

import pytest

from agentic_spine import core_policy
from chapters.ch13_model_risk_sr26._change_fields import horizon_days
from chapters.ch13_model_risk_sr26.ex05_three_file_governance import companion_package
from chapters.ch13_model_risk_sr26.ex06_change_management import (
    CHANGE_TABLE,
    ReviewLevel,
    classify_change,
    edit,
    fingerprint,
    ladder_assessments,
    may_act,
    table_changes,
)

R = ReviewLevel


def _assess() -> list:
    pkg, pol = companion_package(), core_policy()
    return [(label, row, classify_change(pkg, pol, new_pkg, new_pol)) for label, row, new_pkg, new_pol in table_changes()]


def test_change_table_as_printed() -> None:
    assert len(CHANGE_TABLE) == 8
    assert [row[2] for row in CHANGE_TABLE] == [
        "Usually yes if downstream behavior changes", "Yes", "Yes, plus security and operational approval", "Yes",
        "Yes", "Yes, typically with urgent regression testing", "Yes", "Yes, with materiality reassessment"]


def test_each_concrete_change_gets_its_rows_floor_or_more() -> None:
    assert [a.level for _, _, a in _assess()] == [
        R.INDEPENDENT_REVIEW, R.TARGETED_REGRESSION, R.FORMAL_REAPPROVAL, R.TARGETED_REGRESSION,
        R.TARGETED_REGRESSION, R.TARGETED_REGRESSION, R.FORMAL_REAPPROVAL, R.TARGETED_REGRESSION,
        R.FORMAL_REAPPROVAL, R.TARGETED_REGRESSION, R.FORMAL_REAPPROVAL]


@pytest.mark.parametrize("row", range(8))
def test_every_table_row_yields_an_agent_control_review(row: int) -> None:
    hits = [a for _, r, a in _assess() if r == row]
    assert hits, f"no concrete change for row {row}"
    for assessment in hits:
        assert row in assessment.table_rows
        assert assessment.agent_control_review and assessment.level >= R.TARGETED_REGRESSION


def test_rows_requiring_extra_approval_reach_reapproval() -> None:
    for _, row, assessment in _assess():
        if CHANGE_TABLE[row][2].startswith(("Yes, plus", "Yes, with")):
            assert assessment.level == R.FORMAL_REAPPROVAL


def test_model_revalidation_only_for_the_recalibration() -> None:
    flags = {label: a.model_revalidation for label, _, a in _assess()}
    assert flags.pop("recalibrate mc-loss-engine") is True
    assert not any(flags.values())


def test_tightening_keeps_the_tables_review_and_loosening_raises_it() -> None:
    pkg, pol = companion_package(), core_policy()
    loosen = classify_change(pkg, pol, pkg, pol.model_copy(update={"desk_risk_limit": 2_000_000.0}))
    tighten = classify_change(pkg, pol, pkg, pol.model_copy(update={"desk_risk_limit": 500_000.0}))
    assert loosen.level == R.FORMAL_REAPPROVAL and loosen.reasons[-1] == "authority widens: desk_risk_limit"
    assert tighten.level == R.TARGETED_REGRESSION and tighten.agent_control_review and tighten.table_rows == [6]


PROBES = [
    ("disable the tail-probability hard reject", None, {"reject_on_tail_probability": False}, R.FORMAL_REAPPROVAL),
    ("liquidity breach rejects instead of escalating", None, {"escalate_on_liquidity": False}, R.TARGETED_REGRESSION),
    ("new escalation policy", ("agent_control_file.shields.escalation_policy", "esc-pm-02"), {}, R.TARGETED_REGRESSION),
    ("shorter retention", ("agent_control_file.audit.retention_period", "1y"), {}, R.TARGETED_REGRESSION),
    ("drop a prohibited use", ("agent_control_file.intended_use.prohibited_uses", ["restricted symbols"]), {},
     R.FORMAL_REAPPROVAL),
    ("add an entitlement", ("systems_control_file.entitlements", ["desk-01:trade", "desk-02:trade"]), {},
     R.FORMAL_REAPPROVAL),
    ("add a gateway", ("systems_control_file.gateways", ["order-gateway-01", "order-gateway-02"]), {},
     R.FORMAL_REAPPROVAL),
    ("add a vendor dependency", ("systems_control_file.vendor_dependencies", ["vendor-llm-endpoint", "vendor-b"]),
     {}, R.TARGETED_REGRESSION),
    ("longer time horizon", ("agent_control_file.autonomy_budget.max_time_horizon", "30d"), {}, R.FORMAL_REAPPROVAL),
    ("unparseable time horizon", ("agent_control_file.autonomy_budget.max_time_horizon", "soon"), {},
     R.FORMAL_REAPPROVAL),
    ("remove a model", ("model_file.model_versions", {"mc-loss-engine": "mc-50000-20260131"}), {},
     R.INDEPENDENT_REVIEW),
]


@pytest.mark.parametrize("label, field, policy_update, expected", PROBES, ids=[p[0] for p in PROBES])
def test_real_changes_never_classify_as_none(label: str, field, policy_update: dict, expected: R) -> None:
    pkg, pol = companion_package(), core_policy()
    new_pkg = edit(pkg, *field) if field else pkg
    assert classify_change(pkg, pol, new_pkg, pol.model_copy(update=policy_update)).level == expected


def _with_final_authority(value: str):
    pkg = companion_package()
    actions = pkg.agent_control_file.action_ontology.model_dump()
    actions["actions"][0]["final_authority"] = value
    return pkg, edit(pkg, "agent_control_file.action_ontology", actions)


def test_final_authority_handed_to_the_agent_widens_authority() -> None:
    pkg, changed = _with_final_authority("agent")
    result = classify_change(pkg, core_policy(), changed, core_policy())
    assert result.level == R.FORMAL_REAPPROVAL and result.reasons[-1] == "authority widens: final authority"


def test_final_authority_handed_back_to_a_human_is_not_a_widening() -> None:
    pkg, changed = _with_final_authority("human")
    result = classify_change(pkg, core_policy(), changed, core_policy())
    assert result.level == R.FORMAL_REAPPROVAL  # the row's "with materiality reassessment" floor
    assert not any(reason.startswith("authority widens") for reason in result.reasons)


@pytest.mark.parametrize("path, value", [("agent_control_file.tools.registry_ref", "tools-v4"),
                                         ("agent_control_file.intended_use.description", "execute client orders")])
def test_rows_with_extra_approval_floor_at_reapproval(path: str, value: str) -> None:
    pkg, pol = companion_package(), core_policy()
    result = classify_change(pkg, pol, edit(pkg, path, value), pol)
    assert result.level == R.FORMAL_REAPPROVAL and not any(r.startswith("authority widens") for r in result.reasons)


def test_liquidity_reject_relaxed_to_escalation_widens_authority() -> None:
    pkg, strict = companion_package(), core_policy().model_copy(update={"escalate_on_liquidity": False})
    result = classify_change(pkg, strict, pkg, strict.model_copy(update={"escalate_on_liquidity": True}))
    assert result.level == R.FORMAL_REAPPROVAL and result.reasons[-1] == "authority widens: hard rejects"


@pytest.mark.parametrize("text", ["nand", "infd", "-3d"])
def test_non_finite_or_negative_horizon_counts_as_unbounded(text: str) -> None:
    assert horizon_days(text) == float("inf")
    pkg, pol = companion_package(), core_policy()
    result = classify_change(pkg, pol, edit(pkg, "agent_control_file.autonomy_budget.max_time_horizon", text), pol)
    assert result.reasons[-1] == "authority widens: max_time_horizon"


def test_unexplained_change_gets_the_strictest_level() -> None:
    pkg, pol = companion_package(), core_policy()
    swapped = edit(pkg, "agent_control_file.signoff.residual_risk_acceptance", "memo-rr-02")
    result = classify_change(pkg, pol, swapped, pol)
    assert result.level == R.FORMAL_REAPPROVAL
    assert result.reasons == ["unclassified change: agent_control_file.signoff.residual_risk_acceptance"]


def test_routine_legal_review_refresh_is_unmapped_and_needs_reapproval() -> None:
    pkg, pol = companion_package(), core_policy()
    refreshed = edit(pkg, "agent_control_file.legal_review_date", "2026-08-31")
    assert classify_change(pkg, pol, refreshed, pol).reasons == [
        "unclassified change: agent_control_file.legal_review_date"]


def test_classifier_error_fails_closed() -> None:
    result = classify_change(companion_package(), core_policy(), companion_package(), None)
    assert result.level == R.FORMAL_REAPPROVAL and result.reasons[0].startswith("AttributeError")


def test_every_step_up_the_purpose_ladder_is_a_governance_event() -> None:
    steps = ladder_assessments()
    assert len(steps) == 3
    assert all(a.level == R.FORMAL_REAPPROVAL and a.reasons[-1] == "authority widens: action rights" for _, a in steps)


def test_no_change_needs_no_review() -> None:
    pkg, pol = companion_package(), core_policy()
    assert classify_change(pkg, pol, pkg, pol).level == R.NONE


def test_only_the_approved_object_may_act() -> None:
    pkg, pol = companion_package(), core_policy()
    approved = fingerprint(pkg, pol)
    assert may_act(pkg, pol, approved)[0] == "allow"
    assert may_act(edit(pkg, "agent_control_file.vendor_model_id", "vendor-llm-a@2026-07"), pol, approved)[0] == "reject"
    assert may_act(pkg, pol.model_copy(update={"escalate_on_liquidity": False}), approved)[0] == "reject"


def test_missing_policy_fails_closed_with_its_exception_type() -> None:
    assert may_act(companion_package(), None, "0" * 64) == ("reject", "AttributeError: fingerprint unavailable")


def test_fingerprint_is_deterministic() -> None:
    assert fingerprint(companion_package(), core_policy()) == fingerprint(companion_package(), core_policy())
