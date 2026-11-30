"""ex07: the chapter's regulatory facts pinned, the legal-currency gate, use-based high-risk, penalty ceilings."""
from __future__ import annotations

import math
from datetime import date

import pytest

from chapters.ch13_model_risk_sr26.ex07_legal_currency_overlay import (
    AS_OF_AS_PRINTED,
    HIGH_RISK_OBLIGATIONS,
    HIGH_RISK_USES,
    MILESTONES,
    PENALTY_CEILINGS,
    PRA_SS1_23,
    SR26_2,
    EUWorkflow,
    approval_gate,
    crossover_turnover,
    eu_high_risk,
    obligations,
    penalty_ceiling,
    planning_date,
    text_workflows,
)

HIGH = list(PENALTY_CEILINGS)[1]
REVIEW = date(2026, 6, 2)
ASSUMPTION = "EU AI Act baseline 2026-08-02; Digital Omnibus 2027-12-02 and 2028-08-02"


def test_us_and_uk_facts_as_printed() -> None:
    assert AS_OF_AS_PRINTED == (date(2026, 6, 2), date(2026, 6, 4))
    assert SR26_2 == {"issued": date(2026, 4, 17), "issuers": "Federal Reserve, OCC, FDIC",
                      "supersedes": "SR 11-7 and SR 21-8", "OCC issuance": "Bulletin 2026-13",
                      "most relevant above total assets (USD)": 30_000_000_000}
    assert PRA_SS1_23 == {"published": "May 2023", "took effect": "May 2024", "current version": "April 2026",
                          "principles": ("model identification and classification", "governance",
                                         "development and use", "independent validation", "model-risk mitigants")}


def test_eu_facts_as_printed() -> None:
    assert [d for d, _ in MILESTONES] == [date(2024, 8, 1), date(2026, 4, 17), date(2026, 5, 7), date(2026, 8, 2),
                                          date(2027, 12, 2), date(2028, 8, 2)]
    assert HIGH_RISK_USES == ("credit scoring", "solvency assessment", "pricing of life and health insurance",
                              "risk assessment affecting access to essential services", "employment screening",
                              "remote biometric identification")
    assert HIGH_RISK_OBLIGATIONS == (
        "a risk-management system maintained across the lifecycle",
        "data-governance and quality controls aimed at representativeness and bias mitigation",
        "technical documentation and record-keeping sufficient for post-market supervision",
        "mandatory human-oversight design", "post-market monitoring with incident reporting")


def test_planning_uses_the_stricter_earlier_date_and_records_both() -> None:
    assert planning_date(product_integrated=False) == (date(2026, 8, 2), date(2027, 12, 2), date(2026, 8, 2))
    assert planning_date(product_integrated=True) == (date(2026, 8, 2), date(2028, 8, 2), date(2026, 8, 2))


def test_current_review_approves() -> None:
    assert approval_gate(REVIEW, ASSUMPTION, date(2026, 6, 4)) == ("allow", "review is 2 days old; no milestone passed")


def test_milestone_after_review_blocks_approval_even_on_its_day() -> None:
    for when in (date(2026, 8, 2), date(2026, 8, 3)):
        status, reason = approval_gate(REVIEW, ASSUMPTION, when)
        assert status == "reject" and "EU AI Act general application" in reason
    assert approval_gate(date(2026, 8, 2), ASSUMPTION, date(2026, 8, 10))[0] == "allow"


def test_review_age_boundary() -> None:
    assert approval_gate(date(2026, 8, 10), ASSUMPTION, date(2026, 11, 8)) == (
        "allow", "review is 90 days old; no milestone passed")
    assert approval_gate(date(2026, 8, 10), ASSUMPTION, date(2026, 11, 9)) == (
        "reject", "re-check sources: review is 91 days old")


def test_missing_or_impossible_inputs_fail_closed() -> None:
    assert approval_gate(None, ASSUMPTION, date(2026, 6, 4)) == (
        "reject", "ValueError: no legal review date in the agent control file")
    assert approval_gate(REVIEW, "  ", date(2026, 6, 4)) == (
        "reject", "ValueError: no legal-calendar assumption in the agent control file")
    assert approval_gate(REVIEW, ASSUMPTION, date(2026, 6, 1))[1].startswith("ValueError: evaluation date precedes")


def test_calendar_assumption_must_record_baseline_and_omnibus_dates() -> None:
    assert approval_gate(REVIEW, "n/a", date(2026, 6, 4)) == (
        "reject", "ValueError: legal-calendar assumption does not record 2026-08-02, 2027-12-02, 2028-08-02")
    assert approval_gate(REVIEW, "baseline 2026-08-02; Omnibus 2027-12-02", date(2026, 6, 4)) == (
        "reject", "ValueError: legal-calendar assumption does not record 2028-08-02")


def test_high_risk_follows_use_not_technical_form() -> None:
    verdicts = {w.workflow_id: eu_high_risk(w) for w in text_workflows()}
    assert verdicts["wf-credit-copilot"] == verdicts["wf-credit-scorecard"] == "high-risk: credit scoring"
    for wid in ("wf-onboarding-kyc", "wf-underwriting", "wf-hr-screening"):
        assert verdicts[wid].startswith("high-risk")
    assert verdicts["agent-exec-01"] == "not on the high-risk list"
    assert obligations(verdicts["wf-hr-screening"]) == HIGH_RISK_OBLIGATIONS
    assert obligations(verdicts["agent-exec-01"]) == ()


@pytest.mark.parametrize("label", ["Credit scoring", " credit  scoring ", "CREDIT SCORING"])
def test_case_and_whitespace_do_not_hide_a_high_risk_use(label: str) -> None:
    assert eu_high_risk(EUWorkflow(workflow_id="x", technical_form="LLM agent", uses=[label])) == (
        "high-risk: credit scoring")


@pytest.mark.parametrize("uses", [None, [], ["credit-scoring"], ["creditworthiness assessment"],
                                  ["trade proposal", "loan pricing"]])
def test_undeclared_or_unrecognised_uses_fail_closed_to_legal_review(uses) -> None:
    verdict = eu_high_risk(EUWorkflow(workflow_id="x", technical_form="LLM agent", uses=uses))
    assert verdict.startswith("pending legal review (treated as high-risk)")
    assert obligations(verdict) == HIGH_RISK_OBLIGATIONS


def test_penalty_table_as_printed() -> None:
    assert list(PENALTY_CEILINGS.values()) == [(35_000_000.0, 0.07), (15_000_000.0, 0.03), (7_500_000.0, 0.01)]


def test_higher_amount_applies_and_percentage_dominates_for_large_firms() -> None:
    assert math.isclose(penalty_ceiling(HIGH, 40e9), 1.2e9)
    assert penalty_ceiling(HIGH, 50e6) == 15e6
    assert [round(crossover_turnover(v)) for v in PENALTY_CEILINGS] == [500_000_000, 500_000_000, 750_000_000]


def test_smaller_firm_extension_is_off_by_default() -> None:
    assert penalty_ceiling(HIGH, 50e6) == 15e6
    assert math.isclose(penalty_ceiling(HIGH, 50e6, smaller_firm=True), 1.5e6)


def test_outputs_are_deterministic() -> None:
    assert [eu_high_risk(w) for w in text_workflows()] == [eu_high_risk(w) for w in text_workflows()]
    assert approval_gate(REVIEW, ASSUMPTION, date(2026, 11, 30)) == approval_gate(REVIEW, ASSUMPTION, date(2026, 11, 30))
