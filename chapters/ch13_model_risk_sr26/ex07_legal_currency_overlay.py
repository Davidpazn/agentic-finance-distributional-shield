"""Chapter 13, Cross-jurisdiction overlay: the EU AI Act: Calibration box (Legal-currency date) and Table (Ceiling penalties under the EU AI Act).

Dates the agent control file's regulatory assumptions, blocks approval once its
legal review is stale or a recorded milestone has passed, classifies workflows as
high-risk by use rather than technical form, and computes the penalty ceilings.
Illustrative, not legal advice. Dates and figures are the chapter's; extensions are
the review-age tolerance, the earlier-date planning reading, the use vocabulary and
workflow mappings, the example turnovers, and the opt-in smaller-firm rule.
Run: python -m chapters.ch13_model_risk_sr26.ex07_legal_currency_overlay
"""
from __future__ import annotations

from datetime import date
from typing import Optional

from pydantic import BaseModel

from ._table import format_table
from .ex05_three_file_governance import companion_package

# The section body says "as of 4 June 2026"; the subsection title says "as of 2 June 2026".
AS_OF_AS_PRINTED = (date(2026, 6, 2), date(2026, 6, 4))
SR26_2 = {"issued": date(2026, 4, 17), "issuers": "Federal Reserve, OCC, FDIC", "supersedes": "SR 11-7 and SR 21-8",
          "OCC issuance": "Bulletin 2026-13", "most relevant above total assets (USD)": 30_000_000_000}
PRA_SS1_23 = {"published": "May 2023", "took effect": "May 2024", "current version": "April 2026",
              "principles": ("model identification and classification", "governance", "development and use",
                             "independent validation", "model-risk mitigants")}
AI_ACT_GENERAL_APPLICATION = date(2026, 8, 2)
OMNIBUS_ANNEX_III = date(2027, 12, 2)
OMNIBUS_PRODUCT_INTEGRATED = date(2028, 8, 2)
MILESTONES: list[tuple[date, str]] = [
    (date(2024, 8, 1), "EU AI Act entered into force"),
    (SR26_2["issued"], "SR 26-2 issued"),
    (date(2026, 5, 7), "Digital Omnibus political agreement"),
    (AI_ACT_GENERAL_APPLICATION, "EU AI Act general application"),
    (OMNIBUS_ANNEX_III, "Digital Omnibus date: listed stand-alone Annex III high-risk areas"),
    (OMNIBUS_PRODUCT_INTEGRATED, "Digital Omnibus date: high-risk systems embedded in harmonised products"),
]
HIGH_RISK_USES = ("credit scoring", "solvency assessment", "pricing of life and health insurance",
                  "risk assessment affecting access to essential services", "employment screening",
                  "remote biometric identification")
HIGH_RISK_OBLIGATIONS = ("a risk-management system maintained across the lifecycle",
                         "data-governance and quality controls aimed at representativeness and bias mitigation",
                         "technical documentation and record-keeping sufficient for post-market supervision",
                         "mandatory human-oversight design", "post-market monitoring with incident reporting")
PENALTY_CEILINGS: dict[str, tuple[float, float]] = {
    "Prohibited practices (social scoring, certain manipulative or exploitative systems)": (35_000_000.0, 0.07),
    "High-risk AI obligation violations (governance, data-quality, oversight, documentation failures)":
        (15_000_000.0, 0.03),
    "Misleading or incomplete information to authorities": (7_500_000.0, 0.01),
}

# Extensions, not from the text: a review-age tolerance (the text says re-check before approval), a vocabulary
# of uses known not to be on the list, and example turnovers (EUR).
LEGAL_REVIEW_MAX_AGE_DAYS = 90
OTHER_KNOWN_USES = ("trade proposal", "research summary", "meeting notes")
TURNOVERS = {"global bank": 40_000_000_000.0, "regional bank": 2_000_000_000.0, "fintech": 50_000_000.0}


def planning_date(product_integrated: bool) -> tuple[date, date, date]:
    """(baseline, Digital Omnibus, planning); extension: "the stricter control standard" read as the earlier date."""
    omnibus = OMNIBUS_PRODUCT_INTEGRATED if product_integrated else OMNIBUS_ANNEX_III
    return AI_ACT_GENERAL_APPLICATION, omnibus, min(AI_ACT_GENERAL_APPLICATION, omnibus)


def approval_gate(legal_review_date: Optional[date], calendar_assumption: Optional[str],
                  evaluation_date: date) -> tuple[str, str]:
    """Approve only on a current legal review with a recorded calendar assumption; anything else rejects."""
    try:
        if legal_review_date is None:
            raise ValueError("no legal review date in the agent control file")
        if not (calendar_assumption or "").strip():
            raise ValueError("no legal-calendar assumption in the agent control file")
        unrecorded = [d.isoformat() for d in (AI_ACT_GENERAL_APPLICATION, OMNIBUS_ANNEX_III, OMNIBUS_PRODUCT_INTEGRATED)
                      if d.isoformat() not in calendar_assumption]
        if unrecorded:  # the text: record both the baseline date and the Digital Omnibus assumption
            raise ValueError(f"legal-calendar assumption does not record {', '.join(unrecorded)}")
        if evaluation_date < legal_review_date:
            raise ValueError("evaluation date precedes the legal review")
        passed = [name for d, name in MILESTONES if legal_review_date < d <= evaluation_date]
        if passed:
            return "reject", f"re-check sources: '{passed[0]}' passed since the review"
        age = (evaluation_date - legal_review_date).days
        if age > LEGAL_REVIEW_MAX_AGE_DAYS:
            return "reject", f"re-check sources: review is {age} days old"
        return "allow", f"review is {age} days old; no milestone passed"
    except Exception as error:
        return "reject", f"{type(error).__name__}: {error}"


class EUWorkflow(BaseModel):
    """A workflow described by its uses; None means its uses were never declared."""

    model_config = {"extra": "forbid"}

    workflow_id: str
    technical_form: str
    uses: Optional[list[str]]


def eu_high_risk(w: EUWorkflow) -> str:
    """The Act attaches to the use, not the technical form; an undeclared or unrecognised use awaits legal review."""
    uses = [" ".join(use.lower().split()) for use in (w.uses or [])]
    unknown = [use for use in uses if use not in HIGH_RISK_USES + OTHER_KNOWN_USES]
    matched = [use for use in uses if use in HIGH_RISK_USES]
    if matched:
        return f"high-risk: {', '.join(matched)}"
    if not uses or unknown:
        return f"pending legal review (treated as high-risk){': ' + ', '.join(unknown) if unknown else ''}"
    return "not on the high-risk list"


def obligations(verdict: str) -> tuple[str, ...]:
    """The obligations the text lists for high-risk systems; this example also applies them while review is pending."""
    return () if verdict == "not on the high-risk list" else HIGH_RISK_OBLIGATIONS


def text_workflows() -> list[EUWorkflow]:
    """The chapter's four workflows, the companion's agent and two contrasts; the use labels are this example's."""
    return [
        EUWorkflow(workflow_id="wf-onboarding-kyc", technical_form="agent with liveness detection",
                   uses=["remote biometric identification"]),
        EUWorkflow(workflow_id="wf-credit-copilot", technical_form="LLM agent", uses=["credit scoring"]),
        EUWorkflow(workflow_id="wf-credit-scorecard", technical_form="logistic regression", uses=["credit scoring"]),
        EUWorkflow(workflow_id="wf-underwriting", technical_form="LLM agent", uses=["solvency assessment"]),
        EUWorkflow(workflow_id="wf-hr-screening", technical_form="LLM agent", uses=["employment screening"]),
        EUWorkflow(workflow_id="agent-exec-01", technical_form="LLM agent + shield", uses=["trade proposal"]),
        EUWorkflow(workflow_id="wf-new-copilot", technical_form="LLM agent", uses=None),
    ]


def penalty_ceiling(violation: str, turnover_eur: float, smaller_firm: bool = False) -> float:
    """The table's rule, the higher of the two amounts; smaller_firm=True (an extension) takes the lower."""
    fixed, share = PENALTY_CEILINGS[violation]
    return (min if smaller_firm else max)(fixed, share * turnover_eur)


def crossover_turnover(violation: str) -> float:
    """Turnover above which the percentage, not the fixed amount, sets the ceiling."""
    fixed, share = PENALTY_CEILINGS[violation]
    return fixed / share


def main() -> None:
    acf = companion_package().agent_control_file
    review, assumption = acf.legal_review_date, acf.legal_calendar_assumption
    print("illustrative, not legal advice")
    print(f"SR 26-2: issued {SR26_2['issued']} by the {SR26_2['issuers']} ({SR26_2['OCC issuance']}), supersedes "
          f"{SR26_2['supersedes']}, most relevant above USD {SR26_2['most relevant above total assets (USD)']:,}")
    print(f"PRA SS1/23: published {PRA_SS1_23['published']}, effective {PRA_SS1_23['took effect']}, current version "
          f"{PRA_SS1_23['current version']}, {len(PRA_SS1_23['principles'])} principles")
    for when in (date(2026, 6, 4), date(2026, 8, 3), date(2026, 11, 30)):
        print(f"approval on {when} (legal review {review}): {approval_gate(review, assumption, when)}")
    base, omni, plan = planning_date(product_integrated=False)
    print(f"Annex III stand-alone: baseline {base}, Omnibus {omni} -> planning date {plan} (extension: earlier date)")
    print()
    print(format_table([{"workflow": w.workflow_id, "technical form": w.technical_form, "EU AI Act": eu_high_risk(w),
                         "obligations": len(obligations(eu_high_risk(w)))} for w in text_workflows()]))
    print()
    high = list(PENALTY_CEILINGS)[1]
    print(format_table([{"firm": firm, "turnover EUR": f"{t:,.0f}",
                         "high-risk ceiling EUR": f"{penalty_ceiling(high, t):,.0f}"} for firm, t in TURNOVERS.items()]))
    print("percentage sets the ceiling above turnover (EUR): "
          + ", ".join(f"{crossover_turnover(v):,.0f}" for v in PENALTY_CEILINGS))
    fintech = penalty_ceiling(high, TURNOVERS["fintech"], smaller_firm=True)
    print(f"fintech under the smaller-firm extension (lower amount, not in the table): EUR {fintech:,.0f}")


if __name__ == "__main__":
    main()
