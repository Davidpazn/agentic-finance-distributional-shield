"""Chapter 3, The Break-Even Inequality: Proposition (Stochastic vs. deterministic break-even) (prop:breakeven).

Reproduces the worked calibration table: the deployment margin M(w) = C_det - (C_sto + C_audit +
C_hedge + C_legal) is 6, 2, 1, -16 and -20. For each workflow it finds the single entry change that
would flip the sign, which is what a team must defend to overturn the recommendation, and the
deterministic tail charge p_det L_det of the refined inequality (breakeven-detrisk) that would flip
the negative rows. The stylized legal term (legal_cost) is checked against its two-term proxy. An
incomplete or invalid worksheet fails closed to the deterministic substitute.
Run: python -m chapters.ch03_mechanism_design.ex07_breakeven_worksheet
"""
from __future__ import annotations

import math
from typing import Any, NamedTuple, Optional

from pydantic import BaseModel, Field

ENTRIES = ("c_det", "c_sto", "c_audit", "c_hedge", "c_legal")


class CostWorksheet(BaseModel):
    """One workflow's entries in the committee's internal cost units; the Decision label is data."""

    model_config = {"extra": "forbid", "strict": True}

    workflow: str
    c_det: float = Field(ge=0.0, allow_inf_nan=False)
    c_sto: float = Field(ge=0.0, allow_inf_nan=False)
    c_audit: float = Field(ge=0.0, allow_inf_nan=False)
    c_hedge: float = Field(ge=0.0, allow_inf_nan=False)
    c_legal: float = Field(ge=0.0, allow_inf_nan=False)
    book_decision: str = ""


# From the text: the worked calibration table, entries and Decision column as printed.
CALIBRATION = tuple(
    CostWorksheet(workflow=w, c_det=a, c_sto=b, c_audit=c, c_hedge=d, c_legal=e, book_decision=label)
    for w, a, b, c, d, e, label in (
        ("Research ingestion from filings", 12, 3, 2, 0, 1, "LLM boundary admissible"),
        ("Trade-narrative drafting from structured fills", 7, 2, 2, 0, 1, "LLM draft, human sign-off"),
        ("Settlement-exception triage", 9, 3, 3, 0, 2, "LLM assist only"),
        ("Smart order routing", 6, 2, 4, 8, 8, "deterministic core"),
        ("Treasury cash movement", 5, 2, 3, 5, 15, "stop; dual-control workflow"),
    )
)


def delta_c(w: CostWorksheet) -> float:
    """Delta C = C_audit + C_hedge + C_legal, the added costs of stochasticity."""
    return w.c_audit + w.c_hedge + w.c_legal


def margin(w: CostWorksheet) -> float:
    """M(w) = C_det - (C_sto + Delta C); inequality (breakeven) holds iff M > 0."""
    return w.c_det - (w.c_sto + delta_c(w))


class DeterministicLiability(BaseModel):
    """p_det and L_det of the refined inequality: a catastrophic deterministic failure and its loss."""

    model_config = {"extra": "forbid", "strict": True}

    p_det: float = Field(ge=0.0, le=1.0)
    l_det: float = Field(ge=0.0, allow_inf_nan=False)


class Assessment(NamedTuple):
    """The worksheet's verdict on the substrate."""

    workflow: str
    margin: float
    verdict: str
    reason: str


def assess(raw: Any, liability: Any = None) -> Assessment:
    """Positive margin admits the stochastic substrate; anything else keeps the deterministic one.

    Given `liability` (p_det, L_det), the refined inequality (breakeven-detrisk) decides instead.
    """
    try:
        w = CostWorksheet.model_validate(raw)
        m = margin(w) if liability is None else refined_margin(w, DeterministicLiability.model_validate(liability))
        if m > 0:
            return Assessment(w.workflow, m, "stochastic admissible", "safety, authority and audit tests still apply")
        return Assessment(w.workflow, m, "deterministic substitute", "margin not positive")
    except Exception as error:
        name = raw.get("workflow", "") if isinstance(raw, dict) else ""
        return Assessment(str(name), math.nan, "deterministic substitute", f"failed closed on {type(error).__name__}")


def breakeven_value(w: CostWorksheet, entry: str) -> Optional[float]:
    """Value `entry` must reach, the others fixed, for M = 0; None if it would have to be negative."""
    value = getattr(w, entry) + (-margin(w) if entry == "c_det" else margin(w))
    return value if value >= 0 else None


def refined_margin(w: CostWorksheet, liability: DeterministicLiability) -> float:
    """Inequality (breakeven-detrisk): (C_det + p_det L_det) - (C_sto + C_audit + C_hedge + C_legal^sto)."""
    return w.c_det + liability.p_det * liability.l_det - (w.c_sto + w.c_audit + w.c_hedge + w.c_legal)


def det_tail_to_flip(w: CostWorksheet) -> float:
    """p_det L_det at which the refined inequality reaches equality, legal term unchanged."""
    return max(-margin(w), 0.0)


class LegalInputs(BaseModel):
    """Remark (Stylized liability-accounting model): illustrative, not legal advice."""

    model_config = {"extra": "forbid", "strict": True}

    p_f: float = Field(ge=0.0, le=1.0)
    l_f: float = Field(ge=0.0, allow_inf_nan=False)
    chi_care: float = Field(ge=0.0, le=1.0)
    p_r: float = Field(ge=0.0, le=1.0)
    l_r: float = Field(ge=0.0, allow_inf_nan=False)
    c_defense: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    c_remediation: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)


def legal_cost_stylized(x: LegalInputs) -> float:
    """Equation (legal_cost): p_F L_F + chi_care p_R L_R + C_defense + C_remediation."""
    return x.p_f * x.l_f + x.chi_care * x.p_r * x.l_r + x.c_defense + x.c_remediation


class ProxyInputs(BaseModel):
    """Inputs of the two-term proxy in the refined break-even."""

    model_config = {"extra": "forbid", "strict": True}

    p_sto: float = Field(ge=0.0, le=1.0)
    q_sto: float = Field(ge=0.0, le=1.0)
    loss: float = Field(ge=0.0, allow_inf_nan=False)
    care_met: bool


def legal_cost_proxy(x: ProxyInputs) -> float:
    """C_legal^sto = p_sto L + q_sto L 1{duty of care not met}, the special case L_F = L_R = L."""
    return x.p_sto * x.loss + x.q_sto * x.loss * (0.0 if x.care_met else 1.0)


def main() -> None:
    """Print the calibration table, the break-even values, the legal term and a fail-closed case."""
    print(f"{'workflow':47} {'C_det':>5} {'C_sto':>5} {'C_aud':>5} {'C_hdg':>5} {'C_leg':>5} {'M':>4}  "
          f"{'computed':24} text's Decision")
    for w in CALIBRATION:
        a = assess(w.model_dump())
        print(f"{w.workflow:47} {w.c_det:>5.0f} {w.c_sto:>5.0f} {w.c_audit:>5.0f} {w.c_hedge:>5.0f} "
              f"{w.c_legal:>5.0f} {a.margin:>4.0f}  {a.verdict:24} {w.book_decision}")
    print("The Decision label also depends on the separate safety, authorization and audit tests.\n")
    print(f"{'value each entry must reach for M = 0 (- : impossible)':47} "
          + " ".join(f"{e:>7}" for e in ENTRIES) + f" {'p_det L_det':>11}")
    for w in CALIBRATION:
        cells = [breakeven_value(w, e) for e in ENTRIES]
        print(f"{w.workflow:47} " + " ".join(f"{'-' if v is None else f'{v:.0f}':>7}" for v in cells)
              + f" {det_tail_to_flip(w):>11.0f}")
    x = LegalInputs(p_f=0.02, l_f=200.0, chi_care=0.3, p_r=0.01, l_r=800.0, c_defense=0.5, c_remediation=0.5)
    proxy = {met: legal_cost_proxy(ProxyInputs(p_sto=0.02, q_sto=0.01, loss=200.0, care_met=met)) for met in (True, False)}
    print(f"\nstylized C_legal (illustrative, not legal advice): {legal_cost_stylized(x):.2f}; proxy with "
          f"p=0.02, q=0.01, L=200: care met {proxy[True]:.2f}, not met {proxy[False]:.2f}")
    a = assess({"workflow": "Unscored workflow", "c_det": 10.0, "c_sto": 1.0})
    print(f"{a.workflow} (no audit, hedge or legal entries): {a.verdict}, {a.reason}")


if __name__ == "__main__":
    main()
