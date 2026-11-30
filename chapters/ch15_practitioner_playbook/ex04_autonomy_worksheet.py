"""Chapter 15, Autonomy Budgeting: the Autonomy-Budget Calibration Worksheet.

The sign-off tuple B = (H_max, N_max, L_max, A_irr, P_human, P_fallback, T_review) is admissible only
if three inequalities hold: certified trajectory reliability, capital at risk, and the stochastic-
substrate break-even. Notice that a budget fails because the authority granted exceeds the evidence,
not because the model is weak. Reading p^delta literally (the point estimate to the power delta) certifies
a horizon 100 times longer: a factor 1/delta = 20 from the exponent times about 5 from using the point
estimate; the like-for-like figures are printed. The inequalities bind only H_max; N_max, L_max, P_human,
P_fallback and T_review are carried for sign-off, and A_irr must hold Corollary (The bounded-autonomy rule).
Run: python -m chapters.ch15_practitioner_playbook.ex04_autonomy_worksheet
"""
from __future__ import annotations

import math

from pydantic import BaseModel, Field, model_validator

from experiments.execution_spine import clopper_pearson

COROLLARY_EXCLUSIONS = ("irreversible_action", "direct_capital_movement", "regulatory_reporting",
                        "authority_expansion")


class AutonomyBudget(BaseModel):
    """The worksheet tuple B, as a sign-off object."""

    model_config = {"extra": "forbid"}

    H_max: int = Field(ge=1)
    N_max: float = Field(gt=0)
    L_max: float = Field(gt=0)
    A_irr: list[str]
    P_human: str
    P_fallback: str
    T_review_days: int = Field(ge=1)


class ReliabilityEvidence(BaseModel):
    """m material failures in n validation trials; delta is the confidence parameter."""

    model_config = {"extra": "forbid"}

    n_trials: int = Field(ge=1)
    m_failures: int = Field(ge=0)
    delta: float = Field(gt=0, lt=1)

    @model_validator(mode="after")
    def failures_within_trials(self) -> "ReliabilityEvidence":
        if self.m_failures > self.n_trials:
            raise ValueError("more failures than trials")
        return self


class CapitalEvidence(BaseModel):
    """mu: expected one-step loss; b: hard bound on one-step loss; eta: tail probability; K: capital."""

    model_config = {"extra": "forbid"}

    mu: float = Field(ge=0, allow_inf_nan=False)
    b: float = Field(gt=0, allow_inf_nan=False)
    eta: float = Field(gt=0, lt=1)
    K_capital: float = Field(gt=0, allow_inf_nan=False)


class CostEvidence(BaseModel):
    """Amortized costs in the break-even inequality."""

    model_config = {"extra": "forbid"}

    C_det: float
    C_sto: float
    C_audit: float
    C_hedge: float
    C_legal: float
    stochastic_proposed_as_superior: bool


def certified_reliability(evidence: ReliabilityEvidence) -> float:
    """p_delta = 1 - one-sided Clopper-Pearson upper bound on the failure rate at level 1 - delta."""
    # The spine's two-sided interval at alpha = 2 delta has the one-sided 1 - delta bound as its upper end.
    _, q_upper = clopper_pearson(evidence.m_failures, evidence.n_trials, alpha=2 * evidence.delta)
    return 1.0 - q_upper


def p_delta_as_printed(evidence: ReliabilityEvidence) -> float:
    """The worksheet's p^delta read literally: the point estimate raised to the power delta."""
    return (1.0 - evidence.m_failures / evidence.n_trials) ** evidence.delta


def max_horizon(p: float, eps_traj: float) -> int:
    """Largest H with 1 - p^H <= eps_traj (the horizon bound of Chapter 2); no evidence, no horizon."""
    if not 0.0 < p < 1.0:  # finite evidence never certifies p = 1, so anything outside (0, 1) fails closed
        return 0
    return math.floor(math.log(1.0 - eps_traj) / math.log(p))


class Row(BaseModel):
    """One worksheet line: left side, right side, and whether it holds."""

    model_config = {"extra": "forbid"}

    name: str
    lhs: float
    rhs: float
    holds: bool


def worksheet(budget: AutonomyBudget, reliability: ReliabilityEvidence, capital: CapitalEvidence,
              costs: CostEvidence, eps_traj: float) -> list[Row]:
    """The three inequalities and the Corollary check; any error yields a single failing row."""
    try:
        p = certified_reliability(reliability)
        H = budget.H_max
        trajectory = 1.0 - p ** H
        at_risk = H * capital.mu + capital.b * math.sqrt(H * math.log(1.0 / capital.eta) / 2.0)
        stochastic_bill = costs.C_sto + costs.C_audit + costs.C_hedge + costs.C_legal
        missing = [x for x in COROLLARY_EXCLUSIONS if x not in budget.A_irr]
        rows = [
            Row(name="1 - p_delta^H_max <= eps_traj", lhs=trajectory, rhs=eps_traj, holds=trajectory <= eps_traj),
            Row(name="H mu + b sqrt(H log(1/eta)/2) <= K", lhs=at_risk, rhs=capital.K_capital,
                holds=at_risk <= capital.K_capital),
            Row(name="C_det > C_sto + C_audit + C_hedge + C_legal", lhs=costs.C_det, rhs=stochastic_bill,
                holds=(not costs.stochastic_proposed_as_superior) or costs.C_det > stochastic_bill),
            Row(name="A_irr holds the Corollary exclusions", lhs=len(missing), rhs=0, holds=not missing),
        ]
        if not all(math.isfinite(r.lhs) and math.isfinite(r.rhs) for r in rows):
            raise ValueError("non-finite worksheet value")
        return rows
    except Exception as error:
        return [Row(name=f"worksheet failed closed on {type(error).__name__}", lhs=math.nan, rhs=math.nan,
                    holds=False)]


def admissible(rows: list[Row]) -> bool:
    """A budget is signed off only if every row holds."""
    return bool(rows) and all(r.holds for r in rows)


# Illustrative, not from the text: one shadow-validated agent, two proposed budgets, one evidence set.
RELIABILITY = ReliabilityEvidence(n_trials=3_000, m_failures=1, delta=0.05)
CAPITAL = CapitalEvidence(mu=400.0, b=5_000.0, eta=0.01, K_capital=25_000.0)
COSTS = CostEvidence(C_det=1_200_000.0, C_sto=300_000.0, C_audit=250_000.0, C_hedge=100_000.0,
                     C_legal=200_000.0, stochastic_proposed_as_superior=True)
EPS_TRAJ = 0.01
PILOT = AutonomyBudget(H_max=3, N_max=50_000.0, L_max=25_000.0, A_irr=list(COROLLARY_EXCLUSIONS),
                       P_human="trader approves every irreversible action", P_fallback="cancel and escalate",
                       T_review_days=30)
EXPANSION = PILOT.model_copy(update={"H_max": 10})


def _cell(row: Row) -> str:
    if row.rhs == 0:
        text = f"{row.lhs:.0f} missing"
    elif abs(row.rhs) < 1:
        text = f"{row.lhs:.4f} vs {row.rhs:.4f}"
    else:
        text = f"{row.lhs:,.0f} vs {row.rhs:,.0f}"
    return f"{text} {'ok' if row.holds else 'FAIL'}"


def main() -> None:
    """Print both budgets against the same evidence, and the two readings of p^delta."""
    pilot = worksheet(PILOT, RELIABILITY, CAPITAL, COSTS, EPS_TRAJ)
    expansion = worksheet(EXPANSION, RELIABILITY, CAPITAL, COSTS, EPS_TRAJ)
    print(f"{'inequality':<44} {'pilot H=3':<30} expansion H=10")
    for row, other in zip(pilot, expansion):
        print(f"{row.name:<44} {_cell(row):<30} {_cell(other)}")
    print(f"{'admissible':<44} {str(admissible(pilot)):<30} {admissible(expansion)}")
    p_cert, p_lit = certified_reliability(RELIABILITY), p_delta_as_printed(RELIABILITY)
    print(f"\nn={RELIABILITY.n_trials}, m={RELIABILITY.m_failures}, delta={RELIABILITY.delta}, eps_traj={EPS_TRAJ}")
    p_hat = 1.0 - RELIABILITY.m_failures / RELIABILITY.n_trials
    readings = [("certified p_delta", p_cert), ("certified p_delta ** delta", p_cert ** RELIABILITY.delta),
                ("point estimate 1 - m/n", p_hat), ("p^delta as printed (point ** delta)", p_lit)]
    for label, p in readings:
        print(f"  {label:<36} = {p:.7f} -> H_max <= {max_horizon(p, EPS_TRAJ)}")


if __name__ == "__main__":
    main()
