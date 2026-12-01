"""Chapter 14, Three Objections That Deserve More Weight: the maintenance objection.

"Deterministic controls are not free": under high specification volatility a hard-coded rulebook
costs more to maintain than a stochastic boundary layer, so the concession is real. It stops at
authority: Chapter 3's maintenance principle admits the boundary only alongside an external
verifier (here the shield's gate chain), and with none it is refused at any price. The growth of
the rulebook, one rule per encoded change, is an extension.
Run: python -m chapters.ch14_limitations.ex01_maintenance_breakeven
"""
from __future__ import annotations

import math
from typing import Literal, Optional

from pydantic import BaseModel, Field

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_SEED, build_packet

# illustrative, not from the text: the deployment horizon T, in years
HORIZON_YEARS = 3.0

Substrate = Literal["deterministic_core", "stochastic_boundary"]


class WorkflowProfile(BaseModel):
    """Inputs to the maintenance principle for one workflow w (costs in dollars, nu in changes/year)."""

    model_config = {"extra": "forbid"}

    name: str
    nu0: float = Field(ge=0.0)
    nu_growth: float = 0.0  # nu_w(t) = nu0 * exp(nu_growth * t): a fast-moving market ages rules faster
    kappa_det: float = Field(ge=0.0)
    kappa_sto: float = Field(ge=0.0)
    stochastic_overhead: float = Field(ge=0.0)  # C_audit + C_legal + C_incident over [0, T]
    has_external_verifier: Optional[bool] = None


class Assessment(BaseModel):
    """The maintenance-principle verdict for one workflow."""

    model_config = {"extra": "forbid"}

    workflow: str
    change_count: float
    maintenance_saving: float
    stochastic_overhead: float
    nu0_breakeven: float
    brittle_rule_count: float
    substrate: Substrate
    reason: str


def change_count(nu0: float, growth: float, horizon: float = HORIZON_YEARS) -> float:
    """Expected specification changes over [0, T]: the integral of nu0 * exp(growth * t)."""
    if growth == 0.0:
        return nu0 * horizon
    return nu0 * math.expm1(growth * horizon) / growth


def expected_maintenance(kappa: float, nu0: float, growth: float, horizon: float = HORIZON_YEARS) -> float:
    """E[C_maint] = integral of kappa nu_w(t) dt (Chapter 3, Definition (Specification volatility))."""
    return kappa * change_count(nu0, growth, horizon)


def nu0_breakeven(profile: WorkflowProfile, horizon: float = HORIZON_YEARS) -> float:
    """The starting volatility nu0* at which the maintenance principle holds with equality."""
    gap = profile.kappa_det - profile.kappa_sto
    if gap <= 0.0:
        return math.inf
    return profile.stochastic_overhead / (gap * change_count(1.0, profile.nu_growth, horizon))


def invariant_core_rules() -> list[str]:
    """The shield's gate chain on an admissible packet trade: the invariant core that serves as external verifier."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=2_000, random_seed=DEFAULT_SEED)
    safe_case = build_packet()[0]
    decision = shield.evaluate(ProposedAction(**safe_case.raw), make_base_portfolio())
    return decision.deterministic_rules


def assess(profile: WorkflowProfile, core_size: int, horizon: float = HORIZON_YEARS) -> Assessment:
    """Apply Chapter 3's maintenance principle subject to the external-verifier constraint; fail closed."""
    n_changes, saving, breakeven = math.nan, math.nan, math.nan
    try:
        n_changes = change_count(profile.nu0, profile.nu_growth, horizon)
        # Left side of the maintenance principle: integral of (kappa_det - kappa_sto) nu_w(t) dt.
        saving = (expected_maintenance(profile.kappa_det, profile.nu0, profile.nu_growth, horizon)
                  - expected_maintenance(profile.kappa_sto, profile.nu0, profile.nu_growth, horizon))
        breakeven = nu0_breakeven(profile, horizon)
        if not all(math.isfinite(v) for v in (n_changes, saving, profile.stochastic_overhead)):
            raise ValueError("non-finite cost input")
        if profile.has_external_verifier is not True:
            substrate: Substrate = "deterministic_core"
            reason = "no external verifier: stochastic boundary refused at any cost"
        elif saving > profile.stochastic_overhead:
            substrate, reason = "stochastic_boundary", "maintenance saving exceeds C_audit + C_legal + C_incident"
        else:
            substrate, reason = "deterministic_core", "maintenance saving does not cover the stochastic overhead"
    except Exception as error:
        substrate, reason = "deterministic_core", f"failed closed on {type(error).__name__}: {error}"
    return Assessment(
        workflow=profile.name,
        change_count=n_changes,
        maintenance_saving=saving,
        stochastic_overhead=profile.stochastic_overhead,
        nu0_breakeven=breakeven,
        # illustrative, not from the text: a brittle rulebook encodes each change as one new rule
        brittle_rule_count=core_size + n_changes,
        substrate=substrate,
        reason=reason,
    )


# illustrative, not from the text: four workflows from stable to volatile
WORKFLOWS: list[WorkflowProfile] = [
    WorkflowProfile(name="restricted-list screening", nu0=1.0, nu_growth=0.0, kappa_det=5_000.0,
                    kappa_sto=4_000.0, stochastic_overhead=150_000.0, has_external_verifier=True),
    WorkflowProfile(name="counterparty document intake", nu0=6.0, nu_growth=0.2, kappa_det=25_000.0,
                    kappa_sto=8_000.0, stochastic_overhead=350_000.0, has_external_verifier=True),
    WorkflowProfile(name="trade-break exception triage", nu0=12.0, nu_growth=0.5, kappa_det=40_000.0,
                    kappa_sto=5_000.0, stochastic_overhead=300_000.0, has_external_verifier=True),
    WorkflowProfile(name="free-text client instructions", nu0=20.0, nu_growth=0.5, kappa_det=50_000.0,
                    kappa_sto=5_000.0, stochastic_overhead=200_000.0, has_external_verifier=None),
]


def run() -> tuple[list[str], list[Assessment]]:
    """The invariant core and one assessment per illustrative workflow."""
    core = invariant_core_rules()
    return core, [assess(profile, core_size=len(core)) for profile in WORKFLOWS]


def main() -> None:
    """Print the maintenance-principle table."""
    core, rows = run()
    print(f"Maintenance objection | horizon T = {HORIZON_YEARS:g} years | illustrative workflows")
    print(f"Invariant core and external verifier: {len(core)} shield rules ({core[0]} ... {core[-1]})")
    print("rulebook = rules a hard-coded rulebook would hold at T (one per change, illustrative)\n")
    print(f"{'workflow':<31}{'changes':>8}{'saving':>12}{'overhead':>11}{'nu0*':>7}"
          f"{'rulebook':>10}  substrate")
    for a in rows:
        print(f"{a.workflow:<31}{a.change_count:>8.1f}{a.maintenance_saving:>12,.0f}"
              f"{a.stochastic_overhead:>11,.0f}{a.nu0_breakeven:>7.2f}{a.brittle_rule_count:>10.0f}"
              f"  {a.substrate}")
    print()
    for a in rows:
        print(f"  {a.workflow}: {a.reason}")


if __name__ == "__main__":
    main()
