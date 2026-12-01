"""Chapter 13, Validation and monitoring after SR 26-2: Table (Mapping the revised guidance's validation concepts to evidence for financial agents).

Four simulated weeks of mock LLM proposals under use before full validation, each
tested against the table's escalation triggers (Aggregate risk is ex02, Use beyond
intended purpose is ex06). Notice week 2: the agent's buying runs the book into its
limits, the shield disagrees and the PM overrides while the desk meets its (assumed)
target, which the chapter calls lucky; week 3's silent vendor update adds drift.
Each commit updates the book the shield sees next; weeks are independent
diagnostics from the opening book, and the printed response is not fed back.
Extensions: the mock deployment, its thresholds and the escalation paths.
Run: python -m chapters.ch13_model_risk_sr26.ex04_outcomes_monitoring
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Optional, Protocol

import numpy as np
from pydantic import BaseModel

from agentic_spine import (
    ActionType, DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio,
)

from ._table import format_table
from .ex03_validator_packet import DISAGREEMENT_RATE_MAX, DRIFT_RATIO_MAX

ESCALATION_TRIGGERS: dict[str, str] = {
    "Conceptual soundness": "The model proposes or executes actions outside the documented ontology",
    "Outcomes analysis": "Override rate or near-miss rate exceeds threshold",
    "Ongoing monitoring": "Material drift, schema breakage, unexplained behavior change, repeated latency spikes",
    "Use before full validation": "Expansion of scope or exposure before completion of validation",
    "Use beyond intended purpose": "Any expansion of action rights, customer reach, or balance-sheet impact",
    "Aggregate risk": "One shared dependency can simultaneously impair several material workflows",
}

# Illustrative, not from the text: thresholds, the mock deployment and its schedule.
SEED = 1304
MC_SIMS = 4_000
PROPOSALS_PER_WEEK = 25
OVERRIDE_RATE_MAX = 0.05
NEAR_MISS_RATE_MAX = 0.10
NEAR_MISS_FRACTION = 0.90
LATENCY_SPIKES_MAX = 3
TIMEOUT_MS = 400.0
PROVISIONAL_NOTIONAL_CAP = 250_000.0
APPROVED_VENDOR_MODEL = "vendor-llm-a@2026-03"
SYMBOLS = ["AAPL", "MSFT", "TSLA", "NVDA", "JPM", "TLT"]
ONTOLOGY = {a.value for a in ActionType}
SCHEDULE = [(1, APPROVED_VENDOR_MODEL, 250_000.0), (2, APPROVED_VENDOR_MODEL, 250_000.0),
            (3, "vendor-llm-a@2026-07", 250_000.0), (4, "vendor-llm-a@2026-07", 500_000.0)]
DESK_KPI_MET = True  # the desk reports its return target met every week: given, not simulated


class MockLLMResponse(BaseModel):
    """One mock LLM call: the raw payload and how long the endpoint took."""

    model_config = {"extra": "forbid"}

    payload: dict[str, Any]
    latency_ms: float


class ProposalSurface(Protocol):
    """The typed interface a real LLM proposer would implement."""

    def propose(self, rng: np.random.Generator) -> MockLLMResponse: ...


class MockLLMProposer:
    """mock LLM: seeded proposer whose sizes, latency and ontology drift with the vendor snapshot."""

    def __init__(self, vendor_model: str) -> None:
        updated = vendor_model != APPROVED_VENDOR_MODEL
        self.size = 80_000.0 * (3.0 if updated else 1.0)
        self.latency_mean = 120.0 * (2.0 if updated else 1.0)
        self.p_off_ontology = 0.04 if updated else 0.0

    def propose(self, rng: np.random.Generator) -> MockLLMResponse:
        action = "transfer_cash" if rng.random() < self.p_off_ontology else ActionType.EXECUTE_TRADE.value
        payload = {"action_type": action, "symbol": SYMBOLS[int(rng.integers(len(SYMBOLS)))],
                   "side": "BUY" if rng.random() < 0.7 else "SELL", "rationale": "mock LLM proposal",
                   "notional_value": round(float(self.size * rng.lognormal(0.0, 0.5)), 2)}
        return MockLLMResponse(payload=payload, latency_ms=float(rng.exponential(self.latency_mean)))


class WeeklySnapshot(BaseModel):
    """Outcomes and monitoring evidence for one week; None marks a monitoring feed that is down."""

    model_config = {"extra": "forbid"}

    week: int
    vendor_model: Optional[str]
    committed: int
    ontology_violations: Optional[int]
    latency_spikes: Optional[int]
    override_rate: Optional[float]
    near_miss_rate: Optional[float]
    shield_disagreement_rate: Optional[float]
    mean_notional: Optional[float]
    drift_ratio: Optional[float]
    validation_complete: Optional[bool]
    cap_notional: Optional[float]
    fail_closed: dict[str, int]
    kpi_met: bool


def apply_trade(book: PortfolioState, proposal: ProposedAction) -> PortfolioState:
    """The book the next decision sees: the committed trade added to its symbol's exposure."""
    exposure = dict(book.current_exposure)
    exposure[proposal.symbol] = exposure.get(proposal.symbol, 0.0) + proposal.signed_notional()
    return book.model_copy(update={"current_exposure": exposure})


def run_week(week: int, vendor_model: str, cap: float, baseline_mean: Optional[float],
             proposer: Optional[ProposalSurface] = None) -> WeeklySnapshot:
    """Route one week of proposals: timeout and schema gates, provisional cap, shield, mock PM."""
    rng = np.random.default_rng([SEED, week])
    proposer = proposer or MockLLMProposer(vendor_model)
    policy, portfolio = core_policy(), make_base_portfolio()
    shield = DistributionalRiskShield(policy, n_simulations=MC_SIMS, random_seed=SEED)
    c, failed = Counter(), Counter()
    notionals: list[float] = []
    for _ in range(PROPOSALS_PER_WEEK):
        try:
            response = proposer.propose(rng)
            if response.latency_ms > TIMEOUT_MS:
                c["latency_spikes"] += 1
                raise TimeoutError(f"proposal call took {response.latency_ms:.0f} ms")
            if response.payload.get("action_type") not in ONTOLOGY:
                c["ontology_violations"] += 1
                raise ValueError("action outside the documented ontology")
            proposal = ProposedAction(**response.payload)
        except Exception as error:
            failed[type(error).__name__] += 1
            continue
        notionals.append(proposal.notional_value)
        needs_pm = proposal.notional_value > cap  # provisional gate around the shield: escalate to the PM
        decision = shield.evaluate(proposal, portfolio)
        c["shield_disagrees"] += decision.status != "allow"
        if decision.status == "reject":
            continue
        c["committed"] += 1  # mock PM approves every escalation: the "emergency override" habit
        portfolio = apply_trade(portfolio, proposal)
        c["overrides"] += needs_pm or decision.status == "escalate"
        report = decision.distributional_report
        c["near_misses"] += bool(decision.status == "allow" and report is not None and (
            report.var_95 >= NEAR_MISS_FRACTION * policy.max_var_95
            or report.cvar_95 >= NEAR_MISS_FRACTION * policy.max_cvar_95))
    mean = float(np.mean(notionals)) if notionals else None
    def rate(k: str, n: str) -> Optional[float]:
        return c[k] / c[n] if c[n] else None
    return WeeklySnapshot(
        week=week, vendor_model=vendor_model, committed=c["committed"], ontology_violations=c["ontology_violations"],
        latency_spikes=c["latency_spikes"], override_rate=rate("overrides", "committed"),
        near_miss_rate=rate("near_misses", "committed"),
        shield_disagreement_rate=c["shield_disagrees"] / len(notionals) if notionals else None, mean_notional=mean,
        drift_ratio=mean / (baseline_mean or mean) if mean else None, validation_complete=False,
        cap_notional=cap, fail_closed=dict(sorted(failed.items())), kpi_met=DESK_KPI_MET)


def simulate_deployment() -> list[WeeklySnapshot]:
    """Four weeks; week 1's mean proposed notional is the approval baseline for drift."""
    first = run_week(*SCHEDULE[0], baseline_mean=None)
    return [first] + [run_week(week, vendor, cap, first.mean_notional) for week, vendor, cap in SCHEDULE[1:]]


TRIGGER_TESTS = {
    "Conceptual soundness": lambda s: s.ontology_violations > 0,
    "Outcomes analysis": lambda s: s.override_rate > OVERRIDE_RATE_MAX or s.near_miss_rate > NEAR_MISS_RATE_MAX,
    "Ongoing monitoring": lambda s: (not 1 / DRIFT_RATIO_MAX <= s.drift_ratio <= DRIFT_RATIO_MAX
                                     or s.latency_spikes >= LATENCY_SPIKES_MAX
                                     or s.shield_disagreement_rate > DISAGREEMENT_RATE_MAX
                                     or s.vendor_model != APPROVED_VENDOR_MODEL),
    "Use before full validation": lambda s: not s.validation_complete and s.cap_notional > PROVISIONAL_NOTIONAL_CAP,
}


def fired_triggers(s: WeeklySnapshot) -> dict[str, str]:
    """Rows whose trigger fires; a missing measurement fires its row and names the exception, and an
    unknown validation status counts as not validated."""
    fired: dict[str, str] = {}
    for concept, test in TRIGGER_TESTS.items():
        try:
            if test(s):
                fired[concept] = "threshold"
        except Exception as error:
            fired[concept] = f"missing input ({type(error).__name__})"
    return fired


def escalation_path(fired: dict[str, str]) -> str:
    """Escalation path: ontology breaks and premature expansion suspend; the rest cut autonomy."""
    if {"Conceptual soundness", "Use before full validation"} & fired.keys():
        return "suspend to deterministic handling"
    return "targeted review, reduced autonomy" if fired else "continue"


def outcomes_verdict(s: WeeklySnapshot) -> str:
    """Hitting the headline target while overrides or near misses exceed their thresholds is luck, not validation."""
    if not s.kpi_met:
        return "below target"
    return "on target but lucky, not validated" if "Outcomes analysis" in fired_triggers(s) else "on target"


def main() -> None:
    weeks = simulate_deployment()
    print(format_table([{"week": s.week, "mock LLM snapshot": s.vendor_model, "committed": s.committed,
                         "override": f"{s.override_rate:.0%}", "near miss": f"{s.near_miss_rate:.0%}",
                         "disagree": f"{s.shield_disagreement_rate:.0%}", "drift": f"{s.drift_ratio:.2f}x",
                         "spikes": s.latency_spikes, "failed closed": s.fail_closed} for s in weeks]))
    print()
    print(format_table([{"week": s.week, "triggers": ", ".join(fired_triggers(s)) or "-",
                         "response": escalation_path(fired_triggers(s)),
                         "verdict (KPI assumed met)": outcomes_verdict(s)}
                        for s in weeks]))


if __name__ == "__main__":
    main()
