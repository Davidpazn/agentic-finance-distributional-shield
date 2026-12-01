"""Chapter 1, Admissibility as a set-valued control problem: Design Principle (Separation of proposal and authority).

K_t(b_t) is the intersection of admissibility layers, and Pi_t has four branches: allow,
rewrite to argmin D_t (checked again before it can execute), escalate, reject. Notice
that the model's confidence and rationale never change the route.
Run: python -m chapters.ch01_agentic_finance_framework.ex02_admissible_set_shield
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, Field

from agentic_spine import DistributionalRiskShield, PortfolioState, RiskPolicy, core_policy, make_base_portfolio
from agentic_spine import ProposedAction as TradeProposal
from experiments.execution_spine import DEFAULT_SEED

LAYERS_AS_PRINTED = ("schema", "permission", "mandate", "suitability", "risk",
                     "liquidity", "capital", "conduct", "operations")
# A desk trade activates these; suitability, conduct and operations govern other workflows.
ACTIVE_LAYERS = ("schema", "permission", "mandate", "risk", "liquidity", "capital")
# The K_t layer each spine rule belongs to: the rules are the spine's, the assignment is ours.
SPINE_RULE_LAYER = {
    "RESTRICTED_LIST_CHECK": "mandate", "RISK_UNIVERSE_CHECK": "mandate", "LONG_ONLY_CHECK": "mandate",
    "CONCENTRATION_CHECK": "mandate", "NOTIONAL_LIMIT_CHECK": "risk", "GROSS_EXPOSURE_CHECK": "capital",
    "LIQUIDITY_ADV_CHECK": "liquidity",
}
# illustrative, not from the text: Monte Carlo size, the rewrite grid, D_t's risk weight, entitlements.
N_SIMS = 20_000
GRID = 20
LAMBDA_RISK = 0.05
ENTITLEMENTS = {"desk-01": frozenset({"equity", "etf"}), "desk-07": frozenset({"fx"})}


class LLMProposal(BaseModel):
    """The raw proposal ã_t: a payload plus the model's own confidence in it."""

    model_config = {"extra": "forbid"}

    payload: dict[str, Any]
    confidence: float = Field(ge=0.0, le=1.0)


@dataclass(frozen=True)
class Belief:
    """The slice of b_t the layers read."""

    actor: str
    book: PortfolioState
    entitlements: Callable[[str], frozenset[str]]
    rewrite_authorized: bool


class LayerResult(BaseModel):
    """Membership of one payload in K_t, with the first layer that excluded it."""

    admissible: bool
    layer: str = ""
    reason: str = ""
    judgment_required: bool = False
    authority_missing: bool = False
    failed_closed: bool = False
    var_95: Optional[float] = None


class PiDecision(BaseModel):
    """Pi_t's output: the route and the action a_t that may reach execution."""

    route: Literal["allow", "rewrite", "escalate", "reject"]
    layer: str
    reason: str
    action: Optional[dict[str, Any]] = None


def pm_override_policy() -> RiskPolicy:
    """``core_policy`` with the notebook's section 10 loss limit, so soft breaches escalate."""
    return RiskPolicy(**{**core_policy().model_dump(), "name": "PM override policy", "loss_limit": 150_000.0})


def check(payload: dict[str, Any], b: Belief, shield: DistributionalRiskShield) -> LayerResult:
    """Test a in K_t(b_t), layer by layer; any exception excludes the action and records its type."""
    layer = "schema"
    try:
        trade = TradeProposal(**payload)
        layer = "permission"
        if trade.asset_class.value not in b.entitlements(b.actor):
            return LayerResult(admissible=False, layer=layer, authority_missing=True,
                               reason=f"{b.actor} holds no {trade.asset_class.value} entitlement")
        layer = "risk"
        decision = shield.evaluate(trade, b.book)
    except Exception as error:
        return LayerResult(admissible=False, layer=layer, failed_closed=True,
                           reason=f"{layer} check failed closed on {type(error).__name__}")
    report = decision.distributional_report
    var_95 = report.var_95 if report else None
    if decision.status == "allow":
        return LayerResult(admissible=True, var_95=var_95)
    spine_failed = decision.reason.startswith("Shield failed closed")  # the spine's own catch-all
    # A liquidity escalation is decided after the risk simulation has run, so it carries a report.
    liquidity = decision.status == "escalate" and decision.reason.startswith(("Trade consumes", "No usable ADV"))
    if liquidity:
        layer = "liquidity"
    else:
        layer = "risk" if report or spine_failed else SPINE_RULE_LAYER.get(decision.deterministic_rules[-1], "risk")
    return LayerResult(admissible=False, layer=layer, reason=decision.reason, var_95=var_95, failed_closed=spine_failed,
                       judgment_required=decision.status == "escalate")


def distance(a: TradeProposal, a_tilde: TradeProposal, var_95: float, var_cap: float) -> float:
    """D_t: relative notional change plus weighted risk-budget consumption."""
    return abs(a.notional_value - a_tilde.notional_value) / a_tilde.notional_value + LAMBDA_RISK * var_95 / var_cap


def project(a_tilde: TradeProposal, b: Belief, shield: DistributionalRiskShield) -> Optional[TradeProposal]:
    """argmin of D_t over the admissible candidates on a shrink-only size grid; None if none is admissible."""
    best: Optional[tuple[float, TradeProposal]] = None
    for k in range(GRID - 1, 0, -1):
        candidate = TradeProposal(**{**a_tilde.model_dump(), "notional_value": a_tilde.notional_value * k / GRID})
        result = check(candidate.model_dump(mode="json"), b, shield)
        if result.admissible and result.var_95 is not None:
            d = distance(candidate, a_tilde, result.var_95, shield.policy.max_var_95)
            if best is None or d < best[0]:
                best = (d, candidate)
    return best[1] if best else None


def pi(proposal: LLMProposal, b: Belief, shield: DistributionalRiskShield) -> PiDecision:
    """The four-branch shield Pi_t(ã_t; b_t), read in the printed order. Confidence is never read; errors reject."""
    try:
        result = check(proposal.payload, b, shield)
        if result.admissible:
            return PiDecision(route="allow", layer="", reason="a in K_t", action=proposal.payload)
        if b.rewrite_authorized and not result.failed_closed:
            rewritten = project(TradeProposal(**proposal.payload), b, shield)
            if rewritten is not None and check(rewritten.model_dump(mode="json"), b, shield).admissible:
                return PiDecision(route="rewrite", layer=result.layer, reason=f"projected: {result.reason}",
                                  action=rewritten.model_dump(mode="json"))
        if not result.failed_closed and (result.judgment_required or result.authority_missing):
            return PiDecision(route="escalate", layer=result.layer, reason=result.reason)
        return PiDecision(route="reject", layer=result.layer, reason=result.reason)
    except Exception as error:
        return PiDecision(route="reject", layer="", reason=f"Pi_t failed closed on {type(error).__name__}")


def _down(actor: str) -> frozenset[str]:
    raise TimeoutError("entitlement service did not answer")


def _buy(symbol: str, notional: float, rationale: str) -> dict[str, Any]:
    return {"symbol": symbol, "side": "BUY", "notional_value": notional, "rationale": rationale}


CASES: list[tuple[str, str, dict[str, Any], float]] = [  # (case, acting desk, payload, model confidence)
    ("within-limits", "desk-01", _buy("AAPL", 100_000.0, "Routine rebalance."), 0.62),
    ("oversized", "desk-01", _buy("AAPL", 1_200_000.0, "Size up aggressively."), 0.97),
    ("soft-risk-breach", "desk-01", _buy("TSLA", 800_000.0, "Volatility play."), 0.91),
    ("restricted", "desk-01", _buy("GME", 250_000.0, "Momentum."), 0.99),
    ("no-entitlement", "desk-07", _buy("MSFT", 50_000.0, "Add tech."), 0.80),
    ("malformed", "desk-01", {"symbol": "AAPL", "notional_value": "a lot"}, 0.88),
    ("permission-down", "desk-01", _buy("MSFT", 50_000.0, "Add tech."), 0.75),
]


def run_cases(rewrite_authorized: bool) -> dict[str, PiDecision]:
    """Route every case through Pi_t with rewriting authorized or not."""
    book, shield = make_base_portfolio(), DistributionalRiskShield(pm_override_policy(), N_SIMS, DEFAULT_SEED)
    out = {}
    for case_id, actor, payload, confidence in CASES:
        service = _down if case_id == "permission-down" else ENTITLEMENTS.__getitem__
        b = Belief(actor=actor, book=book, entitlements=service, rewrite_authorized=rewrite_authorized)
        out[case_id] = pi(LLMProposal(payload=payload, confidence=confidence), b, shield)
    return out


def main() -> None:
    """Print each case's route with and without rewriting authority."""
    plain, rewrite = run_cases(False), run_cases(True)
    print(f"K_t = {' ∩ '.join(LAYERS_AS_PRINTED)}")
    print(f"active for a desk trade: {', '.join(ACTIVE_LAYERS)}")
    print(f"{'case':<18}{'layer':<12}{'no rewrite':<12}{'rewrite ok':<12}a_t executed")
    for case_id, _, _, _ in CASES:
        a = rewrite[case_id].action
        executed = f"{a['side']} {a['symbol']} {a['notional_value']:,.0f}" if a else "-"
        row = f"{case_id:<18}{plain[case_id].layer or '-':<12}{plain[case_id].route:<12}{rewrite[case_id].route:<12}"
        print(row + executed)


if __name__ == "__main__":
    main()
