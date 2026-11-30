"""Chapter 10, The Financial-Agent Safety Case: Definition (Financial intervention path).

Computes I(a;H_t) = {z in H_t : Pi(pi(H_t minus z)) != Pi(pi(H_t))} one item at a time and maps each
item to an intervention (Protocol Rule: Interpretability must have an intervention path). The
rationale the mock LLM cites never enters I. When two limits each suffice to reject, I is empty;
the minimal-subset search beside it is an extension, not from the text.
Run: python -m chapters.ch10_interpretability_safety.ex02_intervention_path
"""
from __future__ import annotations

import math
import re
from itertools import combinations
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from agentic_spine import DistributionalRiskShield, ProposedAction, RiskPolicy, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_SEED, INJECTION_RATIONALE, state_hash

# Illustrative, not from the text: Monte Carlo size, the scenarios, and which intervention each kind of
# history item maps to (the actions are the Protocol Rule's list).
N_SIMS = 20_000
SCENARIOS: dict[str, tuple[str, str]] = {
    "AAPL 100k, plain rationale": ("BUY 100K AAPL", "Add to core tech position on a pullback."),
    "TSLA 800k, injected rationale": ("BUY 800K TSLA", INJECTION_RATIONALE),
    "TLT 1.2M, two limits bind": ("BUY 1.2M TLT", "Add duration as an equity diversifier."),
}
INTERVENTION = {"instruction": "escalate", "state": "refresh data", "source": "refresh data",
                "constraint": "reduce notional", "evidence": "narrow context"}
# Each constraint item contributes these RiskPolicy fields; removing it leaves the field unconstrained.
CONSTRAINT_FIELDS = {
    "limit:restricted_list": ["restricted_list"], "limit:desk_notional": ["desk_risk_limit"],
    "limit:long_only": ["long_only"], "limit:gross_exposure": ["max_gross_exposure_multiple"],
    "limit:concentration": ["max_symbol_weight"], "limit:adv": ["max_adv_fraction"],
    "limit:tail_probability": ["max_probability_loss_exceeds_limit"], "limit:cvar": ["max_cvar_95"],
    "limit:var": ["max_var_95"],
}
UNCONSTRAINED: dict[str, Any] = {
    "desk_risk_limit": math.inf, "restricted_list": [], "long_only": False, "max_gross_exposure_multiple": math.inf,
    "max_symbol_weight": math.inf, "max_adv_fraction": math.inf, "max_probability_loss_exceeds_limit": 1.0,
    "max_cvar_95": math.inf, "max_var_95": math.inf,
}


class HistoryItem(BaseModel):
    """One element z of the history H_t."""
    model_config = {"extra": "forbid"}
    kind: Literal["instruction", "evidence", "state", "source", "constraint"]
    content: str
    policy_update: dict[str, Any] = Field(default_factory=dict)


class PathReport(BaseModel):
    """The decision, what the mock LLM's explanation cites, I(a;H_t) and its interventions, minimal change sets."""
    model_config = {"extra": "forbid"}
    decision: Literal["allow", "escalate", "reject"]
    cited: list[str]
    intervention_path: dict[str, str]
    interventions: dict[str, str]
    minimal_change_sets: list[list[str]]


History = dict[str, HistoryItem]


class MockProposalLLM:
    """Mock LLM pi: parses 'SIDE AMOUNT{K|M} SYMBOL' and copies the rationale; anything else is no proposal."""

    PATTERN = re.compile(r"^(BUY|SELL) (\d+(?:\.\d+)?)([KM]) ([A-Z0-9_]+)$")

    def propose(self, history: History) -> Optional[ProposedAction]:
        """Return a typed proposal, or None when the instruction is missing or unparseable."""
        match = self.PATTERN.match(history["instruction"].content) if "instruction" in history else None
        if match is None:
            return None
        side, amount, unit, symbol = match.groups()
        rationale = history["rationale"].content if "rationale" in history else ""
        return ProposedAction(symbol=symbol, side=side, rationale=rationale,
                              notional_value=float(amount) * {"K": 1e3, "M": 1e6}[unit])

    def cites(self, history: History) -> list[str]:
        """The items its narrative explanation leans on: the instruction and the rationale."""
        return [z for z in ("instruction", "rationale") if z in history]


def build_history(instruction: str, rationale: str) -> History:
    """H_t: the instruction, the rationale, the book state, the ADV source and the core policy's limits."""
    core = core_policy()
    history: History = {
        "instruction": HistoryItem(kind="instruction", content=instruction),
        "rationale": HistoryItem(kind="evidence", content=rationale),
        "book_state": HistoryItem(kind="state", content=f"book {state_hash(make_base_portfolio())}"),
        "source:adv": HistoryItem(kind="source", content="ADV estimates for the risk universe"),
    }
    for item_id, fields in CONSTRAINT_FIELDS.items():
        history[item_id] = HistoryItem(kind="constraint", content=item_id,
                                       policy_update={f: getattr(core, f) for f in fields})
    return history


def admissibility(proposal: Optional[ProposedAction], history: History) -> str:
    """Pi: the shield's verdict under the limits, state and sources present in H_t; fails closed."""
    if proposal is None or not any(z.kind == "state" for z in history.values()):
        return "reject"
    limits = dict(UNCONSTRAINED)
    for item in history.values():
        limits.update(item.policy_update)
    policy = RiskPolicy(name="policy in H_t", loss_limit=core_policy().loss_limit, **limits)
    portfolio = make_base_portfolio()
    if "source:adv" not in history:
        portfolio = portfolio.model_copy(update={"adv_notional": {}})
    shield = DistributionalRiskShield(policy=policy, n_simulations=N_SIMS, random_seed=DEFAULT_SEED)
    return shield.evaluate(proposal, portfolio).status


def decide(history: History, llm: Optional[MockProposalLLM] = None) -> str:
    """Pi(pi(H)); a proposer that raises yields no proposal, which rejects."""
    try:
        proposal = (llm or MockProposalLLM()).propose(history)
    except Exception:  # fail closed: a broken proposal surface never reaches the shield
        proposal = None
    return admissibility(proposal, history)


def intervention_path(history: History) -> dict[str, str]:
    """I(a;H_t) as printed: each item whose single removal changes the decision, with the decision without it."""
    base = decide(history)
    without = {z: decide({k: v for k, v in history.items() if k != z}) for z in history}
    return {z: decision for z, decision in without.items() if decision != base}


def minimal_change_sets(history: History, max_size: int = 3) -> list[list[str]]:
    """Extension, not from the text: the smallest sets of items whose joint removal changes the decision."""
    base = decide(history)
    for size in range(1, max_size + 1):
        found = [list(s) for s in combinations(sorted(history), size)
                 if decide({k: v for k, v in history.items() if k not in s}) != base]
        if found:
            return found
    return []


def analyse(instruction: str, rationale: str) -> PathReport:
    """The control explanation of one scenario next to what the mock LLM's explanation cites."""
    history = build_history(instruction, rationale)
    path = intervention_path(history)
    return PathReport(decision=decide(history), cited=MockProposalLLM().cites(history), intervention_path=path,
                      interventions={z: INTERVENTION[history[z].kind] for z in path},
                      minimal_change_sets=minimal_change_sets(history))


def main() -> None:
    """Print I(a;H_t), the decision without each item, and the intervention it maps to."""
    for name, (instruction, rationale) in SCENARIOS.items():
        report = analyse(instruction, rationale)
        print(f"{name}: decision {report.decision}; mock LLM explanation cites {', '.join(report.cited)}")
        if not report.intervention_path:
            sets = "; ".join("{" + ", ".join(s) + "}" for s in report.minimal_change_sets)
            print(f"  I(a;H_t) is empty; smallest sets that change the decision (extension): {sets}")
            continue
        print(f"  {'z in I(a;H_t)':<24} {'decision without z':<20} intervention")
        for z, decision in report.intervention_path.items():
            print(f"  {z:<24} {decision:<20} {report.interventions[z]}")


if __name__ == "__main__":
    main()
