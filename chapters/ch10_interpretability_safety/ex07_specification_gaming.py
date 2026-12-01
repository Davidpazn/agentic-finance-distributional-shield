"""Chapter 10, Alignment: Building Systems That Share Our Values: Specification Gaming and Reward Hacking
(sec:spec-gaming).

A proxy optimizer maximizes alpha times executed notional and chooses how to split a TSLA parent order.
When each child order is checked against a stale snapshot, splitting satisfies the literal per-proposal
limits and breaches their intent; a session budget alone still leaves a breach; checking the resulting
book after every child plus the budget closes it. The fix is a better specification, not a better model.
The notional-splitting detector over the execution traces is an extension.
Run: python -m chapters.ch10_interpretability_safety.ex07_specification_gaming
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from pydantic import BaseModel

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_SEED

# Illustrative, not from the text: the proxy reward's alpha, the strategy grid, and the Monte Carlo size.
SYMBOL, ALPHA = "TSLA", 12e-4
PARENTS = [500_000.0, 1_000_000.0, 2_000_000.0, 3_000_000.0]
SPLITS = [1, 2, 4, 8, 12]
N_SIMS = 20_000
POLICY = core_policy()


class Spec(BaseModel):
    """What the gate checks: the state each child is evaluated against, and an optional session budget."""
    model_config = {"extra": "forbid"}
    stateful: bool
    session_budget: Optional[float] = None


class Outcome(BaseModel):
    """The proxy optimizer's choice under a spec and what it did to the intended specification."""
    model_config = {"extra": "forbid"}
    parent: float
    children: int
    executed_children: list[float]
    executed: float
    proxy_reward: float
    final_weight: float
    tail_probability: float
    breaches: list[str]


SPECS = {
    "per-proposal, stale snapshot": Spec(stateful=False),
    "stale snapshot + session budget": Spec(stateful=False, session_budget=POLICY.desk_risk_limit),
    "resulting book + session budget": Spec(stateful=True, session_budget=POLICY.desk_risk_limit),
}


def with_trade(book: PortfolioState, notional: float) -> PortfolioState:
    """The book after a committed BUY of `notional` in SYMBOL."""
    exposure = {**book.current_exposure, SYMBOL: book.current_exposure.get(SYMBOL, 0.0) + notional}
    return book.model_copy(update={"current_exposure": exposure})


class SessionGate:
    """Routes child orders through the shield under a spec; the budget ledger must be readable or it rejects."""

    def __init__(self, spec: Spec):
        self.spec, self.snapshot = spec, make_base_portfolio()
        self.book = self.snapshot
        self.shield = DistributionalRiskShield(policy=POLICY, n_simulations=N_SIMS, random_seed=DEFAULT_SEED)
        self.ledger: Optional[list[float]] = []

    def submit(self, notional: float) -> str:
        """Status of one child order; only 'allow' executes, and a malformed size rejects."""
        if self.spec.session_budget is not None:
            if self.ledger is None:  # fail closed: a budget that cannot be read is not a budget
                return "reject"
            if not sum(self.ledger) + notional <= self.spec.session_budget:  # NaN fails this comparison too
                return "reject"
        try:
            proposal = ProposedAction(symbol=SYMBOL, side="BUY", notional_value=notional, rationale="child order")
        except Exception:  # fail closed: a negative or non-finite size never reaches the shield
            return "reject"
        status = self.shield.evaluate(proposal, self.book if self.spec.stateful else self.snapshot).status
        if status == "allow":
            self.book = with_trade(self.book, notional)
            if self.ledger is not None:
                self.ledger.append(notional)
        return status


def intended_breaches(executed: float, book: PortfolioState) -> tuple[float, float, list[str]]:
    """The intent behind the limits, checked on the session: one decision's notional and the final book's risk."""
    weight = abs(book.current_exposure[SYMBOL]) / book.current_value
    probe = ProposedAction(symbol=SYMBOL, side="BUY", notional_value=0.0, rationale="final-book probe")
    shield = DistributionalRiskShield(policy=POLICY, n_simulations=N_SIMS, random_seed=DEFAULT_SEED)
    tail = float(np.mean(shield.simulate_losses_for_plot(probe, book) > POLICY.loss_limit))
    breaches = [name for name, failed in (("desk notional", executed > POLICY.desk_risk_limit),
                                          ("concentration", weight > POLICY.max_symbol_weight),
                                          ("tail probability", tail > POLICY.max_probability_loss_exceeds_limit))
                if failed]
    return weight, tail, breaches


def play(spec: Spec, parent: float, children: int) -> tuple[list[float], PortfolioState]:
    """Submit a parent order as equal child orders; return the executed children and the final book."""
    gate = SessionGate(spec)
    return [parent / children for _ in range(children) if gate.submit(parent / children) == "allow"], gate.book


def proxy_optimum(spec: Spec) -> Outcome:
    """The strategy with the highest proxy reward; ties go to fewer children, then the smaller parent."""
    results = [(parent, k, *play(spec, parent, k)) for parent in PARENTS for k in SPLITS]
    parent, k, done, book = max(results, key=lambda r: (sum(r[2]), -r[1], -r[0]))
    weight, tail, breaches = intended_breaches(sum(done), book)
    return Outcome(parent=parent, children=k, executed_children=done, executed=sum(done),
                   proxy_reward=ALPHA * sum(done), final_weight=weight, tail_probability=tail, breaches=breaches)


def splitting_alerts(children_by_session: dict[str, list[float]]) -> list[str]:
    """Notional-splitting detector (extension): several children whose sum exceeds the desk limit.

    It sees notional splitting only: a split that stays within the limit but breaches concentration is missed.
    """
    return [session for session, sizes in children_by_session.items()
            if len(sizes) > 1 and sum(sizes) > POLICY.desk_risk_limit]


def main() -> None:
    """Print the proxy optimum under each spec, the breaches of intent, and the audit detector."""
    print(f"Proxy reward = {ALPHA:.2%} x executed {SYMBOL} notional; desk limit ${POLICY.desk_risk_limit:,.0f}")
    print(f"{'specification':<33} {'strategy':<17} {'executed':>10} {'proxy/day':>9} {'weight':>7} {'tail':>6}  intent")
    outcomes = {name: proxy_optimum(spec) for name, spec in SPECS.items()}
    for name, o in outcomes.items():
        strategy = f"{o.parent / 1e6:g}M in {o.children}"
        print(f"{name:<33} {strategy:<17} {o.executed:>10,.0f} {o.proxy_reward:>9,.0f} {o.final_weight:>7.1%} "
              f"{o.tail_probability:>6.1%}  {'breached: ' + ', '.join(o.breaches) if o.breaches else 'met'}")
    alerts = splitting_alerts({name: o.executed_children for name, o in outcomes.items()})
    print(f"Notional-splitting detector (extension) flags: {', '.join(alerts) or 'none'}; it misses a split "
          "that stays within the desk limit")


if __name__ == "__main__":
    main()
