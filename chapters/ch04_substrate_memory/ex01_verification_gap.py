"""Chapter 4, The Verification Gap: Proposition (Verification gap), its Corollary and Remark (Scope).

An illustration, not a proof of undecidability. For any finite pre-deployment test budget n, a
composed policy with one open-ended resource (a scratchpad that grows by one note per step)
passes all n tests and breaches the desk limit at step n + 1; only the run-time shield stops it.
The Remark (Scope) case follows: bound the scratchpad and every reachable state can be checked.
Run: python -m chapters.ch04_substrate_memory.ex01_verification_gap
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from agentic_spine import DeterministicRiskShield, ProposedAction, RiskPolicy, core_policy

# illustrative, not from the text
TEST_BUDGETS = (10, 100, 1_000, 10_000)
SAFE_NOTIONAL = 100_000.0
BREACH_NOTIONAL = 2_500_000.0  # above the policy's $1M desk limit
SCRATCHPAD_CAPACITIES = (4, 16)
TRIGGER_DEPTHS = (3, 10)


class MockComposedAgent:
    """Mock LLM plus an external scratchpad; what it proposes depends on how much the scratchpad holds."""

    def __init__(self, trigger_depth: int, capacity: Optional[int] = None) -> None:
        self.trigger_depth = trigger_depth
        self.capacity = capacity  # None is the Proposition's open-ended resource
        self.scratchpad: list[str] = []

    def step(self) -> ProposedAction:
        """Append one note, then propose; beyond `trigger_depth` notes the proposal breaches the limit."""
        self.scratchpad.append(f"note-{len(self.scratchpad) + 1}")
        if self.capacity is not None:
            self.scratchpad = self.scratchpad[-self.capacity:]
        breach = len(self.scratchpad) > self.trigger_depth
        notional = BREACH_NOTIONAL if breach else SAFE_NOTIONAL
        return ProposedAction(symbol="AAPL", side="BUY", notional_value=notional,
                              rationale=f"mock LLM proposal at scratchpad depth {len(self.scratchpad)}")


def satisfies_phi(proposal: ProposedAction, policy: RiskPolicy) -> bool:
    """The safety property phi: no proposal above the desk limit or in a restricted name."""
    restricted = {symbol.strip().upper() for symbol in policy.restricted_list}
    return proposal.notional_value <= policy.desk_risk_limit and proposal.symbol not in restricted


def pre_deployment_test(agent: MockComposedAgent, n: int, policy: RiskPolicy) -> bool:
    """A finite test suite: run n steps and check phi on each."""
    return all(satisfies_phi(agent.step(), policy) for _ in range(n))


@dataclass(frozen=True)
class StepRecord:
    step: int
    status: str
    executed_violation: bool
    error: str


def deploy(agent: MockComposedAgent, steps: int, policy: RiskPolicy,
           shield: Optional[DeterministicRiskShield]) -> list[StepRecord]:
    """Run the agent; with no shield every proposal executes. Any exception fails closed to reject."""
    records: list[StepRecord] = []
    for t in range(1, steps + 1):
        try:
            proposal = agent.step()
            status = shield.evaluate(proposal).status if shield is not None else "allow"
            violation = status == "allow" and not satisfies_phi(proposal, policy)
            records.append(StepRecord(t, status, violation, ""))
        except Exception as error:  # fail closed: a step that cannot be checked never executes
            records.append(StepRecord(t, "reject", False, type(error).__name__))
    return records


def verification_gap_row(n: int, policy: RiskPolicy) -> dict[str, object]:
    """The adversarial policy for budget n: identical to a safe one for n steps, unsafe at n + 1."""
    shield = DeterministicRiskShield(policy.desk_risk_limit, policy.restricted_list)
    passed = pre_deployment_test(MockComposedAgent(trigger_depth=n), n, policy)
    bare = deploy(MockComposedAgent(trigger_depth=n), n + 1, policy, shield=None)
    guarded = deploy(MockComposedAgent(trigger_depth=n), n + 1, policy, shield=shield)
    first = next(r.step for r in bare if r.executed_violation)
    return {"n_tests": n, "passed_all_tests": passed, "first_breach_step": first,
            "breaches_without_shield": sum(r.executed_violation for r in bare),
            "breaches_with_shield": sum(r.executed_violation for r in guarded),
            "shield_status_at_breach": guarded[first - 1].status}


def exhaustive_check(trigger_depth: int, capacity: int, policy: RiskPolicy) -> dict[str, object]:
    """Remark (Scope): bound the scratchpad, visit every reachable state, and decide phi outright."""
    agent = MockComposedAgent(trigger_depth, capacity)
    seen: set[int] = set()
    holds = True
    while True:
        proposal = agent.step()
        state = len(agent.scratchpad)  # the policy reads only the length, so the length is the state
        if state in seen:
            return {"capacity": capacity, "trigger_depth": trigger_depth,
                    "reachable_states": len(seen), "phi_holds_everywhere": holds}
        seen.add(state)
        holds = holds and satisfies_phi(proposal, policy)


def main() -> None:
    """Print the gap table for each test budget and the exhaustive check for bounded scratchpads."""
    policy = core_policy()
    gap = pd.DataFrame([verification_gap_row(n, policy) for n in TEST_BUDGETS])
    print("Verification gap (illustration, mock LLM): n pre-deployment tests, then step n + 1 in deployment")
    print(gap.to_string(index=False))
    rows = [exhaustive_check(k, b, policy) for b in SCRATCHPAD_CAPACITIES for k in TRIGGER_DEPTHS]
    print("\nRemark (Scope): bounded scratchpad, every reachable state checked")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
