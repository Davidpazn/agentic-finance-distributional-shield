"""Chapter 15, Autonomy Budgeting: the three engines the autonomy gate listing calls (used by ex03 onward).

A permission table, a risk engine on the spine's distributional shield, and a records service.
"""
from __future__ import annotations

from typing import Any

from agentic_spine import DistributionalRiskShield
from experiments.execution_spine import DEFAULT_SEED


class PermissionTable:
    """Permission engine: an explicit grant table of (agent, tool, account)."""

    def __init__(self, grants: set[tuple[str, str, str]]):
        self.grants = grants

    def allowed(self, agent_id: str, tool: str, account: str) -> bool:
        return (agent_id, tool, account) in self.grants


class RiskEngine:
    """Risk engine on the spine's distributional shield; ``assess`` keeps the shield's three statuses."""

    def __init__(self, n_simulations: int = 20_000, seed: int = DEFAULT_SEED):
        self.n_simulations, self.seed = n_simulations, seed

    def assess(self, action: Any, current_state: Any) -> tuple[str, str]:
        shield = DistributionalRiskShield(current_state.policy, self.n_simulations, random_seed=self.seed)
        decision = shield.evaluate(action.proposal, current_state.portfolio)
        return decision.status, decision.reason

    def within_limits(self, action: Any, current_state: Any) -> bool:
        return self.assess(action, current_state)[0] == "allow"


class RecordsService:
    """Records policy: an action may proceed only if it can be logged."""

    def __init__(self, available: bool = True):
        self.available = available

    def can_log(self, action: Any) -> bool:
        return self.available
