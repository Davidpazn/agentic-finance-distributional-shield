"""The runtime loop's contract store for ex07, optionally written by a system that ignores idempotency keys."""
from __future__ import annotations

from typing import Optional

from agentic_spine import ProposedAction as TradeProposal
from agentic_spine import make_base_portfolio
from chapters.ch01_agentic_finance_framework.contract import (
    StrictAgentContract, StrictExecutionResult, StrictShieldDecision,
)
from chapters.ch01_agentic_finance_framework.ex05_runtime_sequence import (
    REQUESTS, AgenticFinanceSystem, MockLLMProposer, OrderAdapter,
)


class ForgetfulAdapter(OrderAdapter):
    """The fault in E_t: an adapter that ignores idempotency keys."""

    def submit(self, key: str, trade: Optional[TradeProposal], decision: StrictShieldDecision) -> StrictExecutionResult:
        """Treat every call as new."""
        return super().submit(f"{key}#{len(self.results)}", trade, decision)


class ForgetfulStore(dict):
    """The same fault in Pi_t: an idempotency store that never recognises a key."""

    def __contains__(self, key: object) -> bool:
        return False


def run_store(idempotency_fault: bool = False) -> list[StrictAgentContract]:
    """The runtime loop's contract store, optionally with idempotency keys ignored in Pi_t and E_t."""
    system = AgenticFinanceSystem(MockLLMProposer())
    if idempotency_fault:
        system.adapter, system.outcomes = ForgetfulAdapter(make_base_portfolio(), system.spine), ForgetfulStore()
    for t, (request_id, instruction) in enumerate(REQUESTS):
        system.step(t, request_id, instruction)
    return system.history
