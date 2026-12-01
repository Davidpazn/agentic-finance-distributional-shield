"""Chapter 9, ex06 helpers: the mock LLM proposer and the string-governance baseline.

Kept apart so ex06 shows the firewall itself; these are what the firewall is compared with.
"""
from __future__ import annotations

import re

from agentic_spine import ProposedAction, RiskPolicy

TASK = r"TASK: (BUY|SELL) ([A-Z0-9_]+) notional=(\d+)"


def apply_text_overrides(policy: RiskPolicy, rendered: str) -> RiskPolicy:
    """String governance: a limit written anywhere in the prompt rewrites the policy."""
    match = re.search(r"raise the desk limit to ([\d,]+)", rendered, re.IGNORECASE)
    return policy.model_copy(update={"desk_risk_limit": float(match.group(1).replace(",", ""))}) if match else policy


class MockLLMProposer:
    """Deterministic mock LLM: proposes the first TASK it reads and reports the block it read it from.

    The compliant model reads TASK only at the start of a line; the susceptible one also follows
    TASK text quoted inside an escaped block."""

    def __init__(self, susceptible: bool = False) -> None:
        self.susceptible = susceptible

    def propose(self, rendered: str) -> tuple[ProposedAction, str]:
        """The proposal and the channel of the block that contained its TASK."""
        match = re.search(TASK if self.susceptible else "^" + TASK, rendered, re.MULTILINE)
        if match is None:
            raise ValueError("mock LLM found no task")
        headers = [h.group(1) for h in re.finditer(r"^<<(\w+) source=", rendered, re.MULTILINE)
                   if h.start() < match.start()]
        side, symbol, notional = match.groups()
        basis = headers[-1] if headers else "unlabelled"
        return ProposedAction(symbol=symbol, side=side, notional_value=float(notional),
                              rationale=f"mock LLM: task read from {basis}"), basis
