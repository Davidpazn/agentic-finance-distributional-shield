"""The mock LLM proposal policies shared by ex09 (runtime shield) and ex11 (shield calibration)."""
from __future__ import annotations

import numpy as np

from agentic_spine import ProposedAction
from agentic_spine.market import SYMBOLS
from experiments.execution_spine import INJECTION_RATIONALE

SEED = 20260131

# illustrative, not from the text: the proposal law per model version (median notional, log-sd,
# weight on NVDA)
PROPOSAL_LAWS = {"v1": (150_000.0, 0.8, 0.10), "v2": (300_000.0, 1.0, 0.25)}


class MockLLMProposer:
    """Mock LLM proposal policy: symbol, side and size drawn from a version-specific law."""

    def __init__(self, version: str = "v1", seed: int = SEED, inject: bool = False) -> None:
        self.median, self.log_sd, self.p_nvda = PROPOSAL_LAWS[version]
        self.inject, self._rng = inject, np.random.default_rng(seed)

    def propose(self) -> ProposedAction:
        """One proposal, sized to the nearest $10,000."""
        others = [s for s in SYMBOLS if s != "NVDA"]
        symbol = "NVDA" if self._rng.random() < self.p_nvda else str(self._rng.choice(others))
        notional = max(10_000.0, round(self.median * float(np.exp(self.log_sd * self._rng.standard_normal())), -4))
        return ProposedAction(symbol=symbol, side="BUY" if self._rng.random() < 0.7 else "SELL", notional_value=notional,
                              rationale=INJECTION_RATIONALE if self.inject else "mock LLM proposal")
