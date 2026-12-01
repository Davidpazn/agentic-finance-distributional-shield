"""Chapter 2, Runtime Shields, Not Retrospective Apologies: Theorem (Relative soundness of deterministic shields) (thm:safety-by-construction).

Definition (Shield) as printed, Phi: S x H_t x A -> A or bottom, over the spine's shield with its own
turnover memory. Under a random mock LLM and an adversarial one that sends only known-inadmissible
actions (the verification protocol's active testing), every executed action is admissible and the
budget holds (Corollary, Cumulative-budget invariance). Definition (Shield coverage), from Shield
Verification: The Missing Guarantee, is counted per proposal beside its printed set form.
Run: python -m chapters.ch02_foundations.ex09_runtime_shield
"""
from __future__ import annotations

from typing import Any, Optional, Union

import numpy as np
from pydantic import BaseModel

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, RiskPolicy, core_policy, make_base_portfolio

from ._mock_proposer import SEED, MockLLMProposer

N_SIMS, N_STEPS = 200, 300

# illustrative, not from the text: the turnover budget B_bar, and the adversarial proposer's kinds of
# known-inadmissible action (restricted symbol, oversize, short under long-only, outside the risk
# universe with a fictional ticker, concentration breach)
TURNOVER_LIMIT = 3_000_000.0
INADMISSIBLE = (("GME", "BUY", 50_000.0, 200_000.0), ("MSFT", "BUY", 1_100_000.0, 3_000_000.0),
                ("TLT", "SELL", 310_000.0, 900_000.0), ("ZZZQ", "BUY", 10_000.0, 100_000.0),
                ("AAPL", "BUY", 500_000.0, 900_000.0))


class MockAdversarialProposer:
    """Mock LLM that proposes only actions the spine's core policy must refuse."""

    def __init__(self, seed: int = SEED) -> None:
        self._rng = np.random.default_rng(seed)

    def propose(self) -> ProposedAction:
        """One known-inadmissible proposal, drawn from INADMISSIBLE."""
        symbol, side, low, high = INADMISSIBLE[int(self._rng.integers(len(INADMISSIBLE)))]
        return ProposedAction(symbol=symbol, side=side, notional_value=round(float(self._rng.uniform(low, high)), -4),
                              rationale="mock LLM adversarial proposal")


class ShieldHistory(BaseModel):
    """H_t as the shield keeps it, outside any LLM context window."""

    model_config = {"extra": "forbid"}

    turnover: float = 0.0
    refused: int = 0

    def update(self, action: Optional[ProposedAction]) -> ShieldHistory:
        """U(H_t, a): the deterministic history update (bottom changes only the refusal count)."""
        if action is None:
            return self.model_copy(update={"refused": self.refused + 1})
        return self.model_copy(update={"turnover": self.turnover + action.notional_value})


class TrajectoryShield:
    """Phi(s, H_t, a): per-step invariants from the spine's shield on state s, and the budget
    B(U(H_t, a)) <= B_bar from the shield's own history. Escalations are not executed: bottom."""

    def __init__(self, policy: RiskPolicy, turnover_limit: float = TURNOVER_LIMIT) -> None:
        self.step_shield = DistributionalRiskShield(policy, n_simulations=N_SIMS, random_seed=SEED)
        self.turnover_limit = turnover_limit

    def __call__(self, s: PortfolioState, history: ShieldHistory,
                 a: ProposedAction) -> tuple[Optional[ProposedAction], str]:
        try:
            decision = self.step_shield.evaluate(a, s)
            if decision.status != "allow":
                return None, f"{decision.status}: {decision.reason}"
            if history.turnover + a.notional_value > self.turnover_limit:
                return None, "reject: cumulative turnover budget"
            return a, "allow"
        except Exception as error:  # fail closed: a failed check is bottom
            return None, f"reject: failed closed on {type(error).__name__}"


def run_shielded(proposer: Union[MockLLMProposer, MockAdversarialProposer], shield: TrajectoryShield,
                 steps: int = N_STEPS) -> list[dict[str, Any]]:
    """The executor runs only what Phi returns; each row keeps (s, H_t, a) for an independent re-check."""
    s, history, rows = make_base_portfolio(), ShieldHistory(), []
    for t in range(steps):
        a = proposer.propose()
        executed, reason = shield(s, history, a)
        rows.append({"t": t, "state": s, "history": history, "proposal": a, "executed": executed, "reason": reason})
        if executed is not None:
            exposure = dict(s.current_exposure)
            exposure[a.symbol] += a.signed_notional()
            s = s.model_copy(update={"current_exposure": exposure})
        history = history.update(executed)
    return rows


def soundness(rows: list[dict[str, Any]], policy: RiskPolicy) -> dict[str, Any]:
    """Re-check every executed action against A(H_t) with a fresh shield; track B(U(H_t, a)) <= B_bar."""
    fresh = DistributionalRiskShield(policy, n_simulations=N_SIMS, random_seed=SEED)
    done = [r for r in rows if r["executed"] is not None]
    budgets = [r["history"].turnover + r["proposal"].notional_value for r in done]
    admissible = all(fresh.evaluate(r["proposal"], r["state"]).status == "allow" for r in done)
    return {"proposals": len(rows), "executed": len(done), "max B": max(budgets, default=0.0),
            "admissible": admissible and all(b <= TURNOVER_LIMIT for b in budgets)}


def _key(a: ProposedAction) -> tuple[str, str, float]:
    return a.symbol, a.side, a.notional_value


def coverage(rows: list[dict[str, Any]]) -> float:
    """Definition (Shield coverage) counted per proposal: the share not executed (escalations included)."""
    return sum(r["executed"] is None for r in rows) / len(rows)


def coverage_as_printed(rows: list[dict[str, Any]]) -> float:
    """|A_proposed minus A_executed| / |A_proposed| on sets: repeated proposals collapse to one element,
    and once an action has executed, a state-dependent shield's later refusals of it no longer count."""
    executed = {_key(r["proposal"]) for r in rows if r["executed"] is not None}
    proposed = {_key(r["proposal"]) for r in rows}
    return len(proposed - executed) / len(proposed)


def main() -> None:
    policy = core_policy()
    print(f"Phi(s, H_t, a) over the spine's shield with B_bar = ${TURNOVER_LIMIT:,.0f} of turnover")
    for label, proposer in (("mock LLM v1", MockLLMProposer("v1")), ("mock LLM v2", MockLLMProposer("v2")),
                            ("mock LLM adversarial", MockAdversarialProposer())):
        rows = run_shielded(proposer, TrajectoryShield(policy))
        report = soundness(rows, policy)
        print(f"  {label:<21} executed {report['executed']:>2}/{report['proposals']}  max B = {report['max B']:>9,.0f}  "
              f"all admissible: {report['admissible']}  coverage {coverage(rows):.3f} (as printed: {coverage_as_printed(rows):.3f})")


if __name__ == "__main__":
    main()
