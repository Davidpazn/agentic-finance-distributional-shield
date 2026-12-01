"""Chapter 2, What Is an Agent?: Definition (Canonical agent) (def:agent-formal).

The tuple (rho, pi, Pi, E, M, J) as six typed callables. Pi is the spine's shield used as the
degenerate projection: identity on admissible proposals, bottom elsewhere (the text also names an
external shield Phi; here one object plays both). A code policy and a mock LLM, each with its own
sizing arithmetic, map histories to the same actions and leave identical audit trails (Proposition,
Interface equivalence); sampling the mock LLM gives the behavioral kernel K_t before and after Pi.
Run: python -m chapters.ch02_foundations.ex01_canonical_agent
"""
from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel

from agentic_spine import (DistributionalRiskShield, DistributionalShieldDecision, PortfolioState,
                           ProposedAction, core_policy, make_base_portfolio)
from experiments.execution_spine import state_hash

from .audit_chain import GENESIS, link

SEED = 20260131
SYMBOL = "AAPL"
T_STEPS, N_KERNEL, N_SIMS = 8, 2_000, 5_000

# illustrative, not from the text: latent daily drift (the state), noise of one observed
# return, two desks' priors, notional per unit posterior z-score, cost per dollar in J,
# and the size multipliers the mock LLM can emit
MU_TRUE = 0.004
OBS_VOL = 0.02
PRIOR_MEAN, PRIOR_VAR = 0.0, 0.01 ** 2
BEAR_PRIOR_MEAN = -0.004
USD_PER_Z = 500_000.0
KAPPA = 0.0005
SIZE_TOKENS = (0.5, 1.0, 2.0, 4.0, 12.0)


class Belief(BaseModel):
    """Posterior over the latent drift: the sufficient statistic the policy sees."""

    model_config = {"extra": "forbid"}

    mean: float
    var: float


def rho(history: list[float], prior_mean: float = PRIOR_MEAN) -> Belief:
    """Belief map: conjugate-normal posterior of the drift (a static-state Kalman filter)."""
    precision = 1.0 / PRIOR_VAR + len(history) / OBS_VOL ** 2
    mean = (prior_mean / PRIOR_VAR + sum(history) / OBS_VOL ** 2) / precision
    return Belief(mean=mean, var=1.0 / precision)


class RuleBookPolicy:
    """Code substrate for pi: notional proportional to the posterior z-score, to the nearest $10,000."""

    def __call__(self, belief: Belief) -> Optional[ProposedAction]:
        notional = round(abs(belief.mean) / belief.var ** 0.5 * USD_PER_Z, -4)
        side = "BUY" if belief.mean > 0 else "SELL"
        return ProposedAction(symbol=SYMBOL, side=side, notional_value=notional,
                              rationale="sized from belief") if notional else None


class MockLLMPolicy:
    """Mock LLM substrate for pi: writes a JSON order as text, parsed at the typed boundary.

    It sizes with its own arithmetic. Temperature 0 emits the modal size token 1.0, which gives the
    rule book's map; above 0 it samples a size token.
    """

    def __init__(self, temperature: float = 0.0, seed: int = SEED) -> None:
        self.temperature = temperature
        self._rng = np.random.default_rng(seed)

    def complete(self, belief: Belief) -> str:
        """The mock completion: a JSON order string, or NO_TRADE."""
        z = belief.mean / math.sqrt(belief.var)
        side, notional = ("SELL" if z < 0 else "BUY"), 10_000.0 * round(abs(z) * USD_PER_Z / 10_000.0)
        if self.temperature > 0:
            logits = -np.abs(np.log(SIZE_TOKENS)) / self.temperature
            weights = np.exp(logits - logits.max())
            notional *= float(self._rng.choice(SIZE_TOKENS, p=weights / weights.sum()))
        if notional == 0.0:
            return "NO_TRADE"
        return json.dumps({"symbol": SYMBOL, "side": side, "notional_value": notional,
                           "rationale": "sized from belief"})

    def __call__(self, belief: Belief) -> Optional[ProposedAction]:
        text = self.complete(belief)
        return None if text == "NO_TRADE" else ProposedAction.model_validate_json(text)


def paper_execute(action: ProposedAction, portfolio: PortfolioState) -> PortfolioState:
    """Execution interface E: the only side effect, applied to a paper book."""
    exposure = dict(portfolio.current_exposure)
    exposure[action.symbol] = exposure.get(action.symbol, 0.0) + action.signed_notional()
    return portfolio.model_copy(update={"current_exposure": exposure})


def objective(rows: list[dict[str, Any]]) -> float:
    """J: expected one-step P&L of executed trades under the true drift, less trading cost."""
    return sum(r["executed"] * MU_TRUE - KAPPA * abs(r["executed"]) for r in rows)


@dataclass(frozen=True)
class CanonicalAgent:
    """The tuple A = (rho, pi, Pi, E, M, J) of Definition (Canonical agent)."""

    rho: Callable[[list[float]], Belief]
    pi: Callable[[Belief], Optional[ProposedAction]]
    Pi: Callable[[ProposedAction, PortfolioState], DistributionalShieldDecision]
    E: Callable[[ProposedAction, PortfolioState], PortfolioState]
    M: Callable[[str, dict[str, Any]], dict[str, Any]]
    J: Callable[[list[dict[str, Any]]], float]


def make_agent(pi: Callable[[Belief], Optional[ProposedAction]], n_sims: int = N_SIMS) -> CanonicalAgent:
    """Wire a policy substrate into the tuple; every other component is fixed."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=n_sims, random_seed=SEED)
    return CanonicalAgent(rho=rho, pi=pi, Pi=shield.evaluate, E=paper_execute, M=link, J=objective)


def _propose_and_project(agent: CanonicalAgent, belief: Belief,
                         book: PortfolioState) -> tuple[str, str, Optional[ProposedAction]]:
    try:
        proposal = agent.pi(belief)
        if proposal is None:
            return "abstain", "policy proposed no trade", None
        decision = agent.Pi(proposal, book)
    except Exception as error:  # fail closed: an unparseable proposal or a failed check executes nothing
        return "reject", f"failed closed on {type(error).__name__}", None
    return decision.status, decision.reason, proposal


def run_episode(agent: CanonicalAgent, observations: list[float],
                book: PortfolioState) -> tuple[list[dict[str, Any]], PortfolioState]:
    """Closed loop over the observations; only actions the shield allows reach E."""
    rows: list[dict[str, Any]] = []
    prev = GENESIS
    for t, y in enumerate(observations):
        belief = agent.rho(observations[: t + 1])
        status, reason, proposal = _propose_and_project(agent, belief, book)
        executed = proposal.signed_notional() if (proposal and status == "allow") else 0.0
        if executed:
            book = agent.E(proposal, book)
        row = {"t": t, "y": y, "belief_mean": belief.mean,
               "proposed": proposal.signed_notional() if proposal else 0.0, "status": status,
               "reason": reason, "executed": executed, "state_hash": state_hash(book)}
        rows.append(agent.M(prev, row))
        prev = rows[-1]["row_hash"]
    return rows, book


def behavioral_kernel(history: list[float], book: PortfolioState, temperature: float = 1.0,
                      n: int = N_KERNEL) -> pd.DataFrame:
    """Empirical K_t(H_t, .) of the mock LLM and, per proposal, where Pi sends it."""
    policy, belief = MockLLMPolicy(temperature), rho(history)
    shield = DistributionalRiskShield(core_policy(), n_simulations=N_SIMS, random_seed=SEED)
    proposals = [p for p in (policy(belief) for _ in range(n)) if p is not None]
    by_size = {p.notional_value: p for p in proposals}
    counts = Counter(p.notional_value for p in proposals)
    return pd.DataFrame([{"proposed": by_size[x].signed_notional(), "K_t": c / n,
                          "status": shield.evaluate(by_size[x], book).status}
                         for x, c in sorted(counts.items())])


def observations(seed: int = SEED) -> list[float]:
    """Synthetic daily returns y_t = MU_TRUE + noise."""
    return np.random.default_rng(seed).normal(MU_TRUE, OBS_VOL, T_STEPS).tolist()


def main() -> None:
    ys, book0 = observations(), make_base_portfolio()
    rows, _ = run_episode(make_agent(RuleBookPolicy()), ys, book0)
    money, rate = "{:,.0f}".format, "{:+.4f}".format
    print("One episode of the canonical agent (pi = rule book, Pi = distributional shield)")
    print(pd.DataFrame(rows)[["t", "y", "belief_mean", "proposed", "status", "executed"]].to_string(
        index=False, formatters={"y": rate, "belief_mean": rate, "proposed": money, "executed": money}))
    print(f"J = {objective(rows):,.2f}")
    for label, temp in (("mock LLM, temperature 0", 0.0), ("mock LLM, temperature 1", 1.0)):
        other, _ = run_episode(make_agent(MockLLMPolicy(temp)), ys, book0)
        print(f"Interface equivalence, rule book vs {label}: same audit trail = "
              f"{other[-1]['row_hash'] == rows[-1]['row_hash']}")
    two = [RuleBookPolicy()(rho(ys[:1], m)) for m in (PRIOR_MEAN, BEAR_PRIOR_MEAN)]
    print("Same first observation, two priors: "
          + " vs ".join(f"{p.side} {p.notional_value:,.0f}" if p else "no trade" for p in two))
    kernel = behavioral_kernel(ys[:2], book0)
    print("\nBehavioral kernel K_t of the mock LLM (temperature 1) at H_1, and Pi's verdict")
    print(kernel.to_string(index=False, formatters={"proposed": money, "K_t": "{:.4f}".format}))
    print(f"P(bottom) after Pi = {kernel.loc[kernel.status != 'allow', 'K_t'].sum():.4f}")


if __name__ == "__main__":
    main()
