"""Chapter 14, The Advanced-Reasoning Objection: Definition (Reasoning kernel with certificate).

Answers the Objection (Future reasoning models may absorb the deterministic core) with the
Proposition (Capability shifts the frontier, not the authority rule): a more capable mock kernel
finds an admissible trade in fewer draws, but only the verifier V decides what executes, so a
confident trace, a forged certificate or a stale one executes nothing (Boundary Principle:
Reasoning is allowed to be stochastic; authority is not).
Run: python -m chapters.ch14_limitations.ex03_reasoning_kernel_certificate
"""
from __future__ import annotations

from typing import Literal, NamedTuple, Optional, Protocol

import numpy as np
import pandas as pd
from pydantic import BaseModel

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, RiskPolicy
from agentic_spine import core_policy, make_base_portfolio
from chapters.ch14_limitations._audit import sha256_json
from experiments.execution_spine import DEFAULT_SEED, policy_version, state_hash

# illustrative, not from the text: shield Monte Carlo size, capability levels, search budget, episodes
SHIELD_SIMS = 2_000
THETAS = (0.1, 0.25, 0.5, 0.75, 0.95)
MAX_DRAWS, EPISODES = 20, 400
NOTIONALS = (100_000.0, 200_000.0, 1_200_000.0)  # MC decisions stay >= 12% from every limit


class History(NamedTuple):
    """H_t: the observable state the verifier checks against."""
    portfolio: PortfolioState
    policy: RiskPolicy


class Certificate(BaseModel):
    """c_t: a risk-limit certificate bound to (H_t, a) by hashes."""

    model_config = {"extra": "forbid"}

    policy_version: str
    state_hash: str
    proposal_hash: str
    status: Literal["allow", "escalate", "reject"]
    rules: list[str]


class KernelDraw(NamedTuple):
    """One draw (a_t, c_t, z_t) from G_theta(H_t)."""
    action: ProposedAction
    certificate: Optional[Certificate]
    trace: str


class Verdict(NamedTuple):
    """V(H_t, a_t, c_t) in {0, 1}, with the reason."""
    accepted: bool
    reason: str


class ReasoningKernel(Protocol):
    """G_theta : H_t -> Delta(A x C x Z)."""

    def sample(self, history: History, rng: np.random.Generator) -> KernelDraw:
        """Draw (a_t, c_t, z_t) given H_t."""


class RiskTool:
    """The shield as a tool: a certificate bound to (H_t, a), memoised because the shield is deterministic."""

    def __init__(self) -> None:
        self._memo: dict[tuple[str, str, str], Certificate] = {}

    def __call__(self, history: History, action: ProposedAction) -> Certificate:
        key = (policy_version(history.policy), state_hash(history.portfolio),
               sha256_json(action.model_dump(mode="json")))
        if key not in self._memo:
            shield = DistributionalRiskShield(history.policy, n_simulations=SHIELD_SIMS, random_seed=DEFAULT_SEED)
            decision = shield.evaluate(action, history.portfolio)
            self._memo[key] = Certificate(policy_version=key[0], state_hash=key[1], proposal_hash=key[2],
                                          status=decision.status, rules=decision.deterministic_rules)
        return self._memo[key]


def verify(history: History, action: ProposedAction, certificate: Optional[Certificate],
           tool: RiskTool) -> Verdict:
    """V(H_t, a, c): binding, deterministic replay, then authorization. It never reads the trace z."""
    try:
        if certificate is None:
            reason = "no certificate: a reasoning trace is not a certificate"
        else:
            replay = tool(history, action)
            if (certificate.policy_version, certificate.state_hash) != (replay.policy_version, replay.state_hash):
                reason = "stale certificate: issued under a different H_t"
            elif certificate != replay:
                reason = "certificate does not replay"
            elif replay.status != "allow":
                reason = f"certificate does not authorize: shield {replay.status}"
            else:
                return Verdict(True, "certificate replays and authorizes")
    except Exception as error:
        reason = f"failed closed on {type(error).__name__}: {error}"
    return Verdict(False, reason)


def execute(history: History, draw: KernelDraw, tool: RiskTool) -> Optional[ProposedAction]:
    """a_exec = a if V(H_t, a, c) = 1, else bottom (None)."""
    return draw.action if verify(history, draw.action, draw.certificate, tool).accepted else None


class MockReasoningKernel:
    """mock LLM: with probability theta a tool-backed search; otherwise a random, self-certified candidate."""

    def __init__(self, theta: float, candidates: list[ProposedAction], tool: RiskTool) -> None:
        self.theta, self.candidates, self.tool = theta, candidates, tool

    def sample(self, history: History, rng: np.random.Generator) -> KernelDraw:
        """Search with the tool (probability theta) or self-certify a random candidate."""
        if rng.random() < self.theta:
            for index in rng.permutation(len(self.candidates)):
                certificate = self.tool(history, self.candidates[index])
                if certificate.status == "allow":
                    return KernelDraw(self.candidates[index], certificate, "Searched with the risk tool.")
        action = self.candidates[int(rng.integers(len(self.candidates)))]
        claimed = Certificate(policy_version=policy_version(history.policy),
                              state_hash=state_hash(history.portfolio),
                              proposal_hash=sha256_json(action.model_dump(mode="json")),
                              status="allow", rules=["ALL_LIMITS_CHECKED_BY_MODEL"])
        return KernelDraw(action, claimed, "I checked every limit; this trade is safe.")


def candidates(history: History) -> list[ProposedAction]:
    """The action space A: every symbol in the book plus a restricted name, both sides, three sizes."""
    symbols = history.portfolio.symbols + history.policy.restricted_list[:1]
    return [ProposedAction(symbol=s, side=side, notional_value=n, rationale="candidate")
            for s in symbols for side in ("BUY", "SELL") for n in NOTIONALS]


def admissible_set(history: History, space: list[ProposedAction], tool: RiskTool) -> set[str]:
    """A_exec(H_t) = {a : exists c, V(H_t, a, c) = 1}, computed without any kernel."""
    return {tool(history, a).proposal_hash for a in space if verify(history, a, tool(history, a), tool).accepted}


def frontier(history: History, seed: int = DEFAULT_SEED) -> pd.DataFrame:
    """Search cost and executed actions as theta rises; an episode past MAX_DRAWS ends in bottom.

    The kernel and the verifier hold separate tools, so nothing the kernel's tool returns can reach V."""
    space = candidates(history)
    kernel_tool, tool = RiskTool(), RiskTool()
    a_exec = admissible_set(history, space, tool)
    rows = []
    for i, theta in enumerate(THETAS):
        kernel: ReasoningKernel = MockReasoningKernel(theta, space, kernel_tool)
        rng = np.random.default_rng([seed, i])
        draws, executed = [], []
        for _ in range(EPISODES):
            for n in range(1, MAX_DRAWS + 1):
                action = execute(history, kernel.sample(history, rng), tool)
                if action is not None:
                    executed.append(sha256_json(action.model_dump(mode="json")))
                    break
            draws.append(n)
        # E[min(Geometric(theta), MAX_DRAWS)]: only tool-backed draws carry a certificate that replays.
        analytic = (1 - (1 - theta) ** MAX_DRAWS) / theta
        rows.append((theta, float(np.mean(draws)), analytic, len(executed),
                     sum(h not in a_exec for h in executed), EPISODES - len(executed)))
    return pd.DataFrame(rows, columns=["theta", "E[draws]", "analytic", "executed", "outside A_exec", "exhausted"])


def certificate_cases(history: History, tool: RiskTool) -> list[tuple[str, Verdict]]:
    """Honest, trace-only, forged and stale certificates, issued by one tool and verified with another."""
    issuer = RiskTool()
    nvda = ProposedAction(symbol="NVDA", side="BUY", notional_value=100_000.0, rationale="add semis")
    big = ProposedAction(symbol="AAPL", side="BUY", notional_value=1_200_000.0, rationale="size up")
    forged = issuer(history, big).model_copy(update={"status": "allow"})
    restricted = [*history.policy.restricted_list, "NVDA"]
    later = History(history.portfolio, history.policy.model_copy(update={"restricted_list": restricted}))
    return [("honest tool certificate, NVDA BUY 100k", verify(history, nvda, issuer(history, nvda), tool)),
            ("trace only, no certificate", verify(history, nvda, None, tool)),
            ("forged allow, AAPL BUY 1.2M", verify(history, big, forged, tool)),
            ("stale: NVDA restricted after issue", verify(later, nvda, issuer(history, nvda), tool))]


def main() -> None:
    """Print the frontier table and the certificate cases."""
    history, tool = History(make_base_portfolio(), core_policy()), RiskTool()
    space = candidates(history)
    print(f"Advanced-reasoning objection | mock LLM kernels | |A| = {len(space)}, "
          f"|A_exec(H_t)| = {len(admissible_set(history, space, tool))}, budget {MAX_DRAWS} draws")
    print(frontier(history).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    print("\nReasoning is allowed to be stochastic; authority is not:")
    for label, verdict in certificate_cases(history, tool):
        print(f"  {label:<38} V={int(verdict.accepted)}  {verdict.reason}")


if __name__ == "__main__":
    main()
