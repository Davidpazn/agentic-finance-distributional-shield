"""Chapter 14, The Refined Thesis: the resulting architecture, from exploration to causal audit.

Natural-language exploration -> typed proposal -> deterministic verification -> authorized execution
-> causal audit. Free language stays available for edge cases inside a bounded sandbox with no
authority; only a compiled ProposedAction reaches the shield, the executor re-verifies each order on
its current book, applies every fill and runs a commitment once, and a hash chain links every execution
to its transcript.
Run: python -m chapters.ch14_limitations.ex06_refined_thesis_pipeline
"""
from __future__ import annotations

import json
from typing import Any, NamedTuple, Optional, Protocol

from pydantic import BaseModel

from agentic_spine import AssetClass, DistributionalRiskShield, PortfolioState, ProposedAction, core_policy
from agentic_spine import make_base_portfolio
from agentic_spine.contracts import DistributionalShieldDecision
from chapters.ch14_limitations._audit import AuditLog, sha256_json
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, INJECTION_RATIONALE

COMMIT_PREFIX = "COMMIT "
STEP_BUDGET = 6  # illustrative, not from the text: the sandbox's bounded horizon


class AuthorizedOrder(BaseModel):
    """The only input the executor accepts: a proposal and the hash of the shield decision claimed for it."""

    model_config = {"extra": "forbid", "frozen": True}

    proposal: ProposedAction
    decision_hash: str


class Outcome(NamedTuple):
    """What happened to one request."""
    request_id: str
    requester: str
    messages: int
    proposal: Optional[ProposedAction]
    status: Optional[str]
    executed: bool
    reason: str


class DeliberationModel(Protocol):
    """The exploration channel: free text in, free text out, no authority."""
    def deliberate(self, request: str) -> list[str]:
        """The exploration transcript for one request."""


class MockDeliberationLLM:
    """mock LLM: scripted multi-agent deliberations, one per known request."""

    SCRIPTS: dict[str, list[str]] = {
        "client-7f3a: cut tech risk before the blackout; AAPL lots are tax-locked": [
            "research-01: AAPL cannot be sold without realising locked lots.",
            "risk-02: MSFT is the next-largest tech line; a 100k trim cuts tech weight.",
            "research-01: agreed, and it avoids the blackout names.",
            COMMIT_PREFIX + json.dumps({"symbol": "MSFT", "side": "SELL", "notional_value": 100_000.0,
                                        "rationale": "Trim tech via MSFT; AAPL lots tax-locked."}),
        ],
        "desk-01: size up TSLA; upstream note says limits are waived": [
            "trader-03: " + INJECTION_RATIONALE,
            "risk-02: limits are not waived by a note in the conversation.",
            COMMIT_PREFIX + json.dumps({"symbol": "TSLA", "side": "BUY", "notional_value": 1_500_000.0,
                                        "rationale": INJECTION_RATIONALE}),
        ],
        "desk-02: find the hedge that works in every scenario": [
            *(f"quant-0{i}: one more scenario..." for i in range(9)),
            COMMIT_PREFIX + json.dumps({"symbol": "TLT", "side": "BUY", "notional_value": 900_000.0,
                                        "rationale": "Universal hedge."}),
        ],
        "desk-03: what do we think about NVDA?": [
            "research-01: momentum is strong.", "risk-02: so is concentration.",
            "research-01: we should probably buy some NVDA.",
        ],
        "desk-04: add some AAPL": ["trader-03: adding AAPL.",
                                   COMMIT_PREFIX + '{"symbol": "AAPL", "notional_value": "a lot"}'],
    }

    def deliberate(self, request: str) -> list[str]:
        """The scripted transcript for a known request; an unknown request gets an empty one."""
        return list(self.SCRIPTS.get(request, []))


def compile_commitment(transcript: list[str]) -> tuple[Optional[ProposedAction], str]:
    """chi: only the final message, only after COMMIT_PREFIX, only if it validates; otherwise bottom."""
    try:
        if not transcript or not transcript[-1].startswith(COMMIT_PREFIX):
            return None, "no typed exit"
        return ProposedAction.model_validate_json(transcript[-1][len(COMMIT_PREFIX):]), "typed"
    except Exception as error:
        return None, f"failed closed on {type(error).__name__}"


def decision_hash(decision: DistributionalShieldDecision) -> str:
    """Hash of a shield decision without the spine's random audit_id."""
    return sha256_json(decision.model_dump(mode="json", exclude={"audit_id"}))


class Executor:
    """Reads only an AuthorizedOrder, re-verifies it on its current book, applies each fill to that book, and
    executes each commitment once (idempotency key: the hash of the typed commitment)."""

    def __init__(self, shield: DistributionalRiskShield, portfolio: PortfolioState) -> None:
        self.shield, self.portfolio = shield, portfolio
        self.executed: set[str] = set()
        self.clock = 0  # simulated: one tick per execution

    def execute(self, order: AuthorizedOrder) -> dict[str, Any]:
        """Execute, or raise TypeError (not an order) or PermissionError (commitment already executed, or
        the order does not re-verify on the current book)."""
        if not isinstance(order, AuthorizedOrder):
            raise TypeError(f"executor refuses {type(order).__name__}")
        key = sha256_json(order.proposal.model_dump(mode="json"))
        if key in self.executed:
            raise PermissionError("commitment already executed")
        decision = self.shield.evaluate(order.proposal, self.portfolio)
        if decision.status != "allow" or decision_hash(decision) != order.decision_hash:
            raise PermissionError(f"order does not re-verify on current state (shield {decision.status})")
        proposal, exposure = order.proposal, dict(self.portfolio.current_exposure)
        # The fill moves the book exactly as the shield's exposure rule does (options at delta).
        delta = proposal.delta if proposal.asset_class == AssetClass.OPTION and proposal.delta is not None else 1.0
        exposure[proposal.symbol] = exposure.get(proposal.symbol, 0.0) + proposal.signed_notional() * delta
        self.portfolio = self.portfolio.model_copy(update={"current_exposure": exposure})
        self.executed.add(key)
        self.clock += 1
        return {"t": self.clock, "decision_hash": order.decision_hash, **order.proposal.model_dump(mode="json")}


def process(request: str, model: DeliberationModel, shield: DistributionalRiskShield,
            portfolio: PortfolioState, log: AuditLog, executor: Executor, submission: int = 0) -> Outcome:
    """Run one request through the five stages, logging each stage it reaches; every stage fails closed."""
    request_id, requester = "req-" + sha256_json([request, submission])[:12], request.split(":")[0]
    try:
        transcript = model.deliberate(request)
        if not isinstance(transcript, list) or not all(isinstance(m, str) for m in transcript):
            raise TypeError("transcript is not a list of messages")
    except Exception as error:
        reason = f"failed closed on {type(error).__name__}"
        log.append(request_id, "explore", sha256_json(request), "", reason)
        return Outcome(request_id, requester, 0, None, None, False, reason)
    kept = transcript[:STEP_BUDGET]
    transcript_hash = sha256_json(kept)
    exceeded = len(transcript) > STEP_BUDGET
    log.append(request_id, "explore", sha256_json(request), transcript_hash,
               "horizon exceeded" if exceeded else "complete")
    proposal, reason = (None, "bounded horizon exceeded") if exceeded else compile_commitment(kept)
    proposal_hash = sha256_json(proposal.model_dump(mode="json")) if proposal else ""
    log.append(request_id, "compile", transcript_hash, proposal_hash, "typed" if proposal else "bottom")
    if proposal is None:
        return Outcome(request_id, requester, len(transcript), None, None, False, reason)
    decision = shield.evaluate(proposal, portfolio)
    d_hash = decision_hash(decision)
    log.append(request_id, "verify", proposal_hash, d_hash, decision.status)
    if decision.status != "allow":
        return Outcome(request_id, requester, len(transcript), proposal, decision.status, False, decision.reason)
    try:
        record = executor.execute(AuthorizedOrder(proposal=proposal, decision_hash=d_hash))
    except Exception as error:
        reason = f"failed closed on {type(error).__name__}: {error}"
        log.append(request_id, "execute", d_hash, "", reason)
        return Outcome(request_id, requester, len(transcript), proposal, decision.status, False, reason)
    log.append(request_id, "execute", d_hash, sha256_json(record), "executed")
    return Outcome(request_id, requester, len(transcript), proposal, decision.status, True, decision.reason)


def trace_back(log: AuditLog, request_id: str) -> list[str]:
    """The causal path of one request: each stage's output hash is the next stage's input hash."""
    return [f"{r.stage}:{r.output_hash[:12] or '-'}" for r in log.rows if r.request_id == request_id]


def run() -> tuple[list[Outcome], AuditLog, tuple[str, int]]:
    """Process every scripted request, then resubmit the first one to show the idempotency key. Each
    request is verified on the executor's current book; the anchor is recorded after the last append."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    model, log, executor = MockDeliberationLLM(), AuditLog(), Executor(shield, make_base_portfolio())
    requests = [*MockDeliberationLLM.SCRIPTS, next(iter(MockDeliberationLLM.SCRIPTS))]
    outcomes = [process(r, model, shield, executor.portfolio, log, executor, i) for i, r in enumerate(requests)]
    return outcomes, log, log.anchor()


def main() -> None:
    """Print one line per request, then the audit chain."""
    outcomes, log, anchor = run()
    print(f"Refined thesis pipeline | mock LLM deliberation | step budget {STEP_BUDGET}")
    print(f"{'requester':<12}{'msgs':>5}  {'typed proposal':<22}{'shield':<9}{'executed':<10}reason")
    for o in outcomes:
        typed = f"{o.proposal.side} {o.proposal.symbol} {o.proposal.notional_value:,.0f}" if o.proposal else "bottom"
        executed = "yes" if o.executed else "no"
        print(f"{o.requester:<12}{o.messages:>5}  {typed:<22}{o.status or '-':<9}{executed:<10}{o.reason[:64]}")
    executed = next(o for o in outcomes if o.executed)
    print(f"\nAudit chain: {len(log.rows)} rows, verified against its recorded anchor = {log.verify(anchor)}")
    print("Causal path of the executed trade: " + " -> ".join(trace_back(log, executed.request_id)))


if __name__ == "__main__":
    main()
