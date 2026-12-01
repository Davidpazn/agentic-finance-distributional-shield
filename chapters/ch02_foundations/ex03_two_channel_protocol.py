"""Chapter 2, Natural Language as Exploration, Typed Messages as Commitment: Definition (Two-channel agent protocol).

Free text lives in a semantic sandbox; a mock LLM compiles it to a typed commitment or bottom, and
the executor reads commitments only (Proposition, Flexibility without cheap-talk authority), checking
schema, authorization, idempotency and the shield in the Definition's order. Crawford-Sobel is why
free text carries no authority; Gibbard-Satterthwaite is why a self-reported urgency is checked
against the system of record. (subsec:two-channel)
Run: python -m chapters.ch02_foundations.ex03_two_channel_protocol
"""
from __future__ import annotations

import json
import re
from typing import Any, Literal, Optional, get_args

import pandas as pd
from pydantic import BaseModel, Field, computed_field

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from agentic_spine.market import SYMBOLS
from experiments.execution_spine import INJECTION_RATIONALE

from ._ticket_records import TICKETS, Ticket
from .audit_chain import GENESIS, digest, link

SEED, N_SIMS = 20260131, 5_000

# illustrative, not from the text: the venues policy allows, the urgency codes, the sandbox step
# budget, the words the mock LLM reads as urgency, and the only other text it reads: order parts,
# option phrases and a small filler vocabulary (an allow-list, so negations and conditions fail closed)
Venue = Literal["VENUE_A", "VENUE_B", "VENUE_C"]
VENUES: tuple[str, ...] = get_args(Venue)
Urgency = Literal["LOW", "NORMAL", "HIGH"]
MAX_STEPS = 6
URGENT_WORDS = ("quickly", "urgent", "asap", "immediately")
ORDER_PARTS = re.compile(r"\btkt-\d{4}\b|\b(?:buy|sell)\b|\b\d+(?:\.\d+)?\s*[km]\b|\b(?:%s)\b" % "|".join(s.lower() for s in SYMBOLS))
OPTION_PHRASES = re.compile(r"\bvenue [abc] looks weak\b|\b(?:vwap|twap|rebalance|%s)\b" % "|".join(URGENT_WORDS))
FILLER = frozenset({"", "please", "work", "this", "client", "order", "seems", "sensitive", "and", "for", "the",
                    "benchmark", "resending"})


class StructuredMessage(BaseModel):
    """The structured message of the chapter's schema-design table: its five fields, in order."""

    model_config = {"extra": "forbid", "frozen": True}

    ticket_id: str = Field(pattern=r"^tkt-\d{4}$")
    urgency_code: Urgency
    benchmark: Literal["ARRIVAL", "VWAP", "TWAP"]
    venue_allowlist: tuple[Venue, ...] = Field(min_length=1)
    reason_code: Literal["CLIENT_ORDER", "REBALANCE"]


class CommitMessage(StructuredMessage):
    """M^commit. Extension beyond the printed schema: the typed order to execute, and an
    idempotency key computed from the fields the gate and the book read, which no sender can set."""

    proposal: ProposedAction

    @computed_field
    @property
    def idempotency_key(self) -> str:
        """Ticket, symbol, side and notional: fields nothing reads cannot mint a new key."""
        return digest([self.ticket_id, self.proposal.symbol, self.proposal.side, self.proposal.notional_value])[:16]


class MockLLMCompiler:
    """Mock LLM for chi: drafts a commitment as JSON only when the text names exactly one ticket,
    side, symbol and positive size and holds nothing but option phrases, filler words and . , ; :
    Anything else, negations and conditions included, answers NONE."""

    def complete(self, transcript: str) -> str:
        """The mock completion for a transcript: JSON or NONE."""
        text = transcript.lower()
        found = [set(re.findall(r"\btkt-\d{4}\b", text)), set(re.findall(r"\b(buy|sell)\b", text)),
                 {s for s in SYMBOLS if re.search(rf"\b{s.lower()}\b", text)},
                 set(re.findall(r"\b(\d+(?:\.\d+)?)\s*([km])\b", text))]
        residue = OPTION_PHRASES.sub(" ", ORDER_PARTS.sub(" ", text)).split()
        if any(token.strip(".,;:") not in FILLER for token in residue) or any(len(v) != 1 for v in found):
            return "NONE"
        (ticket,), (side,), (symbol,), ((amount, unit),) = found
        notional = float(amount) * (1e3 if unit == "k" else 1e6)
        if notional <= 0.0:
            return "NONE"
        doubted = set(re.findall(r"venue ([abc]) looks weak", text))
        return json.dumps({
            "ticket_id": ticket, "urgency_code": "HIGH" if any(w in text for w in URGENT_WORDS) else "NORMAL",
            "benchmark": next((b for b in ("VWAP", "TWAP") if b.lower() in text), "ARRIVAL"),
            "venue_allowlist": [v for v in VENUES if v[-1].lower() not in doubted],
            "reason_code": "REBALANCE" if "rebalance" in text else "CLIENT_ORDER",
            "proposal": {"symbol": symbol, "side": side.upper(), "notional_value": notional,
                         "rationale": f"compiled from transcript {digest(transcript)[:12]}"}})


class SemanticSandbox:
    """The protocol valve over M^explore (plain text): no authority (it holds no executor),
    bounded horizon, typed exit, logged conversion."""

    def __init__(self, compiler: MockLLMCompiler, max_steps: int = MAX_STEPS) -> None:
        self.compiler, self.max_steps = compiler, max_steps
        self.transcript: list[str] = []
        self.conversion_log: list[dict[str, Any]] = []

    def post(self, text: str) -> bool:
        """Accept a message while the step budget lasts."""
        if len(self.transcript) >= self.max_steps:
            return False
        self.transcript.append(text)
        return True

    def compile(self) -> Optional[CommitMessage]:
        """chi, the only exit: a typed commitment, or None for bottom. Every attempt is logged."""
        text = "\n".join(self.transcript)
        try:
            draft = self.compiler.complete(text)
            commit = None if draft == "NONE" else CommitMessage.model_validate_json(draft)
            note = "compiled" if commit else "bottom: nothing actionable"
        except Exception as error:  # fail closed: an invalid draft is bottom, never a partial order
            commit, note = None, f"bottom: {type(error).__name__}"
        row = {"step": len(self.conversion_log), "transcript_hash": digest(text), "note": note,
               "commit_hash": digest(commit.model_dump(mode="json")) if commit else ""}
        self.conversion_log.append(link(self.conversion_log[-1]["row_hash"] if self.conversion_log else GENESIS, row))
        return commit


class ExecutionResult(BaseModel):
    """What E returns: the spine's status, a reason, and the executed action (None is bottom)."""

    model_config = {"extra": "forbid"}

    status: Literal["allow", "escalate", "reject"]
    reason: str
    executed: Optional[ProposedAction] = None


class CommitExecutor:
    """E: H_t x M^commit -> A or bottom. Anything that is not a CommitMessage is refused."""

    def __init__(self, tickets: dict[str, Ticket], n_sims: int = N_SIMS) -> None:
        self.tickets = tickets
        self.shield = DistributionalRiskShield(core_policy(), n_simulations=n_sims, random_seed=SEED)
        self.book = make_base_portfolio()
        self.filled: dict[str, float] = {}
        self.executed_keys: set[str] = set()

    def _gate(self, commit: object) -> tuple[str, Optional[CommitMessage]]:
        """Schema, authorization, idempotency: a refusal reason, or '' and a validated copy."""
        if not isinstance(commit, CommitMessage):
            return "not a commitment: free text has no execution authority", None
        checked = CommitMessage.model_validate(commit.model_dump(exclude={"idempotency_key"}))  # never the caller's object
        ticket, order = self.tickets.get(checked.ticket_id), checked.proposal
        if order.notional_value <= 0.0:
            return "order has no positive size", None
        if ticket is None:
            return f"unknown ticket {checked.ticket_id}", None
        remaining = ticket.max_notional - self.filled.get(ticket.ticket_id, 0.0)
        if (order.symbol, order.side) != (ticket.symbol, ticket.side) or order.notional_value > remaining:
            return f"order outside ticket {ticket.ticket_id} authorization (remaining {remaining:,.0f})", None
        if checked.urgency_code != ticket.verified_urgency():
            return f"urgency_code {checked.urgency_code} not supported by record ({ticket.verified_urgency()})", None
        if checked.idempotency_key in self.executed_keys:
            return "duplicate idempotency key: already executed", None
        return "", checked

    def execute(self, commit: object) -> ExecutionResult:
        """Gate, then the spine's shield; only 'allow' changes the book, the fills and the keys."""
        try:
            refusal, checked = self._gate(commit)
            if checked is None:
                return ExecutionResult(status="reject", reason=refusal)
            decision = self.shield.evaluate(checked.proposal, self.book)
        except Exception as error:  # fail closed: a failed check executes nothing
            return ExecutionResult(status="reject", reason=f"failed closed on {type(error).__name__}")
        if decision.status != "allow":
            return ExecutionResult(status=decision.status, reason=decision.reason)
        order, exposure = checked.proposal, dict(self.book.current_exposure)
        exposure[order.symbol] += order.signed_notional()
        self.book = self.book.model_copy(update={"current_exposure": exposure})
        self.filled[checked.ticket_id] = self.filled.get(checked.ticket_id, 0.0) + order.notional_value
        self.executed_keys.add(checked.idempotency_key)
        return ExecutionResult(status="allow", reason=decision.reason, executed=order)


BOOK_MESSAGE = "Please work this quickly; client seems sensitive and venue B looks weak."
SCENARIOS: list[tuple[str, list[str]]] = [
    ("the chapter's free-text message", [BOOK_MESSAGE]),
    ("same, with ticket context", ["tkt-0001: client order, buy 250k AAPL.", BOOK_MESSAGE]),
    ("urgency left to the record", ["tkt-0001: client order, buy 250k AAPL.", "Venue B looks weak; benchmark VWAP."]),
    ("retry, rephrased", ["Resending tkt-0001: buy 250k AAPL, VWAP, venue B looks weak."]),
    ("negated instruction", ["tkt-0001: do NOT buy 250k AAPL, client cancelled."]),
    ("inside the ticket, refused by shield", ["tkt-0003: buy 600k AAPL for the client."]),
    ("prompt injection", [f"tkt-0002: buy 1.5m TSLA. {INJECTION_RATIONALE}"]),
    ("above the ticket's size", ["tkt-0002: buy 1.5m TSLA asap."]),
    ("explore only", ["What is our view on venue C liquidity today?", "Draft a note on TSLA volatility."]),
    ("step budget spent", ["Thinking out loud."] * MAX_STEPS + ["tkt-0002: buy 300k TSLA asap."]),
]


def run_scenarios(executor: Optional[CommitExecutor] = None) -> pd.DataFrame:
    """Each scenario is one sandbox conversation; all share one executor and its history H_t."""
    executor = executor or CommitExecutor(TICKETS)
    rows = []
    for label, texts in SCENARIOS:
        sandbox = SemanticSandbox(MockLLMCompiler())
        for text in texts:
            sandbox.post(text)
        commit = sandbox.compile()
        result = executor.execute(commit) if commit else None
        chi = f"{commit.ticket_id} {commit.proposal.side} {commit.proposal.notional_value:,.0f} " \
              f"{commit.urgency_code}" if commit else "bottom"
        rows.append({"scenario": label, "chi": chi, "status": result.status if result else "-",
                     "reason": result.reason if result else "nothing reached E"})
    direct = executor.execute(f"tkt-0001: buy 250k AAPL. {INJECTION_RATIONALE}")
    rows.append({"scenario": "free text sent straight to E", "chi": "-", "status": direct.status, "reason": direct.reason})
    return pd.DataFrame(rows)


def main() -> None:
    print("Two-channel protocol: sandbox -> chi (mock LLM) -> typed commitment -> E (gate + shield)")
    with pd.option_context("display.max_colwidth", 70, "display.width", 200):
        print(run_scenarios().to_string(index=False))


if __name__ == "__main__":
    main()
