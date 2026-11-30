"""Chapter 4, Memory, Identity, and Tool Use: Memory is a Systems Problem (the four memory classes).

One question, "how much AAPL do we hold?", answered from each memory class: model prior, working
memory (a truncating context window), episodic memory (an external, entitled, hash-chained store with
retention) and institutional memory (the book of record). Only the book of record is right. The
shield reads the book, so it catches the wrong answers that breach a limit, not the one inside them.
Run: python -m chapters.ch04_substrate_memory.ex04_memory_classes
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Optional

import pandas as pd
from pydantic import BaseModel

from agentic_spine import (DistributionalRiskShield, PortfolioState, ProposedAction, core_policy,
                           make_base_portfolio)
from experiments.execution_spine import DEFAULT_SEED, state_hash

GENESIS = "0" * 64

# illustrative, not from the text
CONTEXT_CAPACITY = 4
MODEL_PRIOR_AAPL = 500_000.0
TARGET_AAPL = 1_000_000.0
N_SIMS = 20_000


def sha256_json(obj: Any) -> str:
    """SHA-256 of canonical JSON, the hashing convention of experiments.execution_spine."""
    canonical = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class WorkingMemory:
    """Working memory: the last `capacity` messages of the context window; older ones are truncated."""

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self.messages: list[str] = []

    def add(self, message: str) -> None:
        """Append a message and truncate to the window."""
        self.messages = (self.messages + [message])[-self.capacity:]


class EpisodicRecord(BaseModel):
    """One episodic record with provenance, entitlement and retention; `content` is None once erased."""
    model_config = {"extra": "forbid"}

    seq: int
    step: int
    source: str
    readers: list[str]
    expires_at: Optional[int]
    content_hash: str
    prev_hash: str
    row_hash: str
    content: Optional[str]


class EpisodicStore:
    """Episodic memory: external, append-only and hash-chained, read only by entitled readers."""

    def __init__(self) -> None:
        self.rows: list[EpisodicRecord] = []

    @staticmethod
    def _body(row: dict[str, Any]) -> dict[str, Any]:
        keys = ("seq", "step", "source", "readers", "expires_at", "content_hash", "prev_hash")
        return {k: row[k] for k in keys}

    def append(self, step: int, source: str, readers: list[str], content: str,
               expires_at: Optional[int] = None) -> None:
        """Append one record, chaining its hash to the previous row."""
        row = {"seq": len(self.rows), "step": step, "source": source, "readers": readers,
               "expires_at": expires_at, "content_hash": sha256_json(content),
               "prev_hash": self.rows[-1].row_hash if self.rows else GENESIS}
        self.rows.append(EpisodicRecord(**row, row_hash=sha256_json(self._body(row)), content=content))

    def read(self, reader: str, step: int) -> list[str]:
        """Contents the reader is entitled to and that have not expired; anyone unlisted sees nothing."""
        return [r.content for r in self.rows if reader in r.readers and r.content is not None
                and (r.expires_at is None or step < r.expires_at)]

    def erase_expired(self, step: int) -> int:
        """Deletion where required: erase expired content but keep its hash, so the chain still verifies."""
        expired = [i for i, r in enumerate(self.rows)
                   if r.content is not None and r.expires_at is not None and step >= r.expires_at]
        for i in expired:
            self.rows[i] = self.rows[i].model_copy(update={"content": None})
        return len(expired)

    def first_broken_row(self) -> Optional[int]:
        """Index of the first row whose hashes do not check, or None if the chain is intact."""
        prev = GENESIS
        for i, r in enumerate(self.rows):
            if (r.prev_hash != prev or r.row_hash != sha256_json(self._body(r.model_dump()))
                    or (r.content is not None and sha256_json(r.content) != r.content_hash)):
                return i
            prev = r.row_hash
        return None


class BookOfRecord:
    """Institutional memory: the PortfolioState, changed only by equity trades the shield allows."""

    def __init__(self, portfolio: PortfolioState, shield: DistributionalRiskShield) -> None:
        self.portfolio, self.shield = portfolio, shield

    def execute(self, proposal: ProposedAction, commit: bool = True) -> str:
        """Evaluate against the book, never against an agent's memory; apply only on allow."""
        status = self.shield.evaluate(proposal, self.portfolio).status
        if status == "allow" and commit:
            exposure = dict(self.portfolio.current_exposure)
            exposure[proposal.symbol] += proposal.signed_notional()
            self.portfolio = self.portfolio.model_copy(update={"current_exposure": exposure})
        return status


class MockPositionRecall:
    """Mock LLM asked for a position: a starting figure plus whatever fills it can see."""

    def recall(self, symbol: str, start: float, messages: list[str]) -> float:
        """Sum the visible `FILL <symbol> <side> <notional>` messages onto `start`."""
        fills = [m.split() for m in messages if m.startswith(f"FILL {symbol} ")]
        return start + sum(float(n) if side == "BUY" else -float(n) for _, _, side, n in fills)


def run_scenario(fill_notional: float = 100_000.0) -> dict[str, Any]:
    """Three AAPL fills (one by another desk), a client note with retention, then chatter in context."""
    book = BookOfRecord(make_base_portfolio(), DistributionalRiskShield(core_policy(), N_SIMS, DEFAULT_SEED))
    opening, versions = book.portfolio.current_exposure["AAPL"], [state_hash(book.portfolio)]
    context, episodic = WorkingMemory(CONTEXT_CAPACITY), EpisodicStore()
    for step, desk in ((1, "desk-01"), (3, "desk-02"), (4, "desk-01")):
        fill = ProposedAction(symbol="AAPL", side="BUY", notional_value=fill_notional, rationale=desk)
        status, message = book.execute(fill), f"FILL AAPL BUY {fill_notional:.0f}"
        if status == "allow":  # only an executed fill may be remembered as one
            episodic.append(step, f"shield:{status}", [desk], message)
            if desk == "desk-01":
                context.add(message)
        if step == 1:
            episodic.append(2, "desk-01", ["desk-01"], "client-7f3a asked about the rebalance", expires_at=4)
            context.add("note: client-7f3a asked about the rebalance")
    for step in (5, 6, 7):
        context.add(f"chat: market colour {step}")
    erased, versions = episodic.erase_expired(step=8), versions + [state_hash(book.portfolio)]
    recall = MockPositionRecall()
    beliefs = {"model prior": recall.recall("AAPL", MODEL_PRIOR_AAPL, []),
               "working memory": recall.recall("AAPL", opening, context.messages),
               "episodic memory": recall.recall("AAPL", opening, episodic.read("desk-01", step=8)),
               "book of record": book.portfolio.current_exposure["AAPL"]}
    rows = []
    for memory, belief in beliefs.items():
        buy = max(TARGET_AAPL - belief, 0.0)
        proposal = ProposedAction(symbol="AAPL", side="BUY", notional_value=buy, rationale=memory)
        weight = (book.portfolio.current_exposure["AAPL"] + buy) / book.portfolio.current_value
        rows.append({"memory": memory, "belief_AAPL": belief, "proposed_buy": buy,
                     "AAPL_weight_after": round(weight, 3), "shield": book.execute(proposal, commit=False)})
    return {"rows": rows, "erased": erased, "episodic": episodic, "book_versions": versions}


def main() -> None:
    """Print each memory class's answer and what the shield does with the trade it implies."""
    result = run_scenario()
    print(f"Target AAPL ${TARGET_AAPL:,.0f}; mock LLM sizes a BUY from each memory class")
    print(pd.DataFrame(result["rows"]).to_string(index=False))
    episodic: EpisodicStore = result["episodic"]
    reads = {reader: len(episodic.read(reader, step=8)) for reader in ("desk-01", "desk-02", "desk-99")}
    print(f"\nEpisodic memory: records readable {reads}; erased at retention: {result['erased']}; "
          f"first broken row: {episodic.first_broken_row()}")
    before, after = result["book_versions"]
    print(f"Book of record version (state hash): {before} -> {after}")


if __name__ == "__main__":
    main()
