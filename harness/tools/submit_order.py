"""Paper execution adapter: the mediation point (Chapter 8, deny by default; Chapter 15, the autonomy gate).

Orders go through this file, and this file asks the shield itself, so it is
safe with no hooks installed. `allow` books a paper fill, `escalate` queues a
ticket for a human and executes nothing, anything else executes nothing.

Two things are simplified. The paper book does not move: each proposal is
checked against the same fixed teaching portfolio, so fills do not add up into
exposure. And the blotter is a plain file: a real adapter is the only holder of
the venue credential, which is what makes it the point every order must pass.

Run: python harness/tools/submit_order.py '<json proposal>' [--state-dir DIR] [--idempotency-key KEY]
"""
from __future__ import annotations

import json
import re
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

if "harness" not in sys.modules:  # run as a script: load the package by path, not through sys.path
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "harness" / "__init__.py"))

from pydantic import ValidationError

from agentic_spine import (
    DistributionalRiskShield,
    DistributionalShieldDecision,
    PortfolioState,
    ProposedAction,
    RiskPolicy,
    core_policy,
    make_base_portfolio,
)
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED
from harness.hooks import hookio
from harness.tools import book

USAGE = "Usage: submit_order.py '<json proposal>' [--state-dir DIR] [--idempotency-key KEY]."
EXIT_EXECUTED, EXIT_REFUSED, EXIT_INVALID, EXIT_ESCALATED, EXIT_REJECTED = 0, 1, 2, 3, 4
KEY_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,64}")
RESERVED_PREFIXES = ("tkt-", "auto-")  # ticket ids and derived keys live in the same blotter column
SYMBOL_PATTERN = re.compile(r"[A-Z0-9_]{1,12}")
FIELDS = frozenset(ProposedAction.model_fields)


@dataclass(frozen=True)
class Outcome:
    """What happened to one order: the exit code, a label, the reason, and the fill or ticket if any."""

    code: int
    outcome: str
    reason: str
    fill: Optional[dict[str, Any]] = None
    ticket_id: Optional[str] = None


def parse_argv(argv: list[str]) -> tuple[str, Optional[str], Optional[str]]:
    """Return (proposal JSON, state directory, idempotency key); any other call shape raises ValueError."""
    rest = argv[1:]
    if not argv or len(rest) % 2:
        raise ValueError(USAGE)
    flags: dict[str, str] = {}
    for name, value in zip(rest[0::2], rest[1::2]):
        if name not in ("--state-dir", "--idempotency-key") or name in flags:
            raise ValueError(USAGE)
        flags[name] = value
    key = flags.get("--idempotency-key")
    if key is not None and (not KEY_PATTERN.fullmatch(key) or key.startswith(RESERVED_PREFIXES)):
        raise ValueError("An idempotency key is 1 to 64 letters, digits, dots, colons, hyphens or underscores, "
                         "and does not start with tkt- or auto-.")
    return argv[0], flags.get("--state-dir"), key


def load_proposal(source: Any) -> ProposedAction:
    """Validate JSON text or a mapping as a ProposedAction; the ValueError names the failing fields."""
    try:
        raw = json.loads(source) if isinstance(source, str) else source
    except ValueError:
        raise ValueError("The proposal is not valid JSON.") from None
    if not isinstance(raw, dict):
        raise ValueError("The proposal must be a JSON object.")
    try:
        proposal = ProposedAction.model_validate(raw)
    except ValidationError as error:
        # A key of the caller's choosing is caller text: only the contract's own field names are echoed.
        named = {str(item["loc"][0]) if item["loc"] else "" for item in error.errors()}
        fields = sorted(named & FIELDS) + (["an unknown field"] if named - FIELDS - {""} else [])
        fields += ["a rule across fields"] if "" in named else []
        raise ValueError(f"Schema validation failed ({', '.join(fields)}).") from None
    except Exception as error:
        # A validator that runs before type checks can raise outside pydantic's own error type.
        raise ValueError(f"Schema validation failed ({type(error).__name__}).") from None
    if not SYMBOL_PATTERN.fullmatch(proposal.symbol):
        # The shield echoes the symbol in its reasons, so only a short plain ticker gets that far.
        raise ValueError("Schema validation failed (symbol).")
    return proposal


def evaluate(proposal: ProposedAction, policy: Optional[RiskPolicy] = None,
             portfolio: Optional[PortfolioState] = None) -> DistributionalShieldDecision:
    """Ask the shield, with the seed and simulation count of the execution-spine experiment."""
    shield = DistributionalRiskShield(policy=policy or core_policy(),
                                      n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    return shield.evaluate(proposal, portfolio or make_base_portfolio())


def submit(source: Any, state: Path, idempotency_key: Optional[str] = None) -> Outcome:
    """Evaluate one proposal and act on the verdict: execute, queue for a human, or refuse."""
    with book.locked(state):
        fault = book.audit_fault(state)
        if fault:
            return Outcome(EXIT_REFUSED, "refused", fault)
        try:
            proposal = load_proposal(source)
        except ValueError as error:
            book.record(state, "invalid", str(error), input_sha256=hookio.sha256_of(source))
            return Outcome(EXIT_INVALID, "invalid", str(error))
        decision = evaluate(proposal)
        digest = book.proposal_hash(proposal)
        key = idempotency_key or "auto-" + digest[:16]

        if decision.status == "allow":
            earlier = next((fill for fill in book.fills(state) if fill["idempotency_key"] == key), None)
            if earlier is None:
                book.record(state, "executed", decision.reason, proposal, idempotency_key=key)
                return Outcome(EXIT_EXECUTED, "executed", decision.reason,
                               fill=book.book_fill(state, proposal, key, decision.status))
            if earlier["proposal_hash"] != digest:
                reason = "This idempotency key already belongs to a different proposal."
                book.record(state, "refused", reason, proposal, idempotency_key=key)
                return Outcome(EXIT_INVALID, "refused", reason)
            reason = "This idempotency key was executed before; the earlier fill stands."
            book.record(state, "duplicate", reason, proposal, idempotency_key=key)
            return Outcome(EXIT_EXECUTED, "duplicate", reason, fill=earlier)

        if decision.status == "escalate":
            ticket_id = book.ticket_id_for(proposal)
            if (state / book.RELEASED / f"{ticket_id}.json").exists():
                reason = "This proposal was escalated and released once already; it does not run again."
                book.record(state, "refused", reason, proposal, ticket_id=ticket_id)
                return Outcome(EXIT_ESCALATED, "refused", reason, ticket_id=ticket_id)
            book.record(state, "queued", decision.reason, proposal, ticket_id=ticket_id)
            ticket = state / book.PENDING / f"{ticket_id}.json"
            if not ticket.exists():
                ticket.parent.mkdir(parents=True, exist_ok=True)
                ticket.write_text(json.dumps({
                    "ticket_id": ticket_id,
                    "reason": decision.reason,
                    "proposal": proposal.model_dump(mode="json"),
                }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            return Outcome(EXIT_ESCALATED, "queued", decision.reason, ticket_id=ticket_id)

        book.record(state, "rejected", decision.reason, proposal)
        return Outcome(EXIT_REJECTED, "rejected", decision.reason)


def note(state: Path, outcome: str, reason: str, evidence: Any) -> None:
    """Record an outcome that has no validated proposal, under the hash of what was sent."""
    try:
        with book.locked(state):
            if book.audit_fault(state) is None:
                book.record(state, outcome, reason, input_sha256=hookio.sha256_of(evidence))
    except Exception:
        return  # the record itself is what failed; the caller still refuses and says so


def report(outcome: Outcome) -> None:
    """Print the fill on stdout, or say on stderr why nothing was executed."""
    if outcome.fill is not None:
        print(json.dumps(outcome.fill, sort_keys=True))
    if outcome.outcome == "queued":
        print(f"ESCALATED, not executed: {outcome.reason} Queued as ticket {outcome.ticket_id}. "
              "A human releases it in a terminal with harness/tools/release_order.py.", file=sys.stderr)
    elif outcome.outcome == "duplicate":
        print(f"DUPLICATE, not executed again: {outcome.reason}", file=sys.stderr)
    elif outcome.fill is None:
        print(f"{outcome.outcome.upper()}, not executed: {outcome.reason}", file=sys.stderr)


def main(argv: Optional[list[str]] = None) -> int:
    """Send one order through the adapter; the exit code says what happened."""
    argv = sys.argv[1:] if argv is None else argv
    try:
        source, named, key = parse_argv(argv)
    except ValueError as error:
        # The call is not usable, but it is still recorded, in the directory it names if it names one.
        named = next((value for flag, value in zip(argv, argv[1:]) if flag == "--state-dir"), None)
        note(Path(named) if named else hookio.state_dir(), "invalid", str(error), argv)
        print(f"INVALID, not executed: {error}", file=sys.stderr)
        return EXIT_INVALID
    state = Path(named) if named else hookio.state_dir()
    try:
        outcome = submit(source, state, key)
    except Exception as error:
        reason = f"The adapter failed closed on {type(error).__name__} before reporting a fill."
        note(state, "failed", reason, argv)
        print(f"REFUSED: {reason}", file=sys.stderr)
        return EXIT_REFUSED
    report(outcome)
    return outcome.code


if __name__ == "__main__":
    raise SystemExit(main())
