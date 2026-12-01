"""Release of an escalated paper order by a person at a terminal (Chapter 1, committees and bounded negotiation).

"No specialist role can grant itself execution authority", and Chapter 2 puts
the same rule on components: none should be able to grant itself new
permissions. Here that rule is only as strong as its two checks. The hook
denies a command that names this file, and this file refuses unless stdin and
stdout are a terminal and the approver types the ticket id back. Neither check
holds against a process that can run its own code: the release authority of a
real system is a credential the agent does not hold.

Run, in a terminal: python harness/tools/release_order.py tkt-<id> --approver reviewer-01
"""
from __future__ import annotations

import argparse
import json
import os
import re
import runpy
import sys
from pathlib import Path
from typing import Optional

if "harness" not in sys.modules:  # run as a script: load the package by path, not through sys.path
    runpy.run_path(str(Path(__file__).resolve().parents[2] / "harness" / "__init__.py"))

from harness.hooks import hookio
from harness.tools import book, submit_order as adapter

EXIT_RELEASED, EXIT_REFUSED = 0, 1
TICKET_PATTERN = re.compile(r"tkt-[0-9a-f]{12}")
APPROVER_PATTERN = re.compile(r"[a-z0-9]+(-[a-z0-9]+)+")


def interactive_terminal() -> bool:
    """True when stdin and stdout are both a terminal."""
    return sys.stdin.isatty() and sys.stdout.isatty()


def typed_ticket(prompt: str) -> str:
    """Show the approver what is being released and return what they type back."""
    return input(prompt).strip()


def release(ticket_id: str, approver: str, state: Path) -> adapter.Outcome:
    """Release one pending ticket if a person confirms it and the shield still does not reject it."""
    if not TICKET_PATTERN.fullmatch(ticket_id) or not APPROVER_PATTERN.fullmatch(approver):
        # Nothing is recorded: neither value has the form that may be written to the chain.
        return adapter.Outcome(EXIT_REFUSED, "refused",
                               "Give a ticket id (tkt-...) and an opaque approver id such as reviewer-01.")

    def refuse(reason: str) -> adapter.Outcome:
        book.record(state, "release_refused", reason, ticket_id=ticket_id, approver=approver)
        return adapter.Outcome(EXIT_REFUSED, "refused", reason, ticket_id=ticket_id)

    with book.locked(state):
        fault = book.audit_fault(state)
        if fault:  # checked first: nothing is appended to a chain that does not verify
            return adapter.Outcome(EXIT_REFUSED, "refused", fault, ticket_id=ticket_id)
        if not interactive_terminal():
            return refuse("Release is a human step: run it yourself in an interactive terminal.")
        pending = state / book.PENDING / f"{ticket_id}.json"
        if not pending.exists():
            return refuse("No pending ticket with this id: it was never queued, or it was released already.")
        try:
            proposal = adapter.load_proposal(json.loads(pending.read_text(encoding="utf-8"))["proposal"])
        except (ValueError, KeyError, TypeError) as error:
            return refuse(f"The ticket cannot be read ({type(error).__name__}).")
        if book.ticket_id_for(proposal) != ticket_id:
            return refuse("The ticket does not match its proposal; it was changed after it was queued.")
        history = {row["outcome"] for row in book.audit_rows(state) if row.get("ticket_id") == ticket_id}
        if "queued" not in history:
            return refuse("The adapter never queued this ticket; a ticket file alone releases nothing.")
        if "released" in history or any(fill["idempotency_key"] == ticket_id for fill in book.fills(state)):
            return refuse("This ticket was executed already; a ticket releases once.")
        decision = adapter.evaluate(proposal)
        if decision.status not in ("allow", "escalate"):
            return refuse(f"The shield no longer admits this order: {decision.reason}")
        order = f"{proposal.side} {proposal.symbol} {proposal.notional_value:,.2f}"
        # Every field that is not at its default, so an option reads as an option. JSON keeps it on one
        # line in ASCII: caller text such as the rationale cannot send control characters to the terminal.
        fields = json.dumps(proposal.model_dump(mode="json", exclude_defaults=True), sort_keys=True)
        prompt = (f"Release {order}? The shield says {decision.status}: {decision.reason}\n"
                  f"Fields not at their default: {fields}\n"
                  "Type the ticket id to confirm: ")
        if typed_ticket(prompt) != ticket_id:
            return refuse("The ticket id typed back did not match; nothing was released.")
        book.record(state, "released", decision.reason, proposal, ticket_id=ticket_id, approver=approver)
        fill = book.book_fill(state, proposal, ticket_id, decision.status, approver)
        (state / book.RELEASED).mkdir(exist_ok=True)
        os.replace(pending, state / book.RELEASED / pending.name)
    return adapter.Outcome(EXIT_RELEASED, "released", decision.reason, fill=fill, ticket_id=ticket_id)


def main(argv: Optional[list[str]] = None) -> int:
    """Release one ticket from the command line; 0 means released, anything else means nothing ran."""
    parser = argparse.ArgumentParser(
        description="Release one escalated paper order. A human step: run it in a terminal.")
    parser.add_argument("ticket_id", help="the ticket named by submit_order.py, for example tkt-0123456789ab")
    parser.add_argument("--approver", required=True, help="your opaque reviewer id, for example reviewer-01")
    parser.add_argument("--state-dir", type=Path, default=None, help="state directory (default: .harness-state)")
    args = parser.parse_args(argv)
    state = args.state_dir or hookio.state_dir()
    try:
        outcome = release(args.ticket_id, args.approver, state)
    except Exception as error:
        reason = f"The release failed closed on {type(error).__name__} before reporting a fill."
        adapter.note(state, "failed", reason, [args.ticket_id, args.approver])
        print(f"REFUSED: {reason}", file=sys.stderr)
        return EXIT_REFUSED
    adapter.report(outcome)
    return outcome.code


if __name__ == "__main__":
    raise SystemExit(main())
