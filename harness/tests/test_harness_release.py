"""The release step: a person at a terminal confirms one queued ticket, once.

The terminal and the typed confirmation are faked here through the module's
two functions. That is also the limit of the step: any code that can call the
module can do the same, which is why the README calls it a convention.
"""
from __future__ import annotations

import fcntl
import io
import json
import shutil
import threading
from pathlib import Path

import pytest

from agentic_spine import core_policy
from harness.hooks import audit_trail, hookio
from harness.tools import book, release_order, submit_order as adapter

RELEASE = "harness/tools/release_order.py"
ESCALATE = {"symbol": "NVDA", "side": "BUY", "notional_value": 500_000.0, "rationale": "Add to semis."}


@pytest.fixture
def at_terminal(monkeypatch) -> list[str]:
    """A person at a terminal who types the ticket id back; the prompts they were shown are returned."""
    prompts: list[str] = []

    def type_it_back(prompt: str) -> str:
        prompts.append(prompt)
        return book.ticket_id_for(adapter.load_proposal(ESCALATE))

    monkeypatch.setattr(release_order, "interactive_terminal", lambda: True)
    monkeypatch.setattr(release_order, "typed_ticket", type_it_back)
    return prompts


def queue_ticket(state: Path) -> str:
    outcome = adapter.submit(ESCALATE, state)
    assert outcome.ticket_id is not None
    return outcome.ticket_id


def outcomes(state: Path) -> list[str]:
    return [row["outcome"] for row in book.audit_rows(state)]


def test_release_without_a_terminal_is_refused(tmp_path):
    ticket = queue_ticket(tmp_path)
    outcome = release_order.release(ticket, "reviewer-01", tmp_path)       # pytest gives the process no terminal
    assert (outcome.code, outcome.outcome, outcome.fill) == (release_order.EXIT_REFUSED, "refused", None)
    assert "interactive terminal" in outcome.reason
    assert book.fills(tmp_path) == [] and (tmp_path / "pending" / f"{ticket}.json").exists()
    assert outcomes(tmp_path) == ["queued", "release_refused"]


@pytest.mark.parametrize("stdin_is_terminal, stdout_is_terminal", [(True, True), (True, False), (False, True)])
def test_both_ends_must_be_a_terminal(monkeypatch, stdin_is_terminal, stdout_is_terminal):
    class Stream(io.StringIO):
        def __init__(self, terminal: bool) -> None:
            super().__init__()
            self.terminal = terminal

        def isatty(self) -> bool:
            return self.terminal

    monkeypatch.setattr("sys.stdin", Stream(stdin_is_terminal))
    monkeypatch.setattr("sys.stdout", Stream(stdout_is_terminal))
    assert release_order.interactive_terminal() is (stdin_is_terminal and stdout_is_terminal)


def test_release_cli_has_no_terminal_when_an_agent_runs_it(tmp_path, run_script):
    ticket = queue_ticket(tmp_path)
    done = run_script(RELEASE, ticket, "--approver", "reviewer-01", "--state-dir", str(tmp_path))
    assert done.returncode == release_order.EXIT_REFUSED and done.stdout == ""
    assert "interactive terminal" in done.stderr
    assert not (tmp_path / book.BLOTTER).exists()


def test_release_by_a_person_shows_the_order_and_executes_once(tmp_path, at_terminal):
    ticket = queue_ticket(tmp_path)
    outcome = release_order.release(ticket, "reviewer-01", tmp_path)
    assert (outcome.code, outcome.outcome) == (release_order.EXIT_RELEASED, "released")
    assert "BUY NVDA 500,000.00" in at_terminal[0] and "CVaR 95%" in at_terminal[0]
    assert outcome.fill["approver"] == "reviewer-01" and outcome.fill["shield_status"] == "escalate"
    assert outcome.fill["proposal"] == adapter.load_proposal(ESCALATE).model_dump(mode="json")
    assert book.fills(tmp_path) == [outcome.fill] and (tmp_path / "released" / f"{ticket}.json").exists()
    released = book.audit_rows(tmp_path)[-1]
    assert (released["outcome"], released["ticket_id"], released["approver"]) == ("released", ticket, "reviewer-01")
    assert audit_trail.verify(tmp_path / hookio.ORDER_AUDIT) == (True, -1)

    assert release_order.release(ticket, "reviewer-01", tmp_path).outcome == "refused"
    # Putting the ticket back and deleting the blotter does not help: the chain holds the release.
    shutil.copy(tmp_path / "released" / f"{ticket}.json", tmp_path / "pending" / f"{ticket}.json")
    (tmp_path / book.BLOTTER).unlink()
    forged = release_order.release(ticket, "reviewer-01", tmp_path)
    assert forged.outcome == "refused" and "releases once" in forged.reason and book.fills(tmp_path) == []
    # Nor does proposing it again: the adapter does not queue a released proposal twice.
    resubmitted = adapter.submit(ESCALATE, tmp_path)
    assert resubmitted.outcome == "refused" and resubmitted.fill is None


def test_the_prompt_shows_every_field_not_at_its_default(tmp_path, monkeypatch):
    """An option of 1,000,000 must not read like a plain order of that size; caller text arrives escaped."""
    option = dict(ESCALATE, notional_value=1_000_000.0, asset_class="option", delta=0.5, rationale="x \x1b[2K")
    ticket, shown = adapter.submit(option, tmp_path).ticket_id, []
    monkeypatch.setattr(release_order, "interactive_terminal", lambda: True)
    monkeypatch.setattr(release_order, "typed_ticket", lambda prompt: shown.append(prompt) or ticket)
    assert release_order.release(ticket, "reviewer-01", tmp_path).outcome == "released"
    assert '"asset_class": "option"' in shown[0] and '"delta": 0.5' in shown[0]
    assert "\x1b" not in shown[0] and "\\u001b" in shown[0]


def test_no_record_no_release(tmp_path, at_terminal, monkeypatch):
    """The `released` row is written before the fill: if it cannot be written, nothing is booked."""
    ticket, record = queue_ticket(tmp_path), book.record

    def unwritable(state, outcome, *args, **kwargs):
        if outcome == "released":
            raise OSError("the audit log cannot be written")
        record(state, outcome, *args, **kwargs)

    monkeypatch.setattr(book, "record", unwritable)
    with pytest.raises(OSError):
        release_order.release(ticket, "reviewer-01", tmp_path)
    assert book.fills(tmp_path) == [] and (tmp_path / "pending" / f"{ticket}.json").exists()


def test_release_needs_the_ticket_id_typed_back(tmp_path, monkeypatch):
    ticket = queue_ticket(tmp_path)
    monkeypatch.setattr(release_order, "interactive_terminal", lambda: True)
    monkeypatch.setattr(release_order, "typed_ticket", lambda prompt: "yes")
    outcome = release_order.release(ticket, "reviewer-01", tmp_path)
    assert outcome.outcome == "refused" and "typed back" in outcome.reason
    assert book.fills(tmp_path) == [] and (tmp_path / "pending" / f"{ticket}.json").exists()


def test_a_ticket_file_the_adapter_never_queued_releases_nothing(tmp_path, at_terminal):
    proposal = adapter.load_proposal(ESCALATE)
    ticket = book.ticket_id_for(proposal)
    (tmp_path / "pending").mkdir()
    (tmp_path / "pending" / f"{ticket}.json").write_text(json.dumps({"proposal": proposal.model_dump(mode="json")}))
    outcome = release_order.release(ticket, "reviewer-01", tmp_path)
    assert outcome.outcome == "refused" and "never queued" in outcome.reason
    assert book.fills(tmp_path) == [] and at_terminal == []


def test_release_asks_the_shield_again(tmp_path, at_terminal, monkeypatch):
    ticket = queue_ticket(tmp_path)
    restricted, evaluate = core_policy().model_copy(update={"restricted_list": ["NVDA"]}), adapter.evaluate
    monkeypatch.setattr(adapter, "evaluate", lambda proposal: evaluate(proposal, policy=restricted))
    outcome = release_order.release(ticket, "reviewer-01", tmp_path)
    assert outcome.outcome == "refused" and "Symbol NVDA is restricted." in outcome.reason
    assert book.fills(tmp_path) == [] and (tmp_path / "pending" / f"{ticket}.json").exists()


def test_release_refuses_a_ticket_changed_after_queueing(tmp_path, at_terminal):
    ticket = queue_ticket(tmp_path)
    path = tmp_path / "pending" / f"{ticket}.json"
    path.write_text(path.read_text().replace("500000.0", "100000.0"))
    outcome = release_order.release(ticket, "reviewer-01", tmp_path)
    assert outcome.outcome == "refused" and "does not match" in outcome.reason
    assert book.fills(tmp_path) == []


def test_release_refuses_on_a_broken_chain_and_adds_nothing_to_it(tmp_path, at_terminal, monkeypatch):
    ticket = queue_ticket(tmp_path)
    log = tmp_path / hookio.ORDER_AUDIT
    log.write_text(log.read_text().replace("CVaR", "VaR"))
    broken = log.read_bytes()
    assert release_order.release(ticket, "reviewer-01", tmp_path).outcome == "refused"
    monkeypatch.setattr(release_order, "interactive_terminal", lambda: False)
    assert release_order.release(ticket, "reviewer-01", tmp_path).outcome == "refused"
    assert book.fills(tmp_path) == [] and log.read_bytes() == broken


@pytest.mark.parametrize("ticket, approver", [
    ("tkt-000000000000", "reviewer-01"),     # never queued
    ("../../outside", "reviewer-01"),        # not a ticket id: no path leaves the state directory
    ("TICKET", "REVIEWER 01"),               # not an opaque id
    ("TICKET", ""),
])
def test_release_refuses_unknown_tickets_and_bad_ids(tmp_path, at_terminal, ticket, approver):
    real = queue_ticket(tmp_path)
    ticket = real if ticket == "TICKET" else ticket
    outcome = release_order.release(ticket, approver, tmp_path)
    assert (outcome.code, outcome.fill) == (release_order.EXIT_REFUSED, None)
    assert book.fills(tmp_path) == []
    written = (tmp_path / hookio.ORDER_AUDIT).read_text()
    assert "outside" not in written and "REVIEWER" not in written     # an id of the wrong form is never written


def test_release_cli_fails_closed_and_says_so_in_the_chain(tmp_path, at_terminal, capsys):
    ticket = queue_ticket(tmp_path)
    (tmp_path / book.BLOTTER).write_text("{not a fill\n")
    code = release_order.main([ticket, "--approver", "reviewer-01", "--state-dir", str(tmp_path)])
    assert code == release_order.EXIT_REFUSED and "failed closed on JSONDecodeError" in capsys.readouterr().err
    assert outcomes(tmp_path) == ["queued", "failed"]


def test_release_waits_for_the_state_lock(tmp_path, at_terminal):
    ticket = queue_ticket(tmp_path)
    with open(tmp_path / "lock", "a") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX)
        caller = threading.Thread(target=release_order.release, args=(ticket, "reviewer-01", tmp_path))
        caller.start()
        caller.join(timeout=1.0)
        assert caller.is_alive() and book.fills(tmp_path) == []
    caller.join(timeout=30)
    assert not caller.is_alive() and len(book.fills(tmp_path)) == 1
