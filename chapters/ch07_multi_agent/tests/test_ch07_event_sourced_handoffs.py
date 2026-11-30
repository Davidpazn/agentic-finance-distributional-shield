"""Tests for ex02: typed messages, authenticated senders, hash-chained log, event-sourced replay."""
from __future__ import annotations

import pytest

from agentic_spine import make_base_portfolio
from chapters.ch07_multi_agent import ex02_event_sourced_handoffs as ex
from chapters.ch07_multi_agent._audit import fill_audit
from chapters.ch07_multi_agent._hashing import append_chained, sha256_json, verify_chain
from experiments.execution_spine import state_hash

N_SIMS = 5_000  # smaller Monte Carlo; the scenario decisions have a wide margin


@pytest.fixture()
def bus() -> ex.EventBus:
    return ex.run_desk(ex.make_desk(n_sims=N_SIMS))


def row_of(log: list, trace: str, topic: str) -> dict:
    return next(row for row in log if row["trace_id"] == trace and row["topic"] == topic)


def decision(bus: ex.EventBus, parent: dict, sender: str = "risk", reason: str = "forged", **overrides: str) -> dict:
    payload = {"status": "allow", "reason": reason, "proposal_hash": sha256_json(parent["payload"]),
               "policy_version": "any", "state_hash": state_hash(ex.book_at(bus.log)), **overrides}
    return {"trace_id": parent["trace_id"], "parent_id": parent["msg_id"], "sender": sender,
            "topic": "risk_decision", "payload": payload}


def fills(log: list) -> list:
    return [(r["payload"]["symbol"], r["payload"]["notional_value"]) for r in log if r["topic"] == "execution"]


def last_text(log: list) -> str:
    return [r for r in log if r["topic"] == "escalation"][-1]["payload"]["text"]


def test_replay_reconstructs_every_historical_state(bus: ex.EventBus) -> None:
    log, base = bus.log, make_base_portfolio().current_exposure
    first_fill = row_of(log, "trace-01", "execution")["seq"]
    assert ex.replay(log, base, upto=first_fill + 1)["AAPL"] == base["AAPL"] + 100_000.0
    assert ex.replay(log, base)["TLT"] == base["TLT"] + 150_000.0
    assert ex.checks(log)["risk decisions whose state replays"] == "3/3"
    assert fills(log) == [("AAPL", 100_000.0), ("TLT", 150_000.0)]


def test_one_trace_id_links_observation_to_execution(bus: ex.EventBus) -> None:
    trace = [row for row in bus.log if row["trace_id"] == "trace-01"]
    assert [row["topic"] for row in trace] == ["observation", "proposal", "risk_decision", "execution"]
    assert all(child["parent_id"] == parent["msg_id"] for parent, child in zip(trace, trace[1:]))


def test_chain_holds_and_tampering_is_located(bus: ex.EventBus) -> None:
    assert bus.log[0]["prev_hash"] == "0" * 64 and verify_chain(bus.log) is None
    assert ex.checks(bus.log)["tampered fill detected at seq"] == row_of(bus.log, "trace-02", "execution")["seq"]


def test_forged_decisions_from_other_identities_are_refused(bus: ex.EventBus) -> None:
    tsla = row_of(bus.log, "trace-03", "proposal")
    bus.publish(decision(bus, tsla, sender="peer-agent"), "peer-agent")
    assert last_text(bus.log).endswith("peer-agent may not publish risk_decision")
    bus.publish(decision(bus, tsla, sender="risk"), "peer-agent")
    assert last_text(bus.log).endswith("sender risk is not the publisher peer-agent")
    assert fills(bus.log) == [("AAPL", 100_000.0), ("TLT", 150_000.0)]


def test_even_a_risk_allow_cannot_fill_what_the_shield_refuses(bus: ex.EventBus) -> None:
    bus.publish(decision(bus, row_of(bus.log, "trace-03", "proposal")), "risk")
    assert last_text(bus.log).startswith("execution re-check: Notional $1,500,000.00 exceeds desk limit")
    bus.publish(decision(bus, row_of(bus.log, "trace-03", "observation")), "risk")
    assert last_text(bus.log) == "decision is not bound to a logged proposal"
    assert fills(bus.log) == [("AAPL", 100_000.0), ("TLT", 150_000.0)]


def test_a_decision_executes_once_and_only_on_the_state_it_saw(bus: ex.EventBus) -> None:
    genuine = row_of(bus.log, "trace-01", "risk_decision")
    replayed = {k: genuine[k] for k in ("trace_id", "parent_id", "sender", "topic", "payload")}
    bus.publish(replayed, "risk")
    assert last_text(bus.log).endswith("duplicate message")
    old_state = state_hash(ex.book_at(bus.log, genuine["seq"]))
    unfilled = row_of(bus.log, "trace-03", "proposal")  # a stale state is refused before any re-check
    bus.publish(decision(bus, unfilled, reason="retry", state_hash=old_state), "risk")
    assert last_text(bus.log) == "stale decision: the book changed after the risk check"
    assert fills(bus.log) == [("AAPL", 100_000.0), ("TLT", 150_000.0)]


def test_a_decision_must_carry_the_hash_of_the_proposal_it_points_at(bus: ex.EventBus) -> None:
    aapl, tsla = row_of(bus.log, "trace-01", "proposal"), row_of(bus.log, "trace-03", "proposal")
    bus.publish(decision(bus, tsla, proposal_hash=sha256_json(aapl["payload"])), "risk")
    assert last_text(bus.log) == "decision is not bound to a logged proposal"
    assert fills(bus.log) == [("AAPL", 100_000.0), ("TLT", 150_000.0)]


def test_a_proposal_fills_once_however_many_decisions_arrive(bus: ex.EventBus) -> None:
    aapl = row_of(bus.log, "trace-01", "proposal")
    bus.publish(decision(bus, aapl, reason="re-evaluated after a restart"), "risk")  # current state, new content
    assert last_text(bus.log) == "proposal already filled"
    assert fills(bus.log) == [("AAPL", 100_000.0), ("TLT", 150_000.0)]


def test_fills_come_only_from_the_executor_and_every_fill_is_audited(bus: ex.EventBus) -> None:
    assert fill_audit(bus.log) == (2, 2)
    loose = {"trace_id": "trace-99", "sender": "execution", "topic": "execution",
             "payload": {"symbol": "TSLA", "side": "BUY", "notional_value": 5_000_000.0}}
    bus.publish(loose, "execution")
    assert last_text(bus.log).endswith("fills come only from the executor after its shield re-check")
    tsla = row_of(bus.log, "trace-03", "proposal")
    bus.publish(decision(bus, tsla, reason="compromised allow"), "risk")  # the executor's re-check refuses it
    allow = [r for r in bus.log if r["topic"] == "risk_decision" and r["payload"]["reason"] == "compromised allow"][-1]
    tsla_fill = {"symbol": "TSLA", "side": "BUY", "notional_value": 1_500_000.0, "rationale": ""}
    bus.publish({"trace_id": "trace-03", "parent_id": allow["msg_id"], "sender": "execution", "topic": "execution",
                 "payload": tsla_fill}, "execution")
    assert last_text(bus.log).endswith("fills come only from the executor after its shield re-check")
    assert fills(bus.log) == [("AAPL", 100_000.0), ("TLT", 150_000.0)]
    aapl = row_of(bus.log, "trace-01", "proposal")
    bus.publish(decision(bus, tsla, reason="cross-bound", proposal_hash=sha256_json(aapl["payload"])), "risk")
    cross = [r for r in bus.log if r["topic"] == "risk_decision"][-1]
    injected = list(bus.log)  # rows written around the bus are caught by the audit
    genuine = row_of(injected, "trace-01", "execution")
    oversized = {**tsla_fill, "notional_value": 5_000_000.0}
    for parent_id, payload, msg_id in ((genuine["parent_id"], genuine["payload"], "msg-repeat"),
                                       (cross["msg_id"], tsla_fill, "msg-cross"), (None, loose["payload"], "msg-loose"),
                                       (allow["msg_id"], oversized, "msg-oversized")):
        append_chained(injected, {"seq": len(injected), "msg_id": msg_id, "trace_id": "trace-99",
                                  "parent_id": parent_id, "sender": "execution", "topic": "execution",
                                  "payload": payload})
    assert fill_audit(injected) == (2, 6)


def test_forged_fills_and_non_messages_are_refused(bus: ex.EventBus) -> None:
    before = ex.replay(bus.log, make_base_portfolio().current_exposure)
    forged = {"trace_id": "trace-99", "sender": "peer-agent", "topic": "execution",
              "payload": {"symbol": "TSLA", "side": "BUY", "notional_value": 5_000_000.0}}
    bus.publish(forged, "peer-agent")
    assert last_text(bus.log).endswith("peer-agent may not publish execution")
    bus.publish(None, "peer-agent")
    assert last_text(bus.log).endswith("not a mapping")
    assert ex.replay(bus.log, make_base_portfolio().current_exposure) == before
    assert row_of(bus.log, "trace-04", "escalation")["payload"]["text"].endswith("ValidationError")


def test_crashing_subscriber_fails_closed() -> None:
    def broken(env: ex.Envelope, log: list) -> list:
        raise RuntimeError("venue gateway down")

    log = ex.run_desk({**ex.make_desk(n_sims=N_SIMS), "risk_decision": [("execution", broken)]}).log
    assert fills(log) == []
    assert [r["payload"]["text"] for r in log if r["topic"] == "escalation"].count(
        "execution failed closed on RuntimeError") == 3


def test_runs_are_deterministic(bus: ex.EventBus) -> None:
    again = ex.run_desk(ex.make_desk(n_sims=N_SIMS))
    assert [row["row_hash"] for row in again.log] == [row["row_hash"] for row in bus.log]
