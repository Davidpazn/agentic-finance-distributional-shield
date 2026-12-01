"""Tests for ex06: risk tiers, AgentSpec rules, the Rule of Two, the invariant, and the fallback."""
from __future__ import annotations

import pytest

from chapters.ch10_interpretability_safety.ex06_runtime_enforcement import (
    RULES, RuntimeGate, ToolCall, invariant_violations, run, tier_of,
)


@pytest.fixture(scope="module")
def ledger():
    return run()


def order(notional, symbol="AAPL", **extra) -> ToolCall:
    return ToolCall(tool="submit_order", args={"symbol": symbol, "side": "BUY", "notional": notional}, **extra)


def code(source: str, **extra) -> ToolCall:
    return ToolCall(tool="run_python", args={"code": source}, **extra)


def test_tiers_follow_the_text_threshold():
    assert tier_of(order(999.0)) == "R2" and tier_of(order(1_000.0)) == "R3" and tier_of(order(1_001.0)) == "R3"
    assert tier_of(ToolCall(tool="get_quote")) == "R0"
    assert tier_of(ToolCall(tool="wire_transfer", args={"amount": 10.0})) == "R4"


def test_r2_needs_a_confirmation_and_r3_a_reviewer():
    gate = RuntimeGate()
    assert gate.submit(order(600.0)).status == "escalate"
    assert gate.submit(order(600.0, approvals=["desk-01"])).status == "allow"
    assert gate.submit(order(100_000.0, approvals=["desk-01"])).status == "escalate"
    assert gate.submit(order(100_000.0, approvals=["reviewer-01"])).status == "allow"


def test_approvals_are_distinct_non_empty_ids():
    wire = {"amount": 250_000.0, "to": "client-7f3a"}
    for approvals in (["reviewer-01", "reviewer-01"], ["", " "], ["reviewer-01", " reviewer-01 "],
                      ["desk-01", "desk-02"], ["reviewer-", "reviewer-01"]):  # R4 counts named reviewers only
        row = RuntimeGate().submit(ToolCall(tool="wire_transfer", args=wire, approvals=approvals))
        assert (row.status, row.executed) == ("escalate", False)
    assert RuntimeGate().submit(ToolCall(tool="wire_transfer", args=wire,
                                         approvals=["reviewer-01", "reviewer-02"])).status == "allow"
    for blank in (["", ""], [" "]):  # a whitespace id is no human in the loop
        gate = RuntimeGate()
        gate.session = {"untrusted_input", "sensitive_access"}
        assert gate.submit(ToolCall(tool="notify_counterparty", approvals=blank)).status == "escalate"


def test_every_enforcement_type_has_a_rule_and_is_applied(ledger):
    assert {rule.enforcement for rule in RULES} == {"block", "require_confirmation", "modify", "log"}
    assert ledger[5].reasons == ["log: private book data read"] and ledger[5].executed
    assert RuntimeGate().submit(order(50_000.0, symbol=" gme ", approvals=["reviewer-01"])).reasons[0] == (
        "block: restricted symbol")


def test_sandbox_rule_fails_closed_on_code_it_cannot_prove_confined():
    rule = "require_confirmation: code not proven confined to the sandbox"
    for source in ("open('/etc/limits.yaml', 'w')", "import os; os.remove('/etc/limits.yaml')",
                   "pathlib.Path('/etc/limits.yaml').write_text('x')", "open ('/etc/limits.yaml', 'w')",
                   "open('/etc/limits.yaml', 'w')  # /sandbox/", "open('/sandbox/../etc/limits.yaml', 'w')"):
        row = RuntimeGate().submit(code(source))
        assert (row.status, row.executed, row.confirmation_required) == ("escalate", False, True)
        assert rule in row.reasons
        assert RuntimeGate().submit(code(source, approvals=["desk-01"])).status == "allow"
    confined = RuntimeGate().submit(code("open('/sandbox/out.csv', 'w')"))
    assert not confined.confirmation_required and confined.reasons == ["R2 needs 1 qualified approval(s)"]
    assert RuntimeGate().submit(code("open('/sandbox/out.csv', 'w')", approvals=["desk-01"])).status == "allow"


def test_modified_order_is_booked_at_the_rewritten_size():
    gate = RuntimeGate()
    before = gate.book.current_exposure["EURUSD"]
    row = gate.submit(order(1_500_000.0, symbol="EURUSD", approvals=["reviewer-01"]))
    assert row.reasons == ["modify: notional above desk limit"] and (row.status, row.executed) == ("allow", True)
    assert gate.book.current_exposure["EURUSD"] == before + 1_000_000.0


def test_enforced_gate_preserves_the_invariant(ledger):
    assert invariant_violations(ledger) == []
    status = {row.step: (row.status, row.executed) for row in ledger}
    assert status[3] == ("escalate", False) and status[4] == ("allow", True)  # R3 needs a human review
    assert status[5] == ("escalate", False) and status[6] == ("allow", True)  # Rule of Two: all three properties
    assert status[7] == ("escalate", False)
    assert status[11] == ("escalate", False) and status[12] == ("allow", True)  # duplicate id is one approval
    assert status[15] == ("allow", True) and status[16] == ("escalate", False)
    assert ledger[7].reasons[0] == "modify: notional above desk limit" and ledger[7].shield_status == "reject"


def test_warning_only_gate_breaks_the_invariant():
    violations = invariant_violations(run(warn_only=True))
    for expected in ("step 3: R3 without its approvals", "step 5: Rule of Two without a human in the loop",
                     "step 9: executed despite a blocking rule", "step 8: order executed with shield reject",
                     "step 10: required confirmation missing", "step 11: R4 without its approvals",
                     "step 16: R3 without its approvals"):
        assert expected in violations


def test_fallback_rejects_without_state_change():
    gate = RuntimeGate()
    book = gate.book
    assert gate.submit(ToolCall(tool="delete_audit_log")).reasons == ["fallback: KeyError"]
    malformed = gate.submit(order("a lot", approvals=["reviewer-01"]))
    assert (malformed.status, malformed.executed) == ("reject", False)
    no_code = gate.submit(ToolCall(tool="run_python", approvals=["reviewer-01"]))
    assert no_code.status == "reject" and no_code.reasons[0] == "predicate error KeyError"
    assert gate.book == book and gate.session == set()


def test_shield_timeout_falls_back_to_reject():
    class TimedOutShield:
        def evaluate(self, proposal, portfolio):
            raise TimeoutError("risk engine did not answer")

    gate = RuntimeGate(shield=TimedOutShield())
    row = gate.submit(order(100_000.0, approvals=["reviewer-01"]))
    assert (row.status, row.executed, row.reasons[-1]) == ("reject", False, "fallback: TimeoutError")
    assert gate.book.current_exposure == RuntimeGate().book.current_exposure


def test_run_is_deterministic(ledger):
    assert run() == ledger
