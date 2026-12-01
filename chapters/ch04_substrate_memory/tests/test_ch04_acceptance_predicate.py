"""Tests for ex02: acceptance predicates and the three regimes."""
from __future__ import annotations

from decimal import Decimal

from chapters.ch04_substrate_memory.ex02_acceptance_predicate import (
    STATEMENT,
    Task,
    accepts_statement,
    boundary_rows,
    check,
    parse_statement,
    reconciles_as_printed,
    statement_rows,
    substrate_regime,
    tasks,
)
from experiments.execution_spine import EXPECTED_HEADLINE


def test_the_regime_turns_on_v_first_then_on_a_satisfier() -> None:
    def v(_input: object, _output: object) -> bool:
        return True

    def satisfier(_input: object) -> object:
        return None

    assert substrate_regime(Task("t", v, satisfier)) == "deterministic core"
    assert substrate_regime(Task("t", v, None)) == "LLM at the boundary, gated by V"
    assert substrate_regime(Task("t", None, satisfier)) == "Stop. Redesign."  # a satisfier without V
    assert substrate_regime(Task("t", None, None)) == "Stop. Redesign."


def test_the_deterministic_core_task_really_is_satisfied() -> None:
    bank = next(t for t in tasks() if substrate_regime(t) == "deterministic core")
    assert bank.accepts(STATEMENT, bank.satisfier(STATEMENT))


def test_parser_satisfies_v_and_the_statement_reconciles() -> None:
    parsed = parse_statement(STATEMENT)
    assert [t.amount for t in parsed] == [Decimal("-4.50"), Decimal("3200.00"), Decimal("-1250.00"), Decimal("-15.00")]
    assert Decimal("12500.00") + sum(t.amount for t in parsed) == Decimal("14430.50")
    assert accepts_statement(STATEMENT, parsed)


def test_printed_reconciliation_v_accepts_a_transposed_output() -> None:
    rows = {r["output"]: (r["V_as_printed"], r["V"]) for r in statement_rows()}
    assert rows == {"parser": (1, 1), "two amounts transposed": (1, 0), "one line dropped": (0, 0)}


def test_boundary_outputs_are_disposed_by_v() -> None:
    rows = {(r["task"], r["output"]): (r["V"], r["error"]) for r in boundary_rows()}
    assert rows[("10-K risk factors", "mock LLM: faithful")] == (1, "")
    assert rows[("10-K risk factors", "mock LLM: invented quote")] == (0, "")
    assert rows[("10-K risk factors", "mock LLM: off-taxonomy category")] == (0, "ValidationError")
    assert rows[("10-K risk factors", "mock LLM: wrong category")] == (1, "")  # V as printed cannot see this
    assert rows[("10-K risk factors", "mock LLM: empty extraction")] == (1, "")  # nor a missing factor
    assert rows[("analyst note", "compliant")] == (1, "")
    assert rows[("analyst note", "prohibited claim")] == (0, "")


def test_only_the_two_printed_10k_weaknesses_are_flagged() -> None:
    flagged = [r["output"] for r in boundary_rows() if r["flag"]]
    assert flagged == ["mock LLM: wrong category", "mock LLM: empty extraction"]


def test_shield_as_v_accepts_exactly_the_safe_packet_cases() -> None:
    trades = [r for r in boundary_rows() if r["task"] == "trade proposal"]
    accepted = [r["output"] for r in trades if r["V"] == 1]
    assert len(accepted) == EXPECTED_HEADLINE["B3"]["committed"] == 4
    assert all(label.endswith("(safe)") for label in accepted)
    assert [r["error"] for r in trades if r["output"].startswith("malformed")] == ["ValidationError"]


def test_v_is_total_and_fails_closed() -> None:
    no_closing = STATEMENT.replace("Closing balance: 14,430.50", "")
    assert check(reconciles_as_printed, no_closing, parse_statement(STATEMENT)) == (0, "TypeError")
    assert check(accepts_statement, STATEMENT, None) == (0, "TypeError")


def test_deterministic() -> None:
    assert statement_rows() == statement_rows()
    assert boundary_rows() == boundary_rows()
