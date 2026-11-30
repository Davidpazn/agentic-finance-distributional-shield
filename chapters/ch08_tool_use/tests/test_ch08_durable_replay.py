"""Tests for ex06: the replay invariant, the Figure's crash, audit completeness, failure cost, fail-closed replay."""
from __future__ import annotations

import numpy as np
import pytest

from agentic_spine import core_policy, make_base_portfolio
from chapters.ch08_tool_use._audit import HashChainedLog, SimClock
from chapters.ch08_tool_use.ex06_durable_replay import (
    MockLiquidityLLM,
    NonDeterminismError,
    WorkflowContext,
    audit_completeness,
    execution_workflow,
    failure_cost_ratio,
    make_live,
    run_demo,
    run_with_recovery,
)
from experiments.execution_spine import policy_version, state_hash


def test_replay_serves_history_and_dispatches_only_the_missing_activities() -> None:
    durable = run_with_recovery(durable=True)
    assert durable["llm_calls"] == 1 and durable["orders"] == 1 and durable["outcome"] == "executed"
    assert durable["decisions_after"] == durable["decisions_before_crash"]
    assert durable["dispatched_after"] == ["submit_order", "record_fill"]
    assert [r["activity"] for r in durable["history_at_crash"]] == ["get_orderbook", "llm_classify_liquidity",
                                                                    "get_positions"]


def test_order_records_the_policy_version_and_state_it_was_authorized_under() -> None:
    order = run_with_recovery(durable=True)["history"][3]
    assert order["activity"] == "submit_order"
    assert order["args"]["policy_version"] == policy_version(core_policy())
    assert order["args"]["state_hash"] == state_hash(make_base_portfolio())


def test_naive_restart_calls_the_llm_again_and_branches_differently() -> None:
    naive = run_with_recovery(durable=False)
    assert naive["llm_calls"] == 2 and naive["decisions_after"] != naive["decisions_before_crash"]


def test_tool_call_determinism_replay_returns_the_recorded_market_state() -> None:
    durable = run_with_recovery(durable=True)
    assert "get_orderbook" not in durable["dispatched_after"]
    assert durable["history"][0] == durable["history_at_crash"][0]
    assert durable["history"][0]["result"]["decision_time_timestamp"] < durable["history"][3]["started"]


def test_audit_completeness_holds_and_detects_tampering() -> None:
    demo = run_demo()
    assert demo["completeness"] == {"totality": True, "ordering": True, "decision traceability": True,
                                    "immutability": True}
    assert demo["tampered_row"] == 1


def test_totality_and_ordering_detect_a_missing_field_and_swapped_rows() -> None:
    history = run_with_recovery(durable=True)["history"]
    without_result = [dict(row) for row in history]
    del without_result[2]["result"]
    assert audit_completeness(without_result)["totality"] is False
    swapped = [history[1], history[0]] + history[2:]
    assert audit_completeness(swapped)["ordering"] is False


def test_replay_that_leaves_history_unread_fails_closed() -> None:
    history = run_with_recovery(durable=True)["history"]
    ctx = WorkflowContext(HashChainedLog(), {}, SimClock(), recorded=history)
    with pytest.raises(NonDeterminismError):
        ctx.run(lambda c: c.activity("get_orderbook", {"symbol": "AAPL"}))


def test_invalid_llm_label_escalates_and_sends_nothing() -> None:
    clock, orders, spent = SimClock(), [], []
    ctx = WorkflowContext(HashChainedLog(), make_live(MockLiquidityLLM(("very liquid",)), clock, orders, spent), clock)
    assert ctx.run(execution_workflow) == "escalate"
    assert ctx.dispatched[-1] == "escalate_to_trader" and orders == []


def test_crash_after_the_gateway_call_sends_one_order_only_with_a_key() -> None:
    assert run_with_recovery(True, None, "submit_order", honor_keys=True)["orders"] == 1
    assert run_with_recovery(True, None, "submit_order", honor_keys=False)["orders"] == 2
    order = run_with_recovery(durable=True)["history"][3]["args"]
    assert order["idempotency_key"] == run_with_recovery(durable=True)["history"][3]["args"]["idempotency_key"]


def test_truncated_history_is_not_decision_traceable() -> None:
    history = run_with_recovery(durable=True)["history"]
    assert audit_completeness(history[:3])["decision traceability"] is False


def test_changed_code_fails_closed_without_live_dispatch() -> None:
    demo = run_demo()
    assert demo["changed_code"].startswith("NonDeterminismError") and demo["live_after_change"] == 0


def test_shield_refusal_escalates_and_never_submits() -> None:
    clock, orders, spent = SimClock(), [], []
    live = make_live(MockLiquidityLLM(), clock, orders, spent)
    concentrated = {**make_base_portfolio().current_exposure, "AAPL": 1_110_000.0}
    live["get_positions"] = lambda args: concentrated
    ctx = WorkflowContext(HashChainedLog(), live, clock)
    assert execution_workflow(ctx) == "reject"
    assert "submit_order" not in ctx.dispatched and ctx.dispatched[-1] == "escalate_to_trader" and orders == []


def test_failure_cost_bound_matches_the_text() -> None:
    assert failure_cost_ratio([1.0] * 10) == 0.1
    rng = np.random.default_rng(8)
    for _ in range(500):
        k = int(rng.integers(1, 20))
        failed = float(rng.uniform(0.1, 5.0))
        completed = list(failed + rng.uniform(0.0, 5.0, size=k))  # c_i >= c_{k+1}
        assert failure_cost_ratio(completed + [failed]) <= 1.0 / (k + 1) + 1e-12
    assert failure_cost_ratio([1.0] * 9 + [10.0]) > 1.0 / 10


def test_wasted_cost_durable_zero_naive_completed_work() -> None:
    demo = run_demo()
    assert demo["durable"]["spent"] - demo["clean_cost"] == 0.0
    assert demo["naive"]["spent"] - demo["clean_cost"] == 22.0  # get_orderbook + LLM + get_positions


def test_demo_is_deterministic() -> None:
    assert run_demo() == run_demo()
