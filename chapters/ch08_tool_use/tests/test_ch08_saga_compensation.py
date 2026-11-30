"""Tests for ex07: saga paths, pivot semantics, fail-closed escalation, and the consistency-bound counterexample."""
from __future__ import annotations

import numpy as np
import pytest

from chapters.ch08_tool_use.ex07_saga_compensation import (
    COUNTEREXAMPLE,
    RETRYABLE_CAP,
    ScriptedServices,
    bound_as_printed,
    bound_union,
    inconsistency_exact,
    inconsistency_monte_carlo,
    run_demo,
    run_saga,
)


def _actions(script: dict[str, list[str]]) -> tuple[str, list[str]]:
    status, history = run_saga(ScriptedServices(script))
    return status, [row["action"] for row in history]


def test_forward_path_commits_every_transaction_once() -> None:
    assert _actions({}) == ("committed", ["debit_sender", "execute_fx", "credit_recipient", "record_ledger"])


def test_pivot_failure_compensates_in_reverse_order() -> None:
    status, actions = _actions({"credit_recipient": ["permanent"]})
    assert status == "compensated" and actions[-2:] == ["reverse_fx", "credit_sender"]


def test_permanent_failure_is_not_retried_and_compensates_at_once() -> None:
    assert _actions({"execute_fx": ["permanent"]}) == ("compensated", ["debit_sender", "execute_fx", "credit_sender"])


def test_after_the_pivot_steps_are_retried_never_compensated() -> None:
    status, actions = _actions({"record_ledger": ["transient"] * 3})
    assert status == "committed" and actions.count("record_ledger") == 4
    assert "credit_sender" not in actions and "reverse_fx" not in actions


def test_failed_compensation_or_stuck_ledger_escalates() -> None:
    assert _actions({"execute_fx": ["transient"] * 4, "credit_sender": ["transient"] * 3})[0] == "inconsistent: escalate"
    assert _actions({"record_ledger": ["transient"] * RETRYABLE_CAP})[0] == "inconsistent: escalate"


class _RaisingServices(ScriptedServices):
    def __init__(self, raising: set[str]) -> None:
        super().__init__({})
        self.raising = raising

    def call(self, name: str) -> str:
        if name in self.raising:
            raise ConnectionError(f"{name} unreachable")
        return super().call(name)


def test_a_raising_service_takes_the_compensation_path_and_is_recorded() -> None:
    status, history = run_saga(_RaisingServices({"execute_fx"}))
    assert status == "compensated"
    assert [(r["action"], r["outcome"]) for r in history] == [
        ("debit_sender", "ok"), ("execute_fx", "permanent: ConnectionError"), ("credit_sender", "ok")]
    assert run_saga(_RaisingServices({"execute_fx", "credit_sender"}))[0] == "inconsistent: escalate"


def test_counterexample_printed_bound_is_below_the_true_probability() -> None:
    p, q, r = COUNTEREXAMPLE["p"], COUNTEREXAMPLE["q"], COUNTEREXAMPLE["R"]
    exact = inconsistency_exact(p, q, r)
    assert exact == pytest.approx(0.9 * 0.1 * 0.5 + 0.9 * 0.9 * 0.1 * (1 - 0.5 * 0.5))  # 0.10575
    assert bound_as_printed(p, q, r) == pytest.approx(0.055) and bound_as_printed(p, q, r) < exact
    assert bound_union(p, q, r) == pytest.approx(0.15) and bound_union(p, q, r) >= exact
    assert inconsistency_monte_carlo(p, q, r, n=200_000) == pytest.approx(exact, abs=0.003)


def test_union_form_bounds_the_exact_probability() -> None:
    rng = np.random.default_rng(8)
    for _ in range(500):
        n = int(rng.integers(2, 7))
        p, q = list(rng.uniform(0, 0.5, size=n)), list(rng.uniform(0, 0.9, size=n - 1))
        r = int(rng.integers(1, 6))
        assert inconsistency_exact(p, q, r) <= bound_union(p, q, r) + 1e-12


def test_both_bounds_vanish_as_r_grows() -> None:
    p, q = COUNTEREXAMPLE["p"], COUNTEREXAMPLE["q"]
    assert bound_union(p, q, 60) < 1e-15 and bound_as_printed(p, q, 60) < 1e-15


def test_demo_is_deterministic() -> None:
    assert run_demo() == run_demo()
