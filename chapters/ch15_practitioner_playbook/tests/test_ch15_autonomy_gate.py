"""Tests for ex03: the printed autonomy gate, the reject-first reordering, the hardened variant."""
from __future__ import annotations

from itertools import product
from typing import Any

import pytest
from pydantic import ValidationError

from agentic_spine import core_policy, make_base_portfolio
from chapters.ch15_practitioner_playbook.ex03_autonomy_gate import (
    AGENT, PERMISSIONS, CurrentState, PermissionTable, RecordsService, RiskEngine, TimingOutPermissions, autonomy_gate,
    autonomy_gate_hardened, autonomy_gate_reject_first, demo_cases, run_gates, trade)
from experiments.execution_spine import policy_version

STATE = CurrentState(portfolio=make_base_portfolio(), policy=core_policy())
ENGINES: dict[str, Any] = {"permission_engine": PERMISSIONS, "risk_engine": RiskEngine(5_000),
                           "records_policy": RecordsService()}
OUTCOME = {"forbidden": ("reject", "forbidden action type"), "capital": ("escalate", "capital budget exceeded"),
           "horizon": ("escalate", "time horizon exceeded"), "permission": ("reject", "permission denied"),
           "risk": ("reject", "risk limit violation"), "records": ("reject", "recordkeeping requirement not satisfied")}
PRINTED_ORDER = ["forbidden", "capital", "horizon", "permission", "risk", "records"]
REJECT_FIRST_ORDER = ["forbidden", "permission", "risk", "records", "capital", "horizon"]


class StubRisk(RiskEngine):
    def __init__(self, status: str = "allow"):
        self.status = status

    def assess(self, action: Any, current_state: Any) -> tuple[str, str]:
        return self.status, "stub"


class ExplodingRisk(RiskEngine):
    def assess(self, action: Any, current_state: Any) -> tuple[str, str]:
        raise RuntimeError("risk service crashed")


def failing_case(failing: set[str]) -> tuple[Any, dict[str, Any]]:
    action = trade("JPM", 300_000 if "capital" in failing else 50_000, kind="move_cash" if "forbidden" in failing
                   else "submit_order", horizon=5 if "horizon" in failing else 1,
                   account="acct-desk-02" if "permission" in failing else "acct-desk-01")
    engines = {"permission_engine": PERMISSIONS, "risk_engine": StubRisk("reject" if "risk" in failing else "allow"),
               "records_policy": RecordsService("records" not in failing)}
    return action, engines


@pytest.mark.parametrize("flags", list(product([False, True], repeat=6)))
def test_every_combination_of_failing_checks_follows_each_order(flags: tuple) -> None:
    failing = {name for name, on in zip(PRINTED_ORDER, flags) if on}
    action, engines = failing_case(failing)
    for gate, order in ((autonomy_gate, PRINTED_ORDER), (autonomy_gate_reject_first, REJECT_FIRST_ORDER)):
        first = next((name for name in order if name in failing), None)
        outcome = gate(AGENT, action, STATE, **engines)
        expected = OUTCOME[first] if first else ("allow", "within the autonomy budget")
        assert (outcome.status, outcome.reason) == expected


def test_permission_and_capital_breached_together() -> None:
    action = trade("MSFT", 300_000, account="acct-desk-02")
    printed = autonomy_gate(AGENT, action, STATE, **ENGINES)
    reordered = autonomy_gate_reject_first(AGENT, action, STATE, **ENGINES)
    assert (printed.status, printed.reason) == ("escalate", "capital budget exceeded")
    assert (reordered.status, reordered.reason) == ("reject", "permission denied")


def test_second_enforcement_uses_current_state() -> None:
    restricted = STATE.policy.model_copy(update={"restricted_list": ["GME", "AMC", "NVDA"]})
    later = STATE.model_copy(update={"policy": restricted})
    action = trade("NVDA", 100_000)
    for gate in (autonomy_gate, autonomy_gate_reject_first, autonomy_gate_hardened):
        assert gate(AGENT, action, STATE, **ENGINES).status == "allow"
        assert gate(AGENT, action, later, **ENGINES).status == "reject"
    assert policy_version(STATE.policy) != policy_version(restricted)


def test_a_shield_escalation_is_not_within_limits_for_any_gate() -> None:
    pm_override = STATE.model_copy(update={"policy": core_policy().model_copy(update={"loss_limit": 150_000.0})})
    engines = ENGINES | {"permission_engine": PermissionTable({("agent-07", "submit_order", "acct-desk-01")}),
                         "risk_engine": RiskEngine(25_000, seed=7)}
    roomy = AGENT.model_copy(update={"max_capital_at_risk": 1_000_000.0})
    for gate in (autonomy_gate, autonomy_gate_reject_first):
        assert gate(roomy, trade("TSLA", 800_000), pm_override, **engines).reason == "risk limit violation"
    hardened = autonomy_gate_hardened(roomy, trade("TSLA", 800_000), pm_override, **engines)
    assert hardened.status == "reject" and hardened.reason.startswith("risk limit violation: CVaR 95%")


def test_fail_closed_only_in_the_hardened_variant() -> None:
    action = trade("JPM", 50_000)
    timing_out = ENGINES | {"permission_engine": TimingOutPermissions()}
    for gate in (autonomy_gate, autonomy_gate_reject_first):
        with pytest.raises(TimeoutError):
            gate(AGENT, action, STATE, **timing_out)
    assert "TimeoutError" in autonomy_gate_hardened(AGENT, action, STATE, **timing_out).reason
    crashed = autonomy_gate_hardened(AGENT, action, STATE, **(ENGINES | {"risk_engine": ExplodingRisk()}))
    assert (crashed.status, crashed.reason.split(":")[0]) == ("reject", "gate failed closed on RuntimeError")
    records_down = ENGINES | {"records_policy": RecordsService(False)}
    assert autonomy_gate_hardened(AGENT, action, STATE, **records_down).status == "reject"
    with pytest.raises(ValidationError):
        trade("JPM", float("nan"))


def test_deterministic() -> None:
    first = [run_gates(a, s, e) for _, a, s, e in demo_cases()]
    assert first == [run_gates(a, s, e) for _, a, s, e in demo_cases()]
    assert [r["printed"].split(":")[0] for r in first] == ["allow", "reject", "escalate", "reject", "escalate",
                                                           "reject", "raises TimeoutError"]
