"""Tests for ex08: graduated autonomy, HITL signals and expiry, checkpoints and forks, storage, state isolation."""
from __future__ import annotations

from datetime import timedelta

import pytest
from pydantic import ValidationError

from chapters.ch08_tool_use import ex08_long_running_hitl as ex08
from chapters.ch08_tool_use._tenant_store import TenantStore
from chapters.ch08_tool_use.ex08_long_running_hitl import (
    THETA,
    MockAgentLLM,
    Signal,
    route,
    run_agent,
    run_demo,
    storage_bytes,
)


def test_graduated_autonomy_routing() -> None:
    assert THETA["advisory"] == 1.0 and 0 < THETA["supervised"] < 1 and THETA["autonomous"] == 0.0
    assert all(route("advisory", risk, 1.0) == "pause" for risk in range(4))
    assert route("supervised", 1, 0.80) == "act" and route("supervised", 1, 0.79) == "pause"
    assert route("supervised", 2, 0.99) == "pause"
    assert route("autonomous", 2, 0.0) == "act" and route("autonomous", 3, 1.0) == "pause"


def test_supervised_run_decisions() -> None:
    decisions = [k["S"]["decisions"][-1] for k in run_agent("supervised")]
    assert decisions == [
        "t=0 R1 conf=0.92: act -> shield allow",
        "t=1 R2 conf=0.85: approved -> shield allow",
        "t=2 R1 conf=0.60: approved, stale: re-sensed -> shield allow",
        "t=3 R3 conf=0.95: modified, stale: re-sensed -> shield reject",
        "t=4 R3 conf=0.90: expired: no approval",
        "t=5 R2 conf=0.88: vetoed",
        "t=6 R0 conf=0.99: report",
    ]


def test_only_shield_allowed_actions_change_positions() -> None:
    for kappa in run_agent("autonomous", n_days=35):
        assert bool(kappa["P"]) == kappa["S"]["decisions"][-1].endswith("shield allow")


def _aapl_weight(kappa: dict) -> float:
    return kappa["S"]["positions"]["AAPL"] / 2_500_000.0


def test_resensing_changes_the_verdict_and_keeps_the_book_in_limits() -> None:
    kappas = run_agent("supervised")
    assert kappas[3]["P"] == [] and kappas[3]["S"]["fills"] == ["3:0"]
    assert all(_aapl_weight(k) <= 0.45 for k in kappas)


def test_without_staleness_handling_the_stale_verdict_breaches(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ex08, "MAX_STALENESS", timedelta(days=365))
    kappas = run_agent("supervised")
    assert kappas[3]["S"]["decisions"][-1] == "t=3 R3 conf=0.95: modified -> shield allow"
    assert _aapl_weight(kappas[3]) > 0.45


def test_modified_order_is_the_one_executed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ex08, "EXTERNAL_FILLS", {})
    assert run_agent("supervised")[3]["P"] == [{"symbol": "AAPL", "signed_notional": 200_000.0}]


def test_invalid_modifications_are_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValidationError):
        Signal(kind="modify", after_hours=1.0, notional=-200_000.0)
    with pytest.raises(ValidationError):
        Signal(kind="modify", after_hours=1.0)
    days = list(ex08.DAYS)
    days[3] = (days[3][0], days[3][1], Signal.model_construct(kind="modify", after_hours=1.0, notional=-200_000.0))
    monkeypatch.setattr(ex08, "DAYS", days)
    kappa = run_agent("supervised")[3]
    assert kappa["P"] == [] and kappa["S"]["decisions"][-1].endswith("reject: invalid modification")


def test_unknown_phase_fails_closed() -> None:
    kappas = run_agent("fully-trusted")
    assert all(k["P"] == [] for k in kappas)
    assert all(k["S"]["decisions"][-1].endswith(("reject: unknown phase", "report")) for k in kappas)


def test_checkpoints_chain_and_fork_without_rewriting_history() -> None:
    original = run_agent("supervised")
    assert set(original[0]) == {"S", "M", "P", "t", "id"}
    assert [k["M"]["parent"] for k in original[1:]] == [k["id"] for k in original[:-1]]
    fork = run_agent("supervised", llm=MockAgentLLM({2: 0.90}), start=original[1])
    assert fork[0]["M"]["parent"] == original[1]["id"] and fork[0]["t"] == 2
    assert fork[0]["S"]["decisions"][-1] == "t=2 R1 conf=0.90: act -> shield allow"
    assert run_agent("supervised") == original


def test_incremental_checkpoints_grow_linearly_and_full_ones_faster() -> None:
    (full_7, delta_7), (full_70, delta_70) = storage_bytes(run_agent("supervised", 7)), storage_bytes(
        run_agent("supervised", 70))
    assert delta_7 < full_7 and delta_70 < full_70
    assert 8 < delta_70 / delta_7 < 11
    assert full_70 / full_7 > 20


def test_state_isolation() -> None:
    demo = run_demo()
    assert demo["isolation"] == {"desk-02 reads desk-01": "refused (PermissionError)",
                                 "desk-02 signals desk-01": "refused (PermissionError)",
                                 "desk-01 reads its own": "allowed"}
    assert demo["keys_distinct"]
    store = TenantStore()
    store.put("desk-01", "desk-01", {"positions": {"TLT": 1.0}})
    blob, tag = store.at_rest["desk-01"]
    store.at_rest["desk-01"] = (blob.replace(b"TLT", b"GME"), tag)
    with pytest.raises(ValueError):
        store.get("desk-01", "desk-01")


def test_demo_is_deterministic() -> None:
    assert run_demo() == run_demo()
