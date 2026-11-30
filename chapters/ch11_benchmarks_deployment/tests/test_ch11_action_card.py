"""Tests for ex10: action cards bind to the running controls, and any drift or error blocks deployment."""
from __future__ import annotations

import importlib
from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

import agentic_spine
from agentic_spine import ActionType, core_policy
from chapters.ch11_benchmarks_deployment import ex10_action_card as ex
from experiments.execution_spine import policy_version


@pytest.fixture(scope="module")
def evidence() -> ex.Evidence:
    return ex.gather_evidence()


def test_evidence_reflects_the_running_system(evidence):
    assert set(evidence.rules_on_allow) == set(ex.BOUND_CARD.shield_rules)
    assert evidence.replay_status == "allow" and evidence.desk_limit == 1_000_000.0
    assert evidence.orbit_p_lower == pytest.approx(0.111, abs=5e-4)
    assert set(ex.BOUND_CARD.audit_packet_files) == set(evidence.packet_files)
    assert evidence.policy_version == policy_version(core_policy()) and evidence.action_types_seen == ["execute_trade"]
    assert evidence.replay_procedure == "ex05_replay_packet.validate_packet"


def test_bound_card_is_allowed_and_drifted_card_is_rejected(evidence):
    verdict, findings = ex.bind(ex.BOUND_CARD, evidence)
    assert verdict == "allow" and set(findings.values()) == {"ok"}
    verdict, findings = ex.bind(ex.DRIFTED_CARD, evidence)
    failed = {name for name, f in findings.items() if f != "ok"}
    assert verdict == "reject"
    assert failed == {"review is within its cadence", "forbidden actions are enforced",
                      "shield never exceeds the card's authority", "shield specification matches the running shield",
                      "robustness claim survives the orbit test", "validation is independent of the owner"}


@pytest.mark.parametrize("update,check", [
    ({"policy_version": "Core teaching policy@00000000"}, "live policy is the pinned version"),
    ({"action_classes": [ActionType.REBALANCE_PORTFOLIO]}, "every proposed action is a declared class"),
    ({"last_reviewed": date(2026, 1, 1)}, "review is within its cadence"),
    ({"replay_procedure": "ex99.other_validator"}, "replay procedure is the one that ran and it verified"),
    ({"forbidden_symbols": ["GME", "AMC", "XYZ"]}, "forbidden actions are enforced"),
    ({"authority_limit": 250_000.0}, "shield never exceeds the card's authority"),
    ({"shield_rules": ["RESTRICTED_LIST_CHECK"]}, "shield specification matches the running shield"),
    ({"robustness_eps_crit": 0.01}, "robustness claim survives the orbit test"),
    ({"independent_validator": "desk-01"}, "validation is independent of the owner"),
    ({"audit_packet_files": [*ex.BOUND_CARD.audit_packet_files, "latency_trace.csv"]}, "audit packet is complete"),
])
def test_each_drift_is_caught_by_its_own_check(evidence, update, check):
    verdict, findings = ex.bind(ex.BOUND_CARD.model_copy(update=update), evidence)
    assert verdict == "reject"
    assert [name for name, f in findings.items() if f != "ok"] == [check]


def test_any_change_to_the_live_policy_is_a_no_go(evidence):
    looser = core_policy().model_copy(update={"max_symbol_weight": 0.60, "max_cvar_95": 150_000.0})
    verdict, findings = ex.bind(ex.BOUND_CARD, evidence.model_copy(update={"policy_version": policy_version(looser)}))
    assert verdict == "reject"
    assert [name for name, f in findings.items() if f != "ok"] == ["live policy is the pinned version"]


def test_failed_replay_and_check_errors_fail_closed(evidence, monkeypatch):
    verdict, findings = ex.bind(ex.BOUND_CARD, evidence.model_copy(update={"replay_status": "escalate"}))
    assert verdict == "reject"
    assert findings["replay procedure is the one that ran and it verified"] == "replay validator returned escalate"

    def broken(card, ev):
        raise KeyError("policy store unavailable")

    monkeypatch.setitem(ex.CHECKS, "audit packet is complete", broken)
    verdict, findings = ex.bind(ex.BOUND_CARD, evidence)
    assert verdict == "reject" and findings["audit packet is complete"].startswith("check failed closed on KeyError")


def test_cards_take_opaque_ids_only():
    with pytest.raises(ValidationError):
        ex.ActionCard(**{**ex.BOUND_CARD.model_dump(), "fallback_owner": "Head of Desk"})


def test_binding_is_deterministic(evidence):
    table, verdicts = ex.binding_table(evidence)
    again, verdicts_again = ex.binding_table(ex.gather_evidence())
    pd.testing.assert_frame_equal(table, again)
    assert verdicts == verdicts_again == {"card-exec01": "allow", "card-exec02": "reject"}


def test_the_pin_is_the_version_recorded_in_the_committed_audit_log():
    audit = Path(ex.__file__).parent.parent.parent / "data" / "execution_spine_audit_log.csv"
    assert pd.read_csv(audit)["policy_version"].unique().tolist() == [ex.BOUND_CARD.policy_version]


def test_a_policy_loosened_before_import_is_still_a_no_go():
    original = agentic_spine.core_policy
    looser = original().model_copy(update={"max_symbol_weight": 0.60})
    agentic_spine.core_policy = lambda: looser
    try:
        module = importlib.reload(ex)
        verdict, findings = module.bind(module.BOUND_CARD, module.gather_evidence())
    finally:
        agentic_spine.core_policy = original
        importlib.reload(ex)
    assert verdict == "reject" and findings["live policy is the pinned version"] != "ok"
