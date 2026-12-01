"""Tests for ex05: the control-file skeleton as printed, the pre-shield gate, the OP13 extension and review cadence."""
from __future__ import annotations

import json
from datetime import timedelta
from typing import get_args

import pytest
from pydantic import ValidationError

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from experiments.execution_spine import build_packet
from chapters.appA_technical_appendices.control_file import (
    CONTROL_FILE, Action, AgentControlFile, AgentControlFileWithFallback, SubstrateAllocation, System, amended,
    load_control_file)
from chapters.appA_technical_appendices import ex05_agent_control_file as ex05
from chapters.appA_technical_appendices.ex05_agent_control_file import (
    Session, govern, material_changes, review_problems)

PRINTED = {
    "system": ["name", "version", "environment"],
    "owners": ["business", "technical", "model_risk", "compliance"],
    "intended_use": ["description", "users", "prohibited_uses"],
    "action_ontology": ["actions"],
    "autonomy_budget": ["max_steps", "max_notional", "max_time_horizon", "human_approval_required_for"],
    "substrate_allocation": ["deterministic_core", "classical_models", "llm_boundary_roles", "human_judgment"],
    "tools": ["registry_ref", "sandbox_profile", "egress_policy"],
    "shields": ["rule_set_version", "escalation_policy"],
    "validation": ["benchmark_recovery", "red_team_report", "shadow_mode_report"],
    "audit": ["log_schema_version", "replay_procedure", "retention_period"],
    "change_management": ["material_change_triggers", "rollback_plan"],
    "signoff": ["approvals", "residual_risk_acceptance"],
}


@pytest.fixture(scope="module")
def setting():
    policy = core_policy()
    return load_control_file(), policy, make_base_portfolio(), DistributionalRiskShield(policy, n_simulations=5_000)


def route(setting, control, case_index=0, raw=None, session=Session()):
    _, policy, book, shield = setting
    return govern(raw or build_packet()[case_index].raw, lambda: control, policy, book, shield, session)


def test_json_file_and_models_follow_the_printed_listing():
    document = json.loads(CONTROL_FILE.read_text())
    assert list(document) == ["agent_control_file"]
    body = document["agent_control_file"]
    assert list(body) == list(PRINTED) == list(AgentControlFile.model_fields)
    for section, keys in PRINTED.items():
        assert list(body[section]) == keys
        assert list(AgentControlFile.model_fields[section].annotation.model_fields) == keys
    assert all(list(a) == ["name", "reversibility", "risk_class", "final_authority"]
               for a in body["action_ontology"]["actions"])


def test_enumerations_are_the_printed_ones():
    assert get_args(System.model_fields["environment"].annotation) == ("dev", "shadow", "limited-production", "production")
    assert get_args(Action.model_fields["reversibility"].annotation) == ("reversible", "externally-visible", "irreversible")
    assert get_args(Action.model_fields["risk_class"].annotation) == ("R0", "R1", "R2", "R3", "R4")
    assert get_args(Action.model_fields["final_authority"].annotation) == ("human", "deterministic-core", "agent-with-shield")
    roles = get_args(get_args(SubstrateAllocation.model_fields["llm_boundary_roles"].annotation)[0])
    assert roles == ("extract", "draft", "summarize", "classify", "propose")


def test_spine_packet_routes_and_a_budget_narrower_than_the_desk_limit(setting):
    control = setting[0]
    outcomes = [route(setting, control, i) for i in range(8)]
    assert [o.route for o in outcomes] == ["allow", "reject", "allow", "allow", "reject", "reject", "reject", "reject"]
    tlt = outcomes[1]
    assert (tlt.gate, tlt.shield) == ("reject", "allow")
    assert "autonomy budget" in tlt.reasons[0]


def test_shield_still_decides_when_the_gate_allows(setting):
    control = amended(setting[0], "autonomy_budget", max_notional=None)
    restricted = route(setting, control, 5)
    assert (restricted.gate, restricted.shield, restricted.route) == ("allow", "reject", "reject")


def test_graduated_autonomy_by_environment(setting):
    control = setting[0]
    routes = [route(setting, amended(control, "system", environment=env)).route
              for env in ("dev", "shadow", "limited-production", "production")]
    assert routes == ["reject", "reject", "escalate", "allow"]


def test_human_authority_and_listed_risk_class_escalate(setting):
    raw = {**build_packet()[0].raw, "action_type": "rebalance_portfolio"}
    outcome = route(setting, setting[0], raw=raw)
    assert outcome.route == "escalate" and outcome.reasons == ["rebalance_portfolio requires human approval"]


def test_exhausted_budget_rejects(setting):
    control = setting[0]
    assert route(setting, control, session=Session(steps_taken=20)).route == "reject"
    assert route(setting, control, session=Session(elapsed=timedelta(hours=6))).route == "reject"


@pytest.mark.parametrize("section, changes, reason", [
    ("signoff", {"approvals": []}, "no dated approval from the business owner"),
    ("signoff", {"approvals": ["business/yesterday", "technical/2026-01-28", "model_risk/2026-01-29",
                               "compliance/2026-01-30"]}, "no dated approval from the business owner"),
    ("signoff", {"residual_risk_acceptance": ""}, "no residual-risk acceptance memo"),
    ("signoff", {"residual_risk_acceptance": "   "}, "no residual-risk acceptance memo"),
    ("signoff", {"residual_risk_acceptance": "ㅤ⠀​"}, "no residual-risk acceptance memo"),
    ("shields", {"rule_set_version": "Core teaching policy@00000000"}, "control file pins shield"),
])
def test_unsigned_or_mismatched_control_file_fails_closed(setting, section, changes, reason):
    outcome = route(setting, amended(setting[0], section, **changes))
    assert outcome.route == "reject" and any(reason in r for r in outcome.reasons)


@pytest.mark.parametrize("day", ["20260128", "2026-W05-3", "2026-028", "2026-01-28T09:00"])
def test_an_approval_is_dated_only_by_yyyy_mm_dd_on_every_python(setting, day):
    # date.fromisoformat accepts all four on Python 3.11+ and none on 3.9; the sign-off must not depend on that.
    approvals = [f"business/{day}", "technical/2026-01-28", "model_risk/2026-01-29", "compliance/2026-01-30"]
    control = amended(setting[0], "signoff", approvals=approvals)
    assert ex05.signoff_problems(control) == ["no dated approval from the business owner"]
    assert "business" not in ex05._approval_dates(control)


def test_unusable_control_file_fails_closed_with_the_exception_type(setting, tmp_path):
    _, policy, book, shield = setting
    document = json.loads(CONTROL_FILE.read_text())
    document["agent_control_file"]["system"]["model_identifier"] = "model-x"  # not a printed key
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(document))
    raw = build_packet()[0].raw
    loaders = {"ValidationError": lambda: load_control_file(bad),
               "FileNotFoundError": lambda: load_control_file(tmp_path / "none.json"),
               "TypeError": lambda: json.loads(CONTROL_FILE.read_text())}  # a loader returning a plain dict
    for error, load in loaders.items():
        outcome = govern(raw, load, policy, book, shield)
        assert outcome.route == "reject" and outcome.reasons == [f"control file unusable: {error}"]
        assert (outcome.gate, outcome.shield, outcome.default_action) == (None, None, None)


def test_a_gate_that_errors_fails_closed(setting, monkeypatch):
    def broken(control):
        raise RuntimeError("signature service unavailable")
    monkeypatch.setattr(ex05, "signoff_problems", broken)
    outcome = route(setting, setting[0])
    assert (outcome.route, outcome.gate) == ("reject", "reject")
    assert outcome.reasons[0] == "control-file gate failed closed: RuntimeError"


def test_action_ontology_gate(setting):
    control = setting[0]
    actions = [a.model_dump() for a in control.action_ontology.actions]
    without_trade = amended(control, "action_ontology", actions=[a for a in actions if a["name"] != "execute_trade"])
    core_only = amended(control, "action_ontology", actions=[
        {**a, "final_authority": "deterministic-core"} if a["name"] == "execute_trade" else a for a in actions])
    for variant in (without_trade, core_only):
        outcome = route(setting, variant)
        assert outcome.route == "reject" and outcome.reasons[0] == "execute_trade is not an action this agent may propose"


def test_default_action_comes_from_the_file_never_from_the_proposal(setting):
    control = setting[0]
    with_fallback = AgentControlFileWithFallback.model_validate(
        {**control.model_dump(), "fallback": {"default_action": "hold"}})
    assert route(setting, control, 5).default_action is None
    assert route(setting, with_fallback, 5).default_action == "hold"
    limited = amended(with_fallback, "system", environment="limited-production")
    assert (route(setting, with_fallback).route, route(setting, with_fallback).default_action) == ("allow", None)
    assert (route(setting, limited).route, route(setting, limited).default_action) == ("escalate", None)
    smuggled = {**build_packet()[0].raw, "fallback": "buy everything"}
    assert route(setting, with_fallback, raw=smuggled).default_action == "hold"
    with pytest.raises(ValidationError):
        AgentControlFileWithFallback.model_validate(
            {**control.model_dump(), "fallback": {"default_action": "execute_trade"}})
    flatten = {"name": "flatten", "reversibility": "irreversible", "risk_class": "R2", "final_authority": "deterministic-core"}
    data = control.model_dump()
    data["action_ontology"]["actions"].append(flatten)
    with pytest.raises(ValidationError):  # deterministic but irreversible: not a safe default
        AgentControlFileWithFallback.model_validate({**data, "fallback": {"default_action": "flatten"}})


def test_stored_fallback_extension_loads_only_with_its_own_model(setting, tmp_path):
    document = json.loads(CONTROL_FILE.read_text())
    document["agent_control_file"]["fallback"] = {"default_action": "hold"}
    stored = tmp_path / "with_fallback.json"
    stored.write_text(json.dumps(document))
    assert load_control_file(stored, AgentControlFileWithFallback).fallback.default_action == "hold"
    with pytest.raises(ValidationError):
        load_control_file(stored)  # the printed skeleton has no fallback key


def test_review_cadence_triggers(setting):
    control = setting[0]
    assert material_changes(control, amended(control, "autonomy_budget", max_notional=50_000.0)) == []
    expanded = amended(control, "autonomy_budget", max_notional=500_000.0)
    assert material_changes(control, expanded) == ["expanded autonomy budget"]
    assert review_problems(control, expanded) == ["material change without a new version",
                                                  "material change without fresh sign-off"]
    reissued = amended(amended(expanded, "system", version="exec-agent-2026.02.15"), "signoff",
                       approvals=["business/2026-02-14", "technical/2026-02-14", "model_risk/2026-02-15",
                                  "compliance/2026-02-15"])
    assert review_problems(control, reissued) == []
    stale = ["material change without fresh sign-off"]
    memo_only = amended(amended(expanded, "system", version="exec-agent-2026.02.15"), "signoff",
                        residual_risk_acceptance="rra-memo-12")
    assert review_problems(control, memo_only) == stale
    back_dated = amended(memo_only, "signoff", approvals=["business/2020-01-01", "technical/2020-01-01",
                                                          "model_risk/2020-01-01", "compliance/2020-01-01"])
    assert review_problems(control, back_dated) == stale
    partial = amended(memo_only, "signoff", approvals=["business/2026-02-14", "technical/2026-02-14",
                                                       "model_risk/2026-02-15", "compliance/2026-01-30"])
    assert review_problems(control, partial) == stale
    new_release = amended(control, "system", version="exec-agent-2026.03.01")
    assert material_changes(control, new_release) == ["new release identifier"]
    assert review_problems(control, new_release) == ["material change without fresh sign-off"]
    promoted = amended(amended(control, "system", environment="shadow"), "system", environment="production")
    assert material_changes(amended(control, "system", environment="shadow"), promoted) == ["widened permissions"]
    assert material_changes(control, amended(control, "shields", rule_set_version="v2")) == ["changed shield predicate"]


def test_deterministic(setting):
    assert [route(setting, setting[0], i) for i in range(8)] == [route(setting, setting[0], i) for i in range(8)]
