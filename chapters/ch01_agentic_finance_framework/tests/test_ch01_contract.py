"""Pins the minimal production contract to the printed listing and its strict variants to fail closed."""
from __future__ import annotations

from typing import Any, Literal, Optional

import pytest
from pydantic import ValidationError
from pydantic_core import PydanticUndefined

from chapters.ch01_agentic_finance_framework import contract as c

EVIDENCE = dict(source_id="pol-001", source_type="policy", timestamp_utc="2026-11-30T09:00:00Z",
                version="v3", hash="0" * 64, permission_scope="advisory")


def test_fields_in_printed_order():
    assert [e.value for e in c.ActionType] == [
        "extract", "recommend", "execute_trade", "route_order", "open_case", "escalate", "reject"]
    assert {m.__name__: list(m.model_fields) for m in (
        c.EvidenceRef, c.BeliefState, c.ProposedAction, c.RiskMetrics,
        c.ShieldDecision, c.ExecutionResult, c.AgentContract)} == {
        "EvidenceRef": ["source_id", "source_type", "timestamp_utc", "version", "hash", "permission_scope"],
        "BeliefState": ["case_id", "as_of_utc", "retrieved_evidence", "normalized_facts", "missing_fields",
                        "contradictions", "uncertainty", "active_policy_versions"],
        "ProposedAction": ["action_type", "payload", "intended_side_effect", "rationale", "evidence",
                           "confidence", "idempotency_key"],
        "RiskMetrics": ["var_95", "cvar_95", "tail_probability", "concentration_after",
                        "liquidity_cost_estimate", "stress_loss"],
        "ShieldDecision": ["status", "reason", "checked_rules", "validator_versions", "risk_metrics",
                           "rewritten_payload"],
        "ExecutionResult": ["executed", "execution_adapter", "external_reference", "post_state_hash", "error"],
        "AgentContract": ["belief", "proposal", "shield_decision", "execution_result", "memory_update",
                          "objective_trace"],
    }


REQ = PydanticUndefined
# The listing, field by field: (annotation, default). REQ marks a required field.
LISTING = {
    c.EvidenceRef: {"source_id": (str, REQ), "source_type": (Literal[
        "filing", "policy", "market_data", "audit_log", "client_record", "risk_report", "legal_agreement"], REQ),
        "timestamp_utc": (str, REQ), "version": (str, REQ), "hash": (str, REQ), "permission_scope": (str, REQ)},
    c.BeliefState: {"case_id": (str, REQ), "as_of_utc": (str, REQ), "retrieved_evidence": (list[c.EvidenceRef], REQ),
                    "normalized_facts": (dict[str, Any], REQ), "missing_fields": (list[str], REQ),
                    "contradictions": (list[str], REQ), "uncertainty": (dict[str, float], REQ),
                    "active_policy_versions": (dict[str, str], REQ)},
    c.ProposedAction: {"action_type": (c.ActionType, REQ), "payload": (dict[str, Any], REQ),
                       "intended_side_effect": (str, REQ), "rationale": (str, REQ),
                       "evidence": (list[c.EvidenceRef], REQ), "confidence": (float, REQ),
                       "idempotency_key": (str, REQ)},
    c.RiskMetrics: {"var_95": (Optional[float], None), "cvar_95": (Optional[float], None),
                    "tail_probability": (Optional[float], None), "concentration_after": (dict[str, float], {}),
                    "liquidity_cost_estimate": (Optional[float], None), "stress_loss": (dict[str, float], {})},
    c.ShieldDecision: {"status": (Literal["allow", "reject", "escalate", "rewrite"], REQ), "reason": (str, REQ),
                       "checked_rules": (list[str], REQ), "validator_versions": (dict[str, str], REQ),
                       "risk_metrics": (Optional[c.RiskMetrics], None),
                       "rewritten_payload": (Optional[dict[str, Any]], None)},
    c.ExecutionResult: {"executed": (bool, REQ), "execution_adapter": (str, REQ), "external_reference": (Optional[str], None),
                        "post_state_hash": (Optional[str], None), "error": (Optional[str], None)},
    c.AgentContract: {"belief": (c.BeliefState, REQ), "proposal": (c.ProposedAction, REQ),
                      "shield_decision": (c.ShieldDecision, REQ), "execution_result": (c.ExecutionResult, REQ),
                      "memory_update": (dict[str, Any], REQ), "objective_trace": (dict[str, Any], REQ)},
}
STRICT = {c.EvidenceRef: c.StrictEvidenceRef, c.BeliefState: c.StrictBeliefState, c.ProposedAction: c.StrictProposedAction,
          c.RiskMetrics: c.StrictRiskMetrics, c.ShieldDecision: c.StrictShieldDecision,
          c.ExecutionResult: c.StrictExecutionResult, c.AgentContract: c.StrictAgentContract}


@pytest.mark.parametrize("model", list(LISTING), ids=lambda m: m.__name__)
def test_annotations_and_defaults_as_printed(model):
    got = {name: (f.annotation, f.default) for name, f in model.model_fields.items()}
    assert got == LISTING[model]
    for name, (annotation, _) in LISTING[model].items():
        if getattr(annotation, "__origin__", None) is Literal:  # Literal equality ignores order; the listing's order counts
            assert model.model_fields[name].annotation.__args__ == annotation.__args__
    assert [type(m).__name__ for m in c.ProposedAction.model_fields["confidence"].metadata] == ["Ge", "Le"]


@pytest.mark.parametrize("printed", list(STRICT), ids=lambda m: m.__name__)
def test_every_strict_variant_keeps_the_printed_fields(printed):
    strict = STRICT[printed]
    assert issubclass(strict, printed) and list(strict.model_fields) == list(printed.model_fields)
    assert strict.model_config.get("extra") == "forbid" and printed.model_config.get("extra") is None


@pytest.mark.parametrize("change", [
    {"unapproved_field": "x"},
    {"timestamp_utc": "yesterday"},
    {"timestamp_utc": "2026-11-30T09:00:00"},
    {"timestamp_utc": "2026-11-30T10:00:00+01:00"},
    {"hash": "abc"},
])
def test_printed_listing_accepts_what_strict_rejects(change: dict):
    bad = {**EVIDENCE, **change}
    if "unapproved_field" not in change:
        assert c.EvidenceRef(**bad)
    else:
        assert "unapproved_field" not in c.EvidenceRef(**bad).model_dump()  # silently dropped
    with pytest.raises(ValidationError):
        c.StrictEvidenceRef(**bad)


@pytest.mark.parametrize("confidence", [float("nan"), -0.1, 1.5])
def test_confidence_bounds_as_printed(confidence: float):
    with pytest.raises(ValidationError):
        c.ProposedAction(action_type="recommend", payload={}, intended_side_effect="none", rationale="r",
                         evidence=[], confidence=confidence, idempotency_key="k")


def test_strict_proposal_needs_idempotency_key_and_finite_metrics():
    with pytest.raises(ValidationError):
        c.StrictProposedAction(action_type="recommend", payload={}, intended_side_effect="none", rationale="r",
                               evidence=[c.StrictEvidenceRef(**EVIDENCE)], confidence=0.5, idempotency_key="")
    with pytest.raises(ValidationError):
        c.StrictRiskMetrics(var_95=float("nan"))
    assert c.RiskMetrics(var_95=float("nan")).var_95 != c.RiskMetrics(var_95=float("nan")).var_95


def test_parse_utc_is_deterministic():
    assert c.parse_utc("2026-11-30T09:00:00Z") == c.parse_utc("2026-11-30T09:00:00+00:00")


@pytest.mark.parametrize("value", ["2026-11-30T09:00:00Z", "2026-11-30T09:00:00+00:00", "2026-11-30T09:00:00.123Z",
                                   "2026-11-30T09:00:00.123456+00:00"])
def test_utc_grammar_accepts(value: str):
    assert c.parse_utc(value).utcoffset().total_seconds() == 0


@pytest.mark.parametrize("value", ["20261130T090000Z", "2026-11-30T09:00:00.123456789Z", "2026-11-30T09:00:00.5Z",
                                   "2026-11-30 09:00:00Z", "2026-11-30T09:00:00+01:00", "2026-13-30T09:00:00Z"])
def test_utc_grammar_rejects_the_same_strings_on_every_python(value: str):
    with pytest.raises(ValueError):
        c.parse_utc(value)


def test_strict_metrics_ranges():
    for bad in ({"tail_probability": 7.0}, {"tail_probability": -0.1}, {"liquidity_cost_estimate": -1.0},
                {"var_95": 2.0, "cvar_95": 1.0}):
        with pytest.raises(ValidationError):
            c.StrictRiskMetrics(**bad)
    assert c.StrictRiskMetrics(var_95=-1.0, cvar_95=-0.5).var_95 == -1.0  # a loss quantile may be a gain


def test_idempotency_key_is_stripped_and_never_blank():
    base = dict(action_type="recommend", payload={}, intended_side_effect="none", rationale="r",
                evidence=[c.StrictEvidenceRef(**EVIDENCE)], confidence=0.5)
    assert c.StrictProposedAction(**base, idempotency_key="  k-1 ").idempotency_key == "k-1"
    with pytest.raises(ValidationError):
        c.StrictProposedAction(**base, idempotency_key="   ")
