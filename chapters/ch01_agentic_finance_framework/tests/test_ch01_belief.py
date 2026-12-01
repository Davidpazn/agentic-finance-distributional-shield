"""Pins belief formation: provenance-carrying facts, the four diagnostics and the escalation rule."""
from __future__ import annotations

from chapters.ch01_agentic_finance_framework.ex04_belief_evidence_graph import (
    EvidenceNode,
    Fact,
    SourceRecord,
    make_record,
    rho,
    wealth_case,
)


def test_shapes_follow_the_text():
    assert list(Fact.model_fields) == ["field", "value", "unit", "as_of_utc", "source_path", "confidence"]
    # attr(v) = (source id, type, owner, timestamp, version, permission, hash, retention policy)
    assert set(EvidenceNode.model_fields) == {"source_id", "source_type", "owner", "timestamp_utc", "version",
                                              "permission_scope", "hash", "retention_policy"}


def test_first_retrieval_escalates_on_action_relevant_gaps():
    r = rho(wealth_case())
    assert r.status == "escalate"
    assert r.blocking == ["tax_residence", "risk_profile"]
    assert r.ignored == ["report_colour"]
    assert r.stale_days == {"risk_profile": 776}
    assert r.belief.missing_fields == ["report_colour", "risk_profile", "tax_residence"]


def test_authority_hierarchy_overrides_the_crm():
    r = rho(wealth_case())
    assert r.belief.normalized_facts["client_classification"] == "retail"
    fact = next(z for z in r.facts if z.field == "client_classification")
    assert fact.source_path == ["cls-104"] and fact.confidence < 1.0
    assert ("crm-001", "cls-104", "contradiction") in r.edges


def test_answers_make_the_belief_sufficient():
    r = rho(wealth_case(after_information_request=True))
    assert r.status == "sufficient" and r.blocking == [] and r.ignored == ["report_colour"]
    assert r.belief.normalized_facts["tax_residence"] == "PT"
    assert next(z for z in r.facts if z.field == "risk_profile").source_path == ["suit-412"]
    assert all(z.source_path for z in r.facts)


def test_unpermitted_source_is_not_evidence():
    r = rho(wealth_case())
    assert "tax-221" not in {e.source_id for e in r.belief.retrieved_evidence}
    assert r.provenance_coverage["tax_residence"] is False


def test_tampered_record_is_excluded():
    records = wealth_case(after_information_request=True)
    ledger = next(i for i, rec in enumerate(records) if rec.node.source_id == "ledger-55")
    records[ledger] = SourceRecord(node=records[ledger].node, claims={"cash_balance": 9_999_999.0})
    r = rho(records)
    assert r.status == "escalate" and "cash_balance" in r.blocking
    assert any("ledger-55: hash does not match" in c for c in r.belief.contradictions)


def test_equal_authority_disagreement_escalates():
    extra = make_record("cls-105", "client_record", "client-classification-system", "2026-03-03T00:00:00Z",
                        "advisory", {"client_classification": "professional"})
    r = rho(wealth_case(after_information_request=True) + [extra])
    assert r.status == "escalate" and r.blocking == ["client_classification"]


def test_malformed_timestamp_fails_closed():
    records = wealth_case()
    bad_node = EvidenceNode.model_construct(**{**records[0].node.model_dump(), "timestamp_utc": "yesterday"})
    records[0] = SourceRecord.model_construct(node=bad_node, claims=records[0].claims)
    r = rho(records)
    assert r.status == "reject" and "ValueError" in r.reason and r.belief is None


def test_deterministic():
    assert rho(wealth_case()) == rho(wealth_case())


def test_source_dated_after_the_belief_is_a_gap():
    future = make_record("ledger-99", "client_record", "cash-ledger", "2027-06-01T00:00:00Z", "advisory",
                         {"cash_balance": 2_000_000.0})
    r = rho(wealth_case(after_information_request=True) + [future])
    assert r.status == "escalate" and r.blocking == ["cash_balance"]
    assert "cash_balance: dated after the belief's as-of time" in r.reason
