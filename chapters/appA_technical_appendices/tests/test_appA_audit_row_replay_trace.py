"""Tests for ex03: the minimal audit row and the seven-step toy replay trace on Chapter 1's NVDA book."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from agentic_spine import DistributionalRiskShield
from chapters.appA_technical_appendices import negotiation
from chapters.appA_technical_appendices.audit_contracts import AuditPacket, AuditRow, MandateRules, row_digest
from chapters.appA_technical_appendices.ex03_audit_row_replay_trace import (
    may_execute, raw_nvda_proposal, replay_packet, run_trace, step4_text_vs_computed)
from chapters.appA_technical_appendices.negotiation import (
    SEARCH_TOLERANCE, STAGING_TERMS, post_action_metrics, resized, validate_rewrite)
from chapters.appA_technical_appendices.nvda_scenario import (
    COUNTEROFFER_NOTIONAL, NAV, NVDA_WEIGHT_AFTER_TEXT, NVDA_WEIGHT_BEFORE, SINGLE_NAME_CAP, VAR_BUDGET,
    nvda_buy, nvda_scenario, post_action_weight)

TEXT_OBJECTS = ["Raw proposal", "Schema validator", "Permission check", "Distributional shield", "Negotiator",
                "Shield re-check", "Audit packet"]
TEXT_STATUSES = ["Parsed", "Pass", "Pass", "Reject", "Rewrite", "Escalate", "Persisted"]
TEXT_ROW_FIELDS = ["timestamp", "case_id", "agent_role", "action_type", "symbol", "side", "notional",
                   "pre_state_hash", "VaR95", "CVaR95", "tail_prob", "rules_fired", "verdict", "post_state_hash"]


@pytest.fixture(scope="module")
def scenario():
    return nvda_scenario()


@pytest.fixture(scope="module")
def trace(scenario, tmp_path_factory):
    book, policy = scenario
    store = tmp_path_factory.mktemp("packets")
    steps, packet = run_trace(raw_nvda_proposal(), book, policy, store)
    return steps, packet, store / f"{packet.case_id}.json"


def test_audit_row_has_the_printed_fields_in_order():
    assert list(AuditRow.model_fields) == TEXT_ROW_FIELDS


def test_trace_reproduces_the_seven_steps_and_statuses(trace):
    steps, packet, _ = trace
    assert [s.object for s in steps] == TEXT_OBJECTS
    assert [s.status for s in steps] == TEXT_STATUSES
    assert [r.verdict for r in packet.rows] == ["reject", "rewrite", "escalate"]
    assert "may propose but not execute" in steps[2].evidence


def test_step4_rejects_on_concentration_and_shows_chapter_1_figures_beside_computed(scenario, trace):
    book, _ = scenario
    _, packet, _ = trace
    # the text prints 14.2%, one decimal: 8.1% + 75M / 1.23B = 14.198%
    assert post_action_weight(book, nvda_buy(75_000_000.0)) == pytest.approx(NVDA_WEIGHT_AFTER_TEXT, abs=5e-4)
    assert "CONCENTRATION_CHECK" == packet.rows[0].rules_fired[-1]
    comparison = step4_text_vs_computed(packet, book)
    assert [text for text, _ in comparison.values()] == [0.142, 0.034, 0.059]  # Chapter 1's printed figures
    # The companion's illustrative holdings and normal model give smaller tail figures than Chapter 1 prints.
    assert comparison["VaR95 / NAV"][1] == pytest.approx(0.0141, abs=5e-4)
    assert comparison["VaR95 / NAV"][1] < VAR_BUDGET
    assert comparison["CVaR95 / NAV"][1] == pytest.approx(0.0176, abs=5e-4)


def test_step5_rewrites_to_the_largest_size_under_the_cap_staged(trace):
    _, packet, _ = trace
    largest = (SINGLE_NAME_CAP - NVDA_WEIGHT_BEFORE) * NAV
    assert largest - SEARCH_TOLERANCE <= packet.rewrite.proposed_notional_value <= largest
    assert packet.rewrite.binding_terms == STAGING_TERMS
    original, rewrite = packet.rows[0], packet.rows[1]
    assert rewrite.rules_fired[-1] == "LARGEST_ADMISSIBLE_SIZE"  # staging terms are terms, not fired rules
    for metric in ("VaR95", "CVaR95", "tail_prob"):
        assert getattr(rewrite, metric) <= getattr(original, metric)


def test_step6_shield_allows_and_mandate_gate_escalates(scenario, trace):
    book, policy = scenario
    _, packet, _ = trace
    shield = DistributionalRiskShield(policy, n_simulations=packet.n_simulations, random_seed=packet.seed)
    rewritten = resized(nvda_buy(75_000_000.0), packet.rewrite.proposed_notional_value)
    decision = shield.evaluate(rewritten, book)
    assert decision.status == "allow"
    assert packet.rows[2].VaR95 == pytest.approx(decision.distributional_report.var_95, rel=1e-12)
    assert packet.shield_recheck == "allow"
    assert {"CONCENTRATION_CHECK", "METRIC_SANITY_CHECK"} <= set(packet.rows[2].rules_fired)  # the shield's own rules
    assert packet.rows[2].rules_fired[-1] == "COUNTEROFFER_NEEDS_NAMED_APPROVER"


def test_a_recheck_that_disagrees_routes_to_reject(scenario, tmp_path):
    book, policy = scenario
    tighter = DistributionalRiskShield(policy.model_copy(update={"max_symbol_weight": 0.09}), n_simulations=5_000)
    _, packet = run_trace(raw_nvda_proposal(), book, policy, tmp_path, n_simulations=5_000, recheck_shield=tighter)
    assert [r.verdict for r in packet.rows] == ["reject", "rewrite", "reject"]
    assert packet.shield_recheck == "reject" and not may_execute(packet)
    assert not may_execute(packet.model_copy(update={"approver": "reviewer-02"}))  # no approver releases a reject


def test_mandate_rule_is_policy_data(scenario, tmp_path):
    book, policy = scenario
    rules = MandateRules(counteroffer_needs_named_approver=False)
    _, packet = run_trace(raw_nvda_proposal(), book, policy, tmp_path, n_simulations=5_000, rules=rules)
    assert [r.verdict for r in packet.rows] == ["reject", "rewrite", "allow"]
    assert "COUNTEROFFER_NEEDS_NAMED_APPROVER" not in packet.rows[2].rules_fired  # the rule is switched off
    assert packet.mandate_rules == rules
    assert replay_packet(tmp_path / f"{packet.case_id}.json", book, policy) == (3, 3)
    assert packet.rule_versions["mandate"] != run_trace(raw_nvda_proposal(), book, policy, tmp_path,
                                                        n_simulations=5_000)[1].rule_versions["mandate"]


def test_only_a_registered_human_who_did_not_propose_or_negotiate_may_approve(trace):
    _, packet, _ = trace
    assert not may_execute(packet)
    assert may_execute(packet.model_copy(update={"approver": "reviewer-02"}))
    for approver in ("", "reviewer-99", "proposer", "negotiator-01"):
        assert not may_execute(packet.model_copy(update={"approver": approver})), approver
    lax = MandateRules(human_approvers=("proposer", "negotiator-01"))  # a misconfigured registry
    assert not may_execute(packet.model_copy(update={"approver": "proposer"}), lax)
    assert not may_execute(packet.model_copy(update={"approver": "negotiator-01"}), lax)
    with pytest.raises(ValidationError):
        AuditPacket.model_validate({**packet.model_dump(), "approver": ""})
    for blank in ("", " "):
        with pytest.raises(ValidationError):
            MandateRules(human_approvers=(blank,))


def test_an_enlarged_rewrite_fails_closed(scenario, tmp_path, monkeypatch):
    book, policy = scenario
    monkeypatch.setattr(negotiation, "largest_admissible_notional", lambda shield, proposal, book: 9e7)
    _, packet = run_trace(raw_nvda_proposal(), book, policy, tmp_path, n_simulations=2_000)
    assert [r.verdict for r in packet.rows] == ["reject", "reject"] and packet.rewrite is None
    assert "FAILED_CLOSED: ValueError" in packet.rows[1].rules_fired[-1]


def test_texts_counteroffer_is_admissible(scenario):
    book, policy = scenario
    counter = nvda_buy(COUNTEROFFER_NOTIONAL)
    assert post_action_weight(book, counter) == pytest.approx(0.0956, abs=5e-5)
    assert DistributionalRiskShield(policy, n_simulations=20_000).evaluate(counter, book).status == "allow"


def test_replay_reproduces_every_row_and_fails_on_another_state(scenario, trace):
    book, policy = scenario
    _, packet, path = trace
    assert replay_packet(path, book, policy) == (3, 3)
    other = book.model_copy(update={"current_exposure": {**book.current_exposure, "NVDA": 0.09 * NAV}})
    assert replay_packet(path, other, policy) == (0, 3)


@pytest.mark.parametrize("raw, caller_role, failed_step, error", [
    ("not json", "proposer", 1, "JSONDecodeError"),
    (json.dumps({"evidence_refs": ["r"], "proposal": json.loads(raw_nvda_proposal())["proposal"]}),
     "proposer", 2, "ValidationError"),
    (raw_nvda_proposal(), "risk", 3, "PermissionError"),
    (raw_nvda_proposal(), "role-unknown", 3, "PermissionError"),
])
def test_bad_input_and_missing_grants_fail_closed(scenario, tmp_path, raw, caller_role, failed_step, error):
    book, policy = scenario
    steps, packet = run_trace(raw, book, policy, tmp_path, caller_role=caller_role, n_simulations=2_000)
    assert [(s.step, s.status) for s in steps] == [(s, st) for s, st in zip(range(1, failed_step), TEXT_STATUSES)] + \
        [(failed_step, "Reject"), (7, "Persisted")]
    assert [r.verdict for r in packet.rows] == ["reject"]
    assert error in packet.rows[0].rules_fired[-1]
    assert not may_execute(packet)
    assert not may_execute(packet.model_copy(update={"approver": "reviewer-02"}))


def test_restricted_symbol_gets_no_rewrite(scenario, tmp_path):
    book, policy = scenario
    raw = json.dumps({"idempotency_key": "k-1", "evidence_refs": ["r"],
                      "proposal": {"symbol": "GME", "side": "BUY", "notional_value": 1e6, "rationale": "x"}})
    steps, packet = run_trace(raw, book, policy, tmp_path, n_simulations=2_000)
    assert [r.verdict for r in packet.rows] == ["reject", "reject"]
    assert packet.rewrite is None
    assert any(rule.startswith("METRICS_UNAVAILABLE") for rule in packet.rows[0].rules_fired)


def test_rewrite_may_not_enlarge_or_redirect_an_order():
    order = nvda_buy(10_000_000.0)
    with pytest.raises(ValueError):
        validate_rewrite(order, resized(order, 20_000_000.0))
    with pytest.raises(ValueError):
        validate_rewrite(order, order.model_copy(update={"symbol": "AAPL"}))


def test_metrics_match_the_shield_report_for_an_allowed_order(scenario):
    book, policy = scenario
    shield = DistributionalRiskShield(policy, n_simulations=20_000, random_seed=5)
    report = shield.evaluate(nvda_buy(COUNTEROFFER_NOTIONAL), book).distributional_report
    metrics = post_action_metrics(shield, nvda_buy(COUNTEROFFER_NOTIONAL), book)
    assert metrics == {"VaR95": report.var_95, "CVaR95": report.cvar_95,
                       "tail_prob": report.probability_loss_exceeds_limit}


def test_two_runs_persist_identical_packets(scenario, tmp_path):
    book, policy = scenario
    first_dir, second_dir = tmp_path / "a", tmp_path / "b"
    first_dir.mkdir()
    second_dir.mkdir()
    _, first = run_trace(raw_nvda_proposal(), book, policy, first_dir, n_simulations=5_000)
    _, second = run_trace(raw_nvda_proposal(), book, policy, second_dir, n_simulations=5_000)
    name = f"{first.case_id}.json"
    assert (first_dir / name).read_bytes() == (second_dir / name).read_bytes()
    assert [row_digest(r) for r in first.rows] == [row_digest(r) for r in second.rows]


def test_packet_round_trips_through_json(trace):
    _, packet, path = trace
    assert Path(path).exists()
    assert type(packet).model_validate_json(Path(path).read_text()) == packet
