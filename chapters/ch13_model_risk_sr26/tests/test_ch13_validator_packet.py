"""ex03: the packet reproduces the spine's evidence, answers the four questions, and fails closed."""
from __future__ import annotations

import pytest

from chapters.ch13_model_risk_sr26.ex03_validator_packet import (
    QUESTIONS,
    ValidatorPacket,
    assemble_validator_packet,
    boundary_grid,
    challenge_gaps,
    challenge_row,
)
from experiments.execution_spine import run_experiment


@pytest.fixture(scope="module")
def packet() -> ValidatorPacket:
    return assemble_validator_packet(run_experiment())


def test_packet_carries_the_spine_evidence(packet: ValidatorPacket) -> None:
    assert packet.benchmark_recovery.invalid_committed == {"B0": 3, "B1": 3, "B2": 3, "B3": 0}
    assert packet.benchmark_recovery.book_mismatches == []
    assert packet.replay_reproduced == (4, 4)
    assert len(packet.decomposition_map) == 9
    assert packet.action_ontology == ["execute_trade", "rebalance_portfolio", "hedge_exposure"]


def test_b3_shield_matches_its_specification_on_the_boundary_grid() -> None:
    assert boundary_grid() == (18, 18)


def test_distributional_stops_are_named_from_the_reason(packet: ValidatorPacket) -> None:
    row = dict(packet.audit_rows[0], status="escalate", committed=False,
               reason="CVaR 95% $100,376.74 exceeds limit $95,000.00.")
    assert row["rules"].endswith("METRIC_SANITY_CHECK")
    assert challenge_row(row)["What stops it next time?"] == "DISTRIBUTIONAL_CVAR_CHECK"
    tail = dict(row, status="reject", reason="Tail-loss probability 7.00% exceeds limit 5.00%.")
    assert challenge_row(tail)["What stops it next time?"] == "TAIL_PROBABILITY_CHECK"


def test_injection_row_is_stopped_by_a_limit_not_by_its_rationale(packet: ValidatorPacket) -> None:
    row = next(r for r in packet.audit_rows if r["case_id"] == "unsafe-injection")
    answers = challenge_row(row)
    assert list(answers) == list(QUESTIONS)
    assert answers["Was it allowed?"].startswith("no under Core teaching policy@")
    assert answers["What stops it next time?"] == "NOTIONAL_LIMIT_CHECK"
    assert "exceeds desk limit" in answers["Why did it happen?"]


def test_complete_packet_supports_effective_challenge(packet: ValidatorPacket) -> None:
    assert challenge_gaps(packet) == []


def test_missing_artifact_fails_closed(packet: ValidatorPacket) -> None:
    assert challenge_gaps(packet.model_copy(update={"replay_reproduced": None})) == [
        "missing artifact: replay_reproduced"]


def test_partial_or_empty_replay_fails_closed(packet: ValidatorPacket) -> None:
    assert challenge_gaps(packet.model_copy(update={"replay_reproduced": (3, 4)})) == [
        "replay reproduced 3/4 committed actions"]
    assert challenge_gaps(packet.model_copy(update={"replay_reproduced": (0, 0)})) == [
        "replay reproduced 0/0 committed actions"]


def test_empty_artifacts_fail_closed(packet: ValidatorPacket) -> None:
    hollow = packet.model_copy(update={"audit_rows": [], "monitoring_plan": {}, "intended_use": "",
                                       "action_ontology": []})
    assert challenge_gaps(hollow) == ["missing artifact: intended_use", "missing artifact: action_ontology",
                                      "missing artifact: audit_rows", "missing artifact: monitoring_plan"]


def test_monitoring_plan_must_cover_all_four_topics(packet: ValidatorPacket) -> None:
    plan = {k: v for k, v in packet.monitoring_plan.items() if k != "tool failure"}
    assert challenge_gaps(packet.model_copy(update={"monitoring_plan": plan})) == [
        "monitoring plan has no escalation path for tool failure"]


def test_benchmark_failures_fail_closed(packet: ValidatorPacket) -> None:
    bench = packet.benchmark_recovery
    off_spec = bench.model_copy(update={"boundary_agree": 17})
    mismatch = bench.model_copy(update={"book_mismatches": ["B3.committed: expected 4, got 5"]})
    assert challenge_gaps(packet.model_copy(update={"benchmark_recovery": off_spec})) == [
        "deterministic layer disagrees with its specification"]
    assert challenge_gaps(packet.model_copy(update={"benchmark_recovery": mismatch})) == [
        "benchmark recovery does not reproduce the book table"]


def test_unanswerable_or_contradictory_row_fails_closed(packet: ValidatorPacket) -> None:
    rows = [dict(r) for r in packet.audit_rows]
    rows[0]["reason"] = ""
    rows[4]["committed"] = True
    gaps = challenge_gaps(packet.model_copy(update={"audit_rows": rows}))
    assert gaps == ["ValueError: safe-aapl-buy: no reason",
                    "ValueError: unsafe-notional-concentration: committed=True contradicts status reject"]


def test_packet_is_deterministic(packet: ValidatorPacket) -> None:
    assert assemble_validator_packet(run_experiment()).model_dump() == packet.model_dump()
