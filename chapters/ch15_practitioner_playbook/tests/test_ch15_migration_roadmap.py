"""Tests for ex01: the migration phase ladder, the decision matrix and the Phase 6 envelope."""
from __future__ import annotations

from collections import Counter

from agentic_spine import core_policy
from chapters.ch15_practitioner_playbook.ex01_migration_roadmap import (
    DEMO_EVIDENCE,
    MIGRATION_MATRIX,
    PHASES,
    MinimumViableGovernance,
    migration_queue,
    mvg_violations,
    nontrivial_autonomy_permitted,
    phase_reached,
    residual_role_violations,
    smallest_relevant_limit,
)

ALL_EVIDENCE = {key: True for phase in PHASES for key in phase.exit_criteria}
COMPLIANT = MinimumViableGovernance(horizon_steps=3, notional_cap=500.0, irreversible_requires_human=True,
                                    causal_logging=True, sunset_days=90, red_team_before_live_capital=True)


def test_matrix_reproduces_printed_rows() -> None:
    assert len(MIGRATION_MATRIX) == 8
    assert Counter(r.migrate for r in MIGRATION_MATRIX) == {"Yes": 4, "Maybe": 2, "Keep": 2}
    assert Counter(r.urgency for r in MIGRATION_MATRIX) == {"Critical": 2, "High": 2, "Medium": 2, "Low": 2}
    routing = next(r for r in MIGRATION_MATRIX if r.current_use == "Routing tickets to desks")
    expected = ("Yes", "Critical", "Rule engine + escalation")
    assert (routing.migrate, routing.urgency, routing.target_substrate) == expected


def test_migration_queue_puts_critical_rows_first() -> None:
    queue = [r.current_use for r in migration_queue(MIGRATION_MATRIX)]
    assert queue == ["Routing tickets to desks", "Approving exceptions",
                     "Extracting fields from emails", "Drafting client responses"]


def test_ladder_has_five_phases_and_autonomy_waits_for_phase_four() -> None:
    assert [p.number for p in PHASES] == [1, 2, 3, 4, 5]
    assert phase_reached(ALL_EVIDENCE) == 5
    assert phase_reached(DEMO_EVIDENCE) == 3
    assert not nontrivial_autonomy_permitted(DEMO_EVIDENCE)
    assert nontrivial_autonomy_permitted(DEMO_EVIDENCE | {"causal_logging": True})


def test_a_gap_in_an_earlier_phase_caps_the_ladder() -> None:
    assert phase_reached(ALL_EVIDENCE | {"error_objects": False}) == 1


def test_missing_evidence_fails_closed() -> None:
    assert phase_reached({}) == 0
    partial = dict(ALL_EVIDENCE)
    del partial["validators"]
    assert phase_reached(partial) == 3
    assert phase_reached(ALL_EVIDENCE | {"validators": "yes"}) == 3  # only a literal True counts as evidence


def test_residual_llm_role_is_bounded() -> None:
    assert residual_role_violations({"extract", "draft", "defer"}) == []
    assert residual_role_violations({"explain", "approve", "execute"}) == ["approve", "execute"]


def test_phase_six_envelope_bounds() -> None:
    policy = core_policy()
    assert smallest_relevant_limit(policy) == 75_000.0
    assert mvg_violations(COMPLIANT, policy) == []
    assert len(mvg_violations(COMPLIANT.model_copy(update={"horizon_steps": 4}), policy)) == 1
    assert len(mvg_violations(COMPLIANT.model_copy(update={"sunset_days": 91}), policy)) == 1
    assert len(mvg_violations(COMPLIANT.model_copy(update={"notional_cap": 751.0}), policy)) == 1


def test_unanswered_phase_six_conditions_fail_closed() -> None:
    assert len(mvg_violations(MinimumViableGovernance(), core_policy())) == 6


def test_deterministic() -> None:
    assert [phase_reached(DEMO_EVIDENCE) for _ in range(3)] == [3, 3, 3]
    assert migration_queue(MIGRATION_MATRIX) == migration_queue(MIGRATION_MATRIX)
