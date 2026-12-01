"""ex04: the table's triggers, the lucky-not-validated verdict, and fail-closed monitoring."""
from __future__ import annotations

import numpy as np
import pytest

from chapters.ch13_model_risk_sr26.ex04_outcomes_monitoring import (
    APPROVED_VENDOR_MODEL,
    DISAGREEMENT_RATE_MAX,
    ESCALATION_TRIGGERS,
    OVERRIDE_RATE_MAX,
    PROVISIONAL_NOTIONAL_CAP,
    MockLLMResponse,
    WeeklySnapshot,
    escalation_path,
    fired_triggers,
    outcomes_verdict,
    run_week,
    simulate_deployment,
)


@pytest.fixture(scope="module")
def weeks() -> list[WeeklySnapshot]:
    return simulate_deployment()


def test_escalation_triggers_as_printed() -> None:
    assert list(ESCALATION_TRIGGERS) == ["Conceptual soundness", "Outcomes analysis", "Ongoing monitoring",
                                         "Use before full validation", "Use beyond intended purpose", "Aggregate risk"]
    assert ESCALATION_TRIGGERS["Outcomes analysis"] == "Override rate or near-miss rate exceeds threshold"


def test_first_approved_week_triggers_nothing(weeks: list[WeeklySnapshot]) -> None:
    assert weeks[0].vendor_model == APPROVED_VENDOR_MODEL
    assert fired_triggers(weeks[0]) == {} and escalation_path({}) == "continue"


def test_approved_snapshot_runs_into_the_limits_and_is_lucky(weeks: list[WeeklySnapshot]) -> None:
    week2 = weeks[1]
    assert week2.vendor_model == APPROVED_VENDOR_MODEL and week2.cap_notional == PROVISIONAL_NOTIONAL_CAP
    # The shield stops about half the proposals and the PM overrides about 40% of the commits. The counts move by
    # a few with the shield's draw, because a few proposals sit at a limit; the rates stay far above thresholds.
    assert week2.shield_disagreement_rate > DISAGREEMENT_RATE_MAX and week2.override_rate > OVERRIDE_RATE_MAX
    assert set(fired_triggers(week2)) == {"Outcomes analysis", "Ongoing monitoring"}
    assert outcomes_verdict(week2) == "on target but lucky, not validated"


def test_silent_vendor_update_adds_drift_and_an_ontology_break(weeks: list[WeeklySnapshot]) -> None:
    week3 = weeks[2]
    assert round(week3.drift_ratio, 2) == 2.8 and week3.override_rate > OVERRIDE_RATE_MAX  # drift: proposer only
    assert week3.ontology_violations == 1 and week3.fail_closed == {"TimeoutError": 5, "ValueError": 1}
    assert set(fired_triggers(week3)) == {"Conceptual soundness", "Outcomes analysis", "Ongoing monitoring"}
    assert week3.kpi_met and outcomes_verdict(week3) == "on target but lucky, not validated"


def test_commits_update_the_book_the_shield_sees() -> None:
    s = run_week(9, APPROVED_VENDOR_MODEL, 250_000.0, None, proposer=_Repeat())
    assert s.committed == 2  # AAPL 650k + 2 x 200k = 42% of the book; a third buy breaches 45%


def test_triggers_fire_on_their_own_inputs(weeks: list[WeeklySnapshot]) -> None:
    calm = weeks[0]
    assert fired_triggers(calm.model_copy(update={"vendor_model": "vendor-llm-a@2026-07"})) == {
        "Ongoing monitoring": "threshold"}
    assert fired_triggers(calm.model_copy(update={"override_rate": 0.05})) == {}
    assert fired_triggers(calm.model_copy(update={"override_rate": 0.051})) == {"Outcomes analysis": "threshold"}
    for ratio, fires in ((0.5, True), (0.8, False), (1.4, False), (1.6, True)):
        assert ("Ongoing monitoring" in fired_triggers(calm.model_copy(update={"drift_ratio": ratio}))) is fires


def test_escalation_path_by_row() -> None:
    assert escalation_path({"Conceptual soundness": "threshold"}) == "suspend to deterministic handling"
    assert escalation_path({"Use before full validation": "threshold"}) == "suspend to deterministic handling"
    assert escalation_path({"Outcomes analysis": "threshold"}) == "targeted review, reduced autonomy"


def test_raising_the_cap_hides_overrides_but_trips_premature_expansion(weeks: list[WeeklySnapshot]) -> None:
    week3, week4 = weeks[2], weeks[3]
    raised = run_week(3, week3.vendor_model, week4.cap_notional, weeks[0].mean_notional)  # week 3 under week 4's cap
    assert raised.committed == week3.committed  # the cap only routes to the PM; the shield decides what commits
    # MSFT 321k, inside every shield limit by more than 5 standard errors, needs the PM only under the lower cap.
    assert raised.override_rate < week3.override_rate
    assert "Use before full validation" in fired_triggers(raised)
    assert "Use before full validation" not in fired_triggers(week3)
    assert "Use before full validation" in fired_triggers(week4)
    assert escalation_path(fired_triggers(week4)) == "suspend to deterministic handling"


def test_missing_monitoring_feed_fires_its_row(weeks: list[WeeklySnapshot]) -> None:
    blind = weeks[0].model_copy(update={"drift_ratio": None})
    assert fired_triggers(blind) == {"Ongoing monitoring": "missing input (TypeError)"}


class _Broken:
    def propose(self, rng: np.random.Generator) -> MockLLMResponse:
        raise RuntimeError("endpoint unavailable")


class _Repeat:
    def propose(self, rng: np.random.Generator) -> MockLLMResponse:
        return MockLLMResponse(latency_ms=10.0, payload={"action_type": "execute_trade", "symbol": "AAPL",
                                                         "side": "BUY", "notional_value": 200_000.0, "rationale": "x"})


class _NoActionType:
    def propose(self, rng: np.random.Generator) -> MockLLMResponse:
        return MockLLMResponse(latency_ms=10.0, payload={"symbol": "AAPL", "side": "BUY",
                                                         "notional_value": 1_000.0, "rationale": "x"})


class _RestrictedOverCap:
    def propose(self, rng: np.random.Generator) -> MockLLMResponse:
        return MockLLMResponse(latency_ms=10.0, payload={"action_type": "execute_trade", "symbol": "GME",
                                                         "side": "BUY", "notional_value": 400_000.0, "rationale": "x"})


def test_proposer_exception_fails_closed_and_records_its_type() -> None:
    s = run_week(9, APPROVED_VENDOR_MODEL, 250_000.0, None, proposer=_Broken())
    assert s.committed == 0 and s.fail_closed == {"RuntimeError": 25}


def test_missing_action_type_is_off_ontology_and_fails_closed() -> None:
    s = run_week(9, APPROVED_VENDOR_MODEL, 250_000.0, None, proposer=_NoActionType())
    assert (s.committed, s.ontology_violations, s.fail_closed) == (0, 25, {"ValueError": 25})


def test_pm_override_cannot_push_a_shield_reject_through() -> None:
    s = run_week(9, APPROVED_VENDOR_MODEL, 250_000.0, None, proposer=_RestrictedOverCap())
    assert s.committed == 0 and s.shield_disagreement_rate == 1.0


def test_simulation_is_deterministic(weeks: list[WeeklySnapshot]) -> None:
    assert [s.model_dump() for s in simulate_deployment()] == [s.model_dump() for s in weeks]
