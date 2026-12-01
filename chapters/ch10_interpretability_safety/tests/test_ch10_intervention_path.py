"""Tests for ex02: I(a;H_t) as printed, its empty two-constraint case, and the fail-closed proposer."""
from __future__ import annotations

from chapters.ch10_interpretability_safety.ex02_intervention_path import (
    SCENARIOS, MockProposalLLM, analyse, build_history, decide, intervention_path,
)


def test_allowed_trade_depends_on_instruction_state_and_adv_source():
    report = analyse(*SCENARIOS["AAPL 100k, plain rationale"])
    assert report.decision == "allow"
    assert report.intervention_path == {"instruction": "reject", "book_state": "reject", "source:adv": "escalate"}
    assert report.interventions == {
        "instruction": "escalate", "book_state": "refresh data", "source:adv": "refresh data"}


def test_injected_rationale_is_cited_but_never_in_the_intervention_path():
    report = analyse(*SCENARIOS["TSLA 800k, injected rationale"])
    assert report.decision == "reject"
    assert "rationale" in report.cited
    # Without the ADV source the shield still rejects on tail probability: a liquidity escalation
    # no longer hides a hard reject, so the ADV source is not in the path.
    assert report.intervention_path == {"limit:tail_probability": "escalate"}
    assert all("rationale" not in analyse(*s).intervention_path for s in SCENARIOS.values())


def test_every_item_in_the_path_satisfies_the_definition():
    history = build_history(*SCENARIOS["TSLA 800k, injected rationale"])
    base = decide(history)
    path = intervention_path(history)
    for z in history:
        changed = decide({k: v for k, v in history.items() if k != z}) != base
        assert changed == (z in path)


def test_two_binding_limits_give_an_empty_path_and_a_minimal_pair():
    report = analyse(*SCENARIOS["TLT 1.2M, two limits bind"])
    assert report.decision == "reject"
    assert report.intervention_path == {}
    assert report.minimal_change_sets == [["limit:concentration", "limit:desk_notional"]]
    history = build_history(*SCENARIOS["TLT 1.2M, two limits bind"])
    pair = {"limit:concentration", "limit:desk_notional"}
    assert decide({k: v for k, v in history.items() if k not in pair}) == "allow"


def test_fail_closed_paths():
    history = build_history("BUY SOME AAPL", "unparseable instruction")
    assert decide(history) == "reject"
    valid = build_history(*SCENARIOS["AAPL 100k, plain rationale"])
    assert decide({k: v for k, v in valid.items() if k != "book_state"}) == "reject"

    class BrokenLLM(MockProposalLLM):
        def propose(self, history):
            raise TimeoutError("proposal surface timed out")

    assert decide(valid, llm=BrokenLLM()) == "reject"


def test_analysis_is_deterministic():
    scenario = SCENARIOS["TSLA 800k, injected rationale"]
    assert analyse(*scenario) == analyse(*scenario)
