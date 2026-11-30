"""ex01: the scope table as printed, the mixed shield, and the fail-closed review path."""
from __future__ import annotations

from chapters.ch13_model_risk_sr26.ex01_scope_decomposition import (
    GOVERNANCE_REVIEW,
    SCOPE_TABLE,
    Component,
    ComponentKind,
    classify,
    companion_stack,
    scope_summary,
)


def test_scope_table_reproduces_the_printed_scope_column() -> None:
    assert [row.in_model_scope for row in SCOPE_TABLE.values()] == [
        "Usually yes", "Often yes", "No", "No", "No", "Usually no as such",
        "No as such, though embedded classical models may be in scope elsewhere", "No",
    ]
    assert SCOPE_TABLE[ComponentKind.AGENTIC_PLANNER].minimum_artifact == (
        "Tool registry, action ontology, permission map, autonomy budget, replay logs")


def test_shield_is_mixed_models_inside_controls() -> None:
    decisions = {d.component_id: d for d in map(classify, companion_stack())}
    assert {cid for cid, d in decisions.items() if d.sr26_model} == {"risk-covariance", "mc-loss-engine"}
    assert decisions["shield-gates"].control_regime == "Technology and operational controls"
    assert decisions["mc-loss-engine"].control_regime == "Model risk management"


def test_out_of_scope_is_not_out_of_governance() -> None:
    summary = scope_summary([classify(c) for c in companion_stack()])
    assert summary == {"components": 9, "sr26_models": 2, "classified": 9}


def test_generative_exclusion_overrides_the_model_test() -> None:
    proposer = next(c for c in companion_stack() if c.component_id == "llm-trade-proposer")
    assert proposer.applies_theory and proposer.quantitative_estimate
    decision = classify(proposer)
    assert decision.sr26_model is False
    assert decision.control_regime.startswith("Agent control file")


def test_missing_kind_or_trait_fails_closed_to_review() -> None:
    no_kind = classify(Component(component_id="x", code_ref="x"))
    no_trait = classify(Component(component_id="y", code_ref="y", kind=ComponentKind.QUANT_FORECASTER,
                                  applies_theory=True, quantitative_estimate=None, generative_or_agentic=False))
    for decision in (no_kind, no_trait):
        assert decision.control_regime == GOVERNANCE_REVIEW
        assert decision.sr26_model is None
        assert decision.note.startswith("ValueError")


def test_table_disagreement_fails_closed_to_review() -> None:
    disguised_model = Component(component_id="limit-engine-with-fitted-vol", code_ref="z",
                                kind=ComponentKind.DETERMINISTIC_CONTROL, applies_theory=True,
                                quantitative_estimate=True, generative_or_agentic=False)
    decision = classify(disguised_model)
    assert decision.control_regime == GOVERNANCE_REVIEW
    assert "table row reads 'No'" in decision.note


def test_classification_is_deterministic() -> None:
    first = [classify(c).model_dump() for c in companion_stack()]
    second = [classify(c).model_dump() for c in companion_stack()]
    assert first == second
