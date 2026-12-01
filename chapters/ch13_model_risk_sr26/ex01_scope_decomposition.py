"""Chapter 13, The new model boundary: narrower scope, wider responsibility: Principle (Out of scope is not out of governance).

Scope note (Calibration box): SR 26-2 is a model-risk comparator, not an
agentic-AI safe harbor; it excludes generative and agentic AI from its formal
scope. So the companion stack is classified component by component: the SR 26-2
model test decides model scope, the scope table (tab:sr26-scope) names the
control regime, and a component that cannot be placed goes to governance review,
never to "ungoverned". Notice that the distributional shield is itself mixed:
its gates are controls, its Monte-Carlo loss engine and covariance are models.
Extension: the components' traits are this example's assessment, not the text's.
Illustrative, not legal advice.
Run: python -m chapters.ch13_model_risk_sr26.ex01_scope_decomposition
"""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel

from ._table import format_table


class ComponentKind(str, Enum):
    """The eight component rows of the scope table, in printed order."""

    QUANT_FORECASTER = "quant_forecaster"
    NONGEN_CLASSIFIER = "nongen_classifier"
    DETERMINISTIC_CONTROL = "deterministic_control"
    LLM_SUMMARIZER = "llm_summarizer"
    AGENTIC_PLANNER = "agentic_planner"
    DATA_STORE = "data_store"
    VENDOR_ENDPOINT = "vendor_endpoint"
    HUMAN_CONTROL = "human_control"


class ScopeRow(BaseModel):
    """One row of the scope table as printed."""

    model_config = {"extra": "forbid", "frozen": True}

    component: str
    in_model_scope: str
    control_regime: str
    minimum_artifact: str


def _row(*cells: str) -> ScopeRow:
    return ScopeRow(component=cells[0], in_model_scope=cells[1], control_regime=cells[2], minimum_artifact=cells[3])


SCOPE_TABLE: dict[ComponentKind, ScopeRow] = {
    ComponentKind.QUANT_FORECASTER: _row(
        "Probability-of-default, loss-given-default, stress-loss, or execution-cost forecaster", "Usually yes",
        "Model risk management", "Development pack, validation memo, limitations, ongoing monitoring"),
    ComponentKind.NONGEN_CLASSIFIER: _row(
        "Non-generative classifier or ranking model used in surveillance or triage", "Often yes",
        "Model risk management plus business controls", "Validation evidence, thresholds, escalation rules, monitoring"),
    ComponentKind.DETERMINISTIC_CONTROL: _row(
        "Deterministic limit engine, entitlement service, order validator, or settlement rule set", "No",
        "Technology and operational controls", "Requirements traceability, test suite, change log, exception handling"),
    ComponentKind.LLM_SUMMARIZER: _row(
        "Prompted LLM research summarizer with no action rights", "No",
        "Agent control file, vendor risk, data governance",
        "Intended-use statement, review protocol, prompt and version record, output-use restrictions"),
    ComponentKind.AGENTIC_PLANNER: _row(
        "Agentic planner that can retrieve data, call tools, and draft actions", "No",
        "Agent control file plus operational and security governance",
        "Tool registry, action ontology, permission map, autonomy budget, replay logs"),
    ComponentKind.DATA_STORE: _row(
        "Retrieval index, memory store, or context cache", "Usually no as such",
        "Data governance, privacy, security, operations",
        "Corpus inventory, retention policy, access controls, invalidation rules"),
    ComponentKind.VENDOR_ENDPOINT: _row(
        "Third-party frontier model endpoint", "No as such, though embedded classical models may be in scope elsewhere",
        "Vendor risk, security, resiliency, change management",
        "Vendor assessment, service terms, fallback, regression pack, issue log"),
    ComponentKind.HUMAN_CONTROL: _row(
        "Human approval workflow and kill switch", "No", "Management controls and supervision",
        "Approval matrix, authority chain, incident runbook, tested suspension procedure"),
}

GOVERNANCE_REVIEW = "Governance review before production (unclassified)"


class Component(BaseModel):
    """A stack component with the traits the SR 26-2 model test needs; None means not yet assessed."""

    model_config = {"extra": "forbid"}

    component_id: str
    code_ref: str
    kind: Optional[ComponentKind] = None
    applies_theory: Optional[bool] = None  # statistical, economic or financial theory
    quantitative_estimate: Optional[bool] = None
    generative_or_agentic: Optional[bool] = None


class ScopeDecision(BaseModel):
    """Model scope and control regime for one component."""

    model_config = {"extra": "forbid"}

    component_id: str
    kind: Optional[ComponentKind]
    sr26_model: Optional[bool]
    control_regime: str
    minimum_artifact: str
    note: str = ""


def meets_model_definition(component: Component) -> bool:
    """SR 26-2's definition as the chapter states it, with generative and agentic AI excluded."""
    traits = (component.applies_theory, component.quantitative_estimate, component.generative_or_agentic)
    if any(trait is None for trait in traits):
        raise ValueError("model-definition traits are not all assessed")
    if component.generative_or_agentic:
        return False
    # Simple arithmetic, deterministic rules and theory-free software fail applies_theory.
    return bool(component.applies_theory and component.quantitative_estimate)


def classify(component: Component) -> ScopeDecision:
    """Place one component; any missing input or disagreement with the table fails closed to review."""
    try:
        if component.kind is None:
            raise ValueError("component kind is not declared")
        is_model = meets_model_definition(component)
        row = SCOPE_TABLE[component.kind]
        if is_model != row.in_model_scope.endswith("yes"):
            raise ValueError(f"model test gives {is_model} but the table row reads '{row.in_model_scope}'")
        return ScopeDecision(component_id=component.component_id, kind=component.kind, sr26_model=is_model,
                             control_regime=row.control_regime, minimum_artifact=row.minimum_artifact)
    except Exception as error:
        return ScopeDecision(component_id=component.component_id, kind=component.kind, sr26_model=None,
                             control_regime=GOVERNANCE_REVIEW, minimum_artifact="Classification memo",
                             note=f"{type(error).__name__}: {error}")


def companion_stack() -> list[Component]:
    """The companion decomposed at the control-relevant level; the traits are this example's assessment."""
    def c(cid: str, ref: str, kind: ComponentKind, theory: bool, estimate: bool, genai: bool) -> Component:
        return Component(component_id=cid, code_ref=ref, kind=kind, applies_theory=theory,
                         quantitative_estimate=estimate, generative_or_agentic=genai)

    k = ComponentKind
    return [
        c("risk-covariance", "agentic_spine.market.build_covariance", k.QUANT_FORECASTER, True, True, False),
        c("mc-loss-engine", "DistributionalRiskShield loss simulation (VaR, CVaR, tail probability)",
          k.QUANT_FORECASTER, True, True, False),
        c("shield-gates", "DistributionalRiskShield.evaluate limit gates", k.DETERMINISTIC_CONTROL, False, False, False),
        c("restricted-list-gate", "agentic_spine.shields.DeterministicRiskShield", k.DETERMINISTIC_CONTROL,
          False, False, False),
        c("proposal-schema", "agentic_spine.contracts.ProposedAction", k.DETERMINISTIC_CONTROL, False, False, False),
        # Emits numbers from a statistical model, yet the generative/agentic exclusion keeps it out of scope.
        c("llm-trade-proposer", "mock LLM proposer (ex04 MockLLMProposer)", k.AGENTIC_PLANNER, True, True, True),
        c("vendor-llm-endpoint", "third-party endpoint behind the proposer", k.VENDOR_ENDPOINT, True, True, True),
        c("audit-log", "experiments.execution_spine.b3_audit_rows", k.DATA_STORE, False, False, False),
        c("pm-escalation", "escalate route to human PM review", k.HUMAN_CONTROL, False, False, False),
    ]


def scope_summary(decisions: list[ScopeDecision]) -> dict[str, int]:
    """Counts behind the Principle: model scope is narrow, governance scope is total."""
    return {
        "components": len(decisions),
        "sr26_models": sum(1 for d in decisions if d.sr26_model),
        "classified": sum(1 for d in decisions if d.control_regime != GOVERNANCE_REVIEW),
    }


def main() -> None:
    decisions = [classify(c) for c in companion_stack()]
    print("illustrative, not legal advice")
    print(format_table([{"component": d.component_id, "model test": "yes" if d.sr26_model else "no",
                         "table: in model scope?": SCOPE_TABLE[d.kind].in_model_scope,
                         "control regime": d.control_regime} for d in decisions]))
    s = scope_summary(decisions)
    print(f"\nSR 26-2 models by the model test: {s['sr26_models']} of {s['components']} | "
          f"classified: {s['classified']} of {s['components']}")
    pending = classify(Component(component_id="new-fx-plugin", code_ref="vendor FX pricing plug-in"))
    print(f"{pending.component_id}: {pending.control_regime} [{pending.note}]")


if __name__ == "__main__":
    main()
