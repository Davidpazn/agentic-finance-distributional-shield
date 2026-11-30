"""Chapter 12, Reference Architectures by Function: A Simple Placement Test (helper for ex07).

Each workflow names its components and the placement question each answers; the test passes only when
the three questions have separate components on the substrate the text assigns. Imported by ex07.
"""
from __future__ import annotations

from typing import Literal

from .template import GateResult, fail_closed

Component = tuple[str, Literal["llm", "deterministic", "shield_signoff"], tuple[str, ...]]
QUESTIONS = ("unstructured", "specified", "consequence")  # touches unstructured reality / complete spec / consequence
SUBSTRATE = {"specified": "deterministic", "consequence": "shield_signoff"}

# (LLM boundary task, deterministic core, shield or sign-off) as the text names them; the mapping is this example's reading.
REFERENCE = {
    "Trading": ("OrderIntent parser", "execution algorithms and risk limits", "pre-trade compliance and kill switch"),
    "Wealth": ("client-query interpreter", "suitability and mandate rules", "advisor sign-off"),
    "Operations": ("exception-notice reader", "reconciliation engine", "role-based approval"),
    "Risk and Compliance": ("policy-to-control mapper", "limit computation", "principal attestation"),
}
ARCHITECTURES: dict[str, list[Component]] = {
    f: [(llm, "llm", ("unstructured",)), (core, "deterministic", ("specified",)), (sign, "shield_signoff", ("consequence",))]
    for f, (llm, core, sign) in REFERENCE.items()}
ARCHITECTURES["LLM advisor bot"] = [("advisor-llm", "llm", ("unstructured", "consequence")), ("CRM lookup", "deterministic", ("specified",))]


@fail_closed("PLACEMENT_TEST")
def placement_test(components: list[Component]) -> GateResult:
    """Ready only if each question has its own components, on the substrate the text assigns."""
    answers = {q: [name for name, _, qs in components if q in qs] for q in QUESTIONS}
    named, roles = [n for names in answers.values() for n in names], {name: role for name, role, _ in components}
    if not all(answers.values()):
        reason = "a placement question has no named component"
    elif len(named) != len(set(named)):
        reason = "one component answers two placement questions"
    elif any(roles[n] != SUBSTRATE[q] for q in SUBSTRATE for n in answers[q]):
        reason = "a component sits on the wrong substrate"
    else:
        return GateResult(rule="PLACEMENT_TEST", status="allow", reason="three questions, three separate components")
    return GateResult(rule="PLACEMENT_TEST", status="reject", reason=reason)
