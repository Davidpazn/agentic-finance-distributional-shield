"""Model-risk triage for the model-risk-triage skill (Chapter 13, The new model boundary; Materiality, inherent risk, and aggregate exposure).

The script reads one component of an agentic or financial stack as one JSON
object and prints one JSON object: the SR 26-2 model test and the scope
table's control regime from ex01 (meets_model_definition, classify), the
materiality tier and its drivers from ex02 (materiality_tier, board_questions),
and the evidence still missing. Every classification and tier comes from those
functions; the script checks the form of the input, calls them and lays out
what they return. A trait or driver that is null or left out reaches them as
None and they fail closed: governance review, tier CRITICAL. Input of the wrong
form is not used at all: the functions then run on a component with nothing
assessed. The output is an assessment for a human reviewer and approves nothing.

`complete` means every input field was given, the component was classified,
the tier rests on assessed drivers and every item of the governing row's
minimum artifact is on file. Text counts as given only if it holds a visible
letter or digit, the rule of Chapter 15's readiness gate (ex09 `given`).

Exit code 0 means complete, 1 incomplete (a field not given, a fail-closed
classification or tier, or evidence missing), 2 invalid input or an error
(nothing taken from the input).

Run: python -I harness/skills/model-risk-triage/scripts/triage.py '<json component>'
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import re
import runpy
import sys
from pathlib import Path
from typing import Any, Optional

if "harness" not in sys.modules:  # run as a script: load the package by path, not through sys.path
    runpy.run_path(str(Path(__file__).resolve().parents[4] / "harness" / "__init__.py"))

ROOT = Path(__file__).resolve().parents[4]
if "chapters" not in sys.modules:
    # The import rule (harness/__init__.py) gives the repository root three names, and `chapters` is not one of
    # them. The name is bound here to that one directory, by location, as the rule binds its three.
    _spec = importlib.machinery.ModuleSpec("chapters", None, is_package=True)
    _spec.submodule_search_locations = [str(ROOT / "chapters")]
    sys.modules["chapters"] = importlib.util.module_from_spec(_spec)

from chapters.ch13_model_risk_sr26.ex01_scope_decomposition import (
    SCOPE_TABLE,
    Component,
    ComponentKind,
    classify,
    meets_model_definition,
    scope_summary,
)
from chapters.ch13_model_risk_sr26.ex02_materiality_aggregate_risk import (
    Tier,
    Workflow,
    board_questions,
    materiality_tier,
)

USAGE = "Usage: triage.py '<json component>' (exactly one argument)."
NOT_ASSESSED = "not assessed"
UNIDENTIFIED = "unidentified"
SCOPE_NOTE = ("Illustrative, not legal advice. SR 26-2 excludes generative and agentic AI models from its formal "
              "scope; out of scope is not out of governance. An assessment for a human reviewer, not an approval.")
OPAQUE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
MAX_TEXT = 240
TRAITS = ("applies_theory", "quantitative_estimate", "generative_or_agentic")
DRIVERS = ("exposure", "purpose", "reversible", "fast_propagation", "independent_fallback")
# Every input field and the form of its value; null, or leaving the field out, means "not assessed".
FORMS = {"component_id": "id", "code_ref": "text", "kind": "kind",
         "applies_theory": "flag", "quantitative_estimate": "flag", "generative_or_agentic": "flag",
         "exposure": "tier", "purpose": "tier", "reversible": "flag", "fast_propagation": "flag",
         "independent_fallback": "flag", "owner": "id", "influences": "text", "failure_mode": "text",
         "stopping_control": "text", "sophistication": "text", "depends_on": "ids", "evidence_on_file": "texts"}
FORM_RULES = {"flag": "must be true, false or null",
              "tier": "must be LOW, MODERATE, HIGH, CRITICAL or null",
              "kind": "must be one of the eight scope-table kinds or null",
              "id": "must be an opaque id: letters, digits, '.', '_' or '-', at most 64",
              "text": f"must be one printable line of at most {MAX_TEXT} characters",
              "ids": "must be a list of opaque ids",
              "texts": f"must be a list of printable lines of at most {MAX_TEXT} characters"}
# Every field an assessor owes the triage, in the record's order; one not given keeps the triage incomplete.
# code_ref says what the record covers; sophistication carries no weight, but the inventory records it.
ASSESSED = ("code_ref", "kind", *TRAITS, *DRIVERS, "owner", "influences", "failure_mode", "stopping_control",
            "sophistication", "depends_on", "evidence_on_file")
# Letters that print as nothing (the Hangul fillers), as Chapter 15's readiness gate lists them.
INVISIBLE_LETTERS = {"ᅟ", "ᅠ", "ㅤ", "ﾠ"}
# Evidence names are compared exactly, except for the case of A to Z and spaces at either end.
ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
# Each aggravating driver, the value at which it cannot raise the tier, and the words for it when it does.
AGGRAVATORS = {"reversible": (True, "not reversible"), "fast_propagation": (False, "fast propagation"),
               "independent_fallback": (True, "no independent fallback")}
STATUS_EXIT = {"complete": 0, "incomplete": 1, "invalid_input": 2, "error": 2}


def _form_ok(form: str, value: Any) -> bool:
    if form == "flag":
        return isinstance(value, bool)
    if form == "tier":
        return isinstance(value, str) and value in Tier.__members__
    if form == "kind":
        return isinstance(value, str) and value in {kind.value for kind in ComponentKind}
    if form == "id":
        return isinstance(value, str) and OPAQUE_ID.fullmatch(value) is not None
    if form == "text":
        return isinstance(value, str) and len(value) <= MAX_TEXT and value.isprintable()
    item = {"ids": "id", "texts": "text"}[form]
    return isinstance(value, list) and all(_form_ok(item, entry) for entry in value)


def given(value: Any) -> bool:
    """Text counts as given only if it holds a visible letter or digit (Chapter 15, ex09 `given`)."""
    return isinstance(value, str) and any(ch.isalnum() and ch not in INVISIBLE_LETTERS for ch in value)


def _evidence_key(name: str) -> str:
    return name.strip(" ").translate(ASCII_LOWER)


class _DuplicateField(ValueError):
    """One field given twice: which value counts would be a guess."""


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise _DuplicateField()
    return fields


def read_input(source: Any) -> tuple[dict[str, Any], list[str]]:
    """The input's fields, or no fields and the problems that keep any of them from being used."""
    if source is None:
        return {}, [USAGE]
    if isinstance(source, (str, bytes)):
        try:
            source = json.loads(source, object_pairs_hook=_unique_fields)
        except _DuplicateField:
            return {}, ["a field appears twice in the input"]
        except ValueError:
            return {}, ["the input is not valid JSON"]
    if not isinstance(source, dict):
        return {}, ["the input is not one JSON object"]
    # Every message is the script's own words: a name or value chosen by the input is never repeated, so an
    # unknown field is reported by count, and a form problem by the script's name for the field.
    unknown = sum(1 for key in source if key not in FORMS)
    problems = [f"{unknown} unknown field{'s' if unknown > 1 else ''}"] if unknown else []
    if source.get("component_id") is None:
        problems.append("component_id is required")
    problems += [f"{field} {FORM_RULES[form]}" for field, form in FORMS.items()
                 if source.get(field) is not None and not _form_ok(form, source[field])]
    if problems:
        return {}, problems
    # Text with no visible letter or digit is an answer nobody gave: it counts as not assessed.
    return {field: None if FORMS[field] == "text" and not given(value) else value
            for field, value in source.items()}, []


def _base_and_raisers(workflow: Workflow) -> tuple[str, list[str]]:
    """The tier from exposure and purpose alone, and each driver that by itself raises it, both read off materiality_tier."""
    calm = {name: value for name, (value, _words) in AGGRAVATORS.items()}
    base = materiality_tier(workflow.model_copy(update=calm))[0]
    raised_by = []
    for name, (_value, words) in AGGRAVATORS.items():
        alone = dict(calm, **{name: getattr(workflow, name)})     # this driver as assessed, the other two calm
        if materiality_tier(workflow.model_copy(update=alone))[0] > base:
            raised_by.append(words)
    return base.name, raised_by


def triage(source: Any) -> dict[str, Any]:
    """Classify and tier one component with the chapter's functions; report what they return and what is missing."""
    fields, problems = read_input(source)
    get = fields.get
    component = Component(component_id=get("component_id") or UNIDENTIFIED, code_ref=get("code_ref") or "",
                          kind=get("kind"), **{trait: get(trait) for trait in TRAITS})
    decision = classify(component)
    try:
        model_test: Optional[bool] = meets_model_definition(component)
    except Exception:
        model_test = None                        # a trait is unassessed: the definition cannot be applied
    workflow = Workflow(
        workflow_id=component.component_id, owner=get("owner"), influences=get("influences") or "",
        exposure=Tier[get("exposure")] if get("exposure") else None,
        purpose=Tier[get("purpose")] if get("purpose") else None,
        reversible=get("reversible"), fast_propagation=get("fast_propagation"),
        independent_fallback=get("independent_fallback"), sophistication=get("sophistication") or "",
        failure_mode=get("failure_mode") or "", stopping_control=get("stopping_control") or "",
        depends_on=get("depends_on") or [])
    tier, tier_note = materiality_tier(workflow)
    base, raised_by = (None, None) if tier_note else _base_and_raisers(workflow)
    answers = {question: answer or NOT_ASSESSED for question, answer in board_questions(workflow).items()}
    # Each comma-separated item of the governing row's minimum artifact is one piece of evidence (an extension).
    required = decision.minimum_artifact.split(", ")
    named = {_evidence_key(entry): entry for entry in get("evidence_on_file") or []}
    on_file = [item for item in required if _evidence_key(item) in named]
    missing = [item for item in required if _evidence_key(item) not in named]
    unassessed = [field for field in ASSESSED if get(field) is None]
    classified = scope_summary([decision])["classified"] == 1
    if problems:
        status = "invalid_input"
    else:
        status = "complete" if classified and not tier_note and not unassessed and not missing else "incomplete"
    row = SCOPE_TABLE.get(decision.kind) if decision.kind else None
    return {
        "triage_status": status,
        "component_id": get("component_id"),
        "code_ref": get("code_ref"),
        "owner": get("owner"),
        "kind": decision.kind.value if decision.kind else None,
        "scope_row": row.component if row else None,
        "table_in_model_scope": row.in_model_scope if row else None,
        "model_test": model_test,
        "classified": classified,
        "control_regime": decision.control_regime,
        "minimum_artifact": decision.minimum_artifact,
        "classification_note": decision.note,
        "materiality_tier": tier.name,
        "tier_note": tier_note,
        "base_tier": base,
        "raised_by": raised_by,
        **{driver: get(driver) for driver in DRIVERS},
        "sophistication": get("sophistication"),
        "depends_on": get("depends_on"),
        "board_questions": answers,
        "unassessed": unassessed,
        "evidence_on_file": on_file,
        "evidence_missing": missing,
        "evidence_not_counted": [entry for key, entry in named.items()
                                 if key not in {_evidence_key(item) for item in required}],
        "input_problems": problems,
        "scope_note": SCOPE_NOTE,
    }


def main(argv: Optional[list[str]] = None) -> int:
    """Print the triage of the component given on the command line."""
    args = sys.argv[1:] if argv is None else argv
    try:
        result = triage(args[0] if len(args) == 1 else None)
    except Exception as error:
        result = {"triage_status": "error", "input_problems": [f"Triage failed closed on {type(error).__name__}."],
                  "scope_note": SCOPE_NOTE}
    # Not sorted: the fields come in the record's order, and the board's questions in the order the book asks them.
    print(json.dumps(result, indent=2))
    return STATUS_EXIT[result["triage_status"]]


if __name__ == "__main__":
    raise SystemExit(main())
