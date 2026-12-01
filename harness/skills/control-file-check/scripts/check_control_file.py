"""Control-file check for the control-file-check skill (Appendix A, Agent Control File Template; Chapter 15, Production Readiness).

Given an agent control file in the schema of Appendix A's skeleton, the script reports whether the typed
model accepts it, its sign-off problems, what changed against the previously approved version and what
that requires, and Chapter 15's readiness gate over the nineteen control-file sections and the ten
red-line questions, with every gap named. Every verdict comes from the chapters' own functions; the
script only maps its inputs onto them (references/chapter-mapping.md) and prints one JSON object. It
approves nothing, and it prints no key or free-text value from its inputs.

An input is JSON text or the path of a regular file inside the repository, at most 1 MiB; any other
path gets one and the same refusal, whatever the reason. Anything not given or not assessed keeps the
gate from any approve outcome: an intake field or triage answer not given makes the triage reject, a
version item not given leaves a section a gap.

Exit code 0 means every check ran and nothing is open; 1 means something is open (an invalid file, a
sign-off or review problem, a readiness blocker, an item not given); 2 means an input or the command line
could not be used: `input_errors` names it, and every check it feeds takes its strictest result.

Run: python -I harness/skills/control-file-check/scripts/check_control_file.py <control file>
         [--previous <control file>] [--readiness <readiness input>]      (each a path or JSON text)
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import runpy
import stat
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[4]
if "harness" not in sys.modules:  # run as a script: load the package by path, not through sys.path
    runpy.run_path(str(ROOT / "harness" / "__init__.py"))
if "chapters" not in sys.modules:  # the import rule admits three names at the root: the chapters load by path too
    _spec = importlib.machinery.ModuleSpec("chapters", None, is_package=True)
    _spec.submodule_search_locations = [str(ROOT / "chapters")]
    sys.modules["chapters"] = importlib.util.module_from_spec(_spec)

from pydantic import ValidationError

from agentic_spine import core_policy
from experiments.execution_spine import policy_version
from chapters.appA_technical_appendices.control_file import AgentControlFile, AgentControlFileWithFallback
from chapters.appA_technical_appendices.ex05_agent_control_file import (
    material_changes, review_problems, signoff_problems)
from chapters.ch15_practitioner_playbook._hashing import canonical_hash
from chapters.ch15_practitioner_playbook.ex09_readiness_gate import (
    CONTROL_FILE_SECTIONS, INTAKE_FIELDS, RED_LINE, VersionInputs, change_review, given, readiness,
    red_line_evidence, triage)

USAGE = ("Usage: check_control_file.py <control file> [--previous <control file>] [--readiness <readiness input>], "
         "each a path or JSON text.")
FIELDS = ("is_approval", "input_errors", "control_file_valid", "control_file_model", "control_file_errors",
          "control_file_hash", "environment", "signoff_problems", "previous_valid", "previous_errors", "previous_hash",
          "material_changes", "review_problems", "triage", "triage_missing", "sections", "red_line_source", "red_line",
          "version_missing", "executive_decision", "blockers", "conditions", "bound_to_version", "change_review")
MODELS = {AgentControlFile: "AgentControlFile (the printed skeleton)",
          AgentControlFileWithFallback: "AgentControlFileWithFallback (extension: the OP13 default action)"}
ANSWERS = ("enumerable", "constraints_specifiable", "replayable", "bounded_actions")  # triage's four answers
VERSION_ITEMS = tuple(VersionInputs.model_fields)
# Chapter 15 sections whose ex09 key is an Appendix A section, and the Appendix A sections each one reads:
# owners belong to "Agent name, version, owner"; change_management, which ex09 gives no section, is read
# as the review cadence of "Sign-off record and review cadence" (reading).
FROM_FILE = {key: (key,) for key in CONTROL_FILE_SECTIONS.values() if key in AgentControlFile.model_fields}
FROM_FILE.update(system=("system", "owners"), signoff=("signoff", "change_management"))
FROM_EVIDENCE = tuple(key for key in CONTROL_FILE_SECTIONS.values() if key not in FROM_FILE)
COMPANION = "companion-reference"
READINESS_KEYS = {"intake": tuple(INTAKE_FIELDS), "answers": ANSWERS, "sections": FROM_EVIDENCE,
                  "red_line": tuple(str(n) for n in range(1, len(RED_LINE) + 1)),
                  "version": VERSION_ITEMS, "previous_version": VERSION_ITEMS}
MAX_BYTES = 1 << 20  # 1 MiB: a control file is a few kilobytes


def _unknown(count: int, where: str) -> str:
    """Unknown keys by number and place, never by name: an input key is never printed."""
    return f"{count} unknown key{'s' if count != 1 else ''} {'in ' + where if where else 'at the top level'}"


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """A JSON object whose keys are unique: a repeated key would let two readers see two different files."""
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("a key is repeated")
    return dict(pairs)


def _no_constant(name: str) -> Any:
    raise ValueError(f"{name} is not a JSON number")


def _read_file(source: Any, label: str) -> tuple[Optional[str], Optional[str]]:
    """The text of a regular file inside the repository, at most MAX_BYTES, or one refusal for every other path."""
    refusal = f"{label}: no readable file at that path (a regular JSON file inside the repository, at most 1 MiB)"
    try:
        path = Path(source).resolve(strict=True)                         # every link followed
        if not path.is_relative_to(ROOT):
            return None, refusal
        # O_NONBLOCK: opening a FIFO never waits; O_NOFOLLOW: the resolved name is not swapped for a link.
        handle = os.open(str(path), os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(handle, "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):  # no FIFO, device or directory
                return None, refusal
            data = stream.read(MAX_BYTES + 1)
    except (OSError, ValueError, TypeError, RuntimeError):
        return None, refusal
    if len(data) > MAX_BYTES:
        return None, refusal
    try:
        return data.decode("utf-8"), None
    except UnicodeDecodeError:
        return None, f"{label}: not valid JSON (not UTF-8 text)"


def _load(source: Any, label: str) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """One JSON object from a dict, JSON text or a path, or why it cannot be read; no input text is echoed."""
    if isinstance(source, dict):
        return source, None
    if isinstance(source, str) and source.lstrip().startswith("{"):
        if len(source.encode("utf-8")) > MAX_BYTES:
            return None, f"{label}: JSON text larger than 1 MiB"
        text: Optional[str] = source
    else:
        text, error = _read_file(source, label)
        if error:
            return None, error
    try:
        document = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
    except (ValueError, RecursionError) as error:
        return None, f"{label}: not valid JSON ({error if isinstance(error, ValueError) else 'nested too deeply'})"
    return (document, None) if isinstance(document, dict) else (None, f"{label}: not a JSON object")


def _error_lines(errors: list[dict[str, Any]]) -> list[str]:
    """Each validation error by place and message; unknown keys by number and place. No input value is printed."""
    lines, unknown = [], {}
    for error in errors:
        where = ".".join(str(part) for part in error["loc"])
        if error["type"] == "extra_forbidden":
            parent = ".".join(str(part) for part in error["loc"][:-1]) or "agent_control_file"
            unknown[parent] = unknown.get(parent, 0) + 1
        else:
            lines.append(f"{where or 'agent_control_file'}: {error['msg']}")
    return lines + [_unknown(count, parent) for parent, count in unknown.items()]


def _control_file(source: Any, label: str, input_errors: list[str]) -> tuple[Optional[AgentControlFile], list[str],
                                                                             Optional[str]]:
    """Validate as the chapter's load_control_file does: the `agent_control_file` object, under the printed
    skeleton, or under the OP13 extension when it has `fallback`. A key beside the wrapper is refused too."""
    document, error = _load(source, label)
    if error:
        input_errors.append(error)
        return None, [], None
    if "agent_control_file" not in document:
        return None, ["agent_control_file: missing; the skeleton must sit under this key, as printed"], None
    extra = len(document) - 1
    errors = [_unknown(extra, "")] if extra else []
    body = document["agent_control_file"]
    if not isinstance(body, dict):
        return None, errors + ["agent_control_file: not a JSON object"], None
    model = AgentControlFileWithFallback if "fallback" in body else AgentControlFile
    try:
        control = model.model_validate(body)
    except ValidationError as invalid:
        return None, errors + _error_lines(invalid.errors(include_url=False)), MODELS[model]
    return (None if errors else control), errors, MODELS[model]


def _empty_fields(value: Any, path: str) -> list[str]:
    """Where a section says nothing: an empty list or object, or a string with no visible letter or digit."""
    if isinstance(value, str):
        return [] if given(value) else [path]
    if isinstance(value, (dict, list)) and not value:
        return [path]
    if isinstance(value, dict):
        return [empty for key, item in value.items() for empty in _empty_fields(item, f"{path}.{key}")]
    if isinstance(value, list):
        return [empty for i, item in enumerate(value) for empty in _empty_fields(item, f"{path}.{i}")]
    return []


def _readiness_input(source: Any, input_errors: list[str]) -> dict[str, Any]:
    """The Chapter 15 inputs the user gave. A malformed part discards all of them, the strictest reading."""
    empty: dict[str, Any] = {name: {} for name in READINESS_KEYS}
    if source is None:
        return empty
    document, error = _load(source, "readiness")
    if error:
        input_errors.append(error)
        return empty
    unknown = sum(key not in READINESS_KEYS for key in document)
    errors = [_unknown(unknown, "readiness")] if unknown else []
    kept = dict(empty)
    for name, allowed in READINESS_KEYS.items():
        value = document.get(name, {})
        if name == "red_line" and value == COMPANION:
            kept[name] = value
            continue
        if not isinstance(value, dict):
            errors.append(f"readiness.{name}: not a JSON object")
            continue
        kind = bool if name == "answers" else str
        from_file = [key for key in value if name == "sections" and key in FROM_FILE]
        errors += [f"readiness.sections.{key}: this section comes from the control file" for key in from_file]
        unknown = sum(key not in allowed and key not in from_file for key in value)
        errors += [_unknown(unknown, f"readiness.{name}")] if unknown else []
        errors += [f"readiness.{name}.{key}: must be {'true or false' if kind is bool else 'a string'}"
                   for key, item in value.items() if key in allowed and not isinstance(item, kind)]
        kept[name] = {key: item for key, item in value.items()
                      if key in allowed and isinstance(item, kind) and (kind is bool or given(item))}
    if errors:
        input_errors.extend(errors)
        return empty
    return kept


def check(control: Any, previous: Any = None, readiness_input: Any = None) -> dict[str, Any]:
    """Every check on one control file, as plain data; `previous` is the version approved before it, if any."""
    input_errors: list[str] = []
    current, errors, model = _control_file(control, "control file", input_errors)
    before, previous_errors, _ = (_control_file(previous, "previous control file", input_errors)
                                  if previous is not None else (None, [], None))
    signoff = signoff_problems(current) if current else None
    compared = current is not None and before is not None
    review = review_problems(before, current) if compared else None
    inputs = _readiness_input(readiness_input, input_errors)

    intake, answers = inputs["intake"], inputs["answers"]
    triage_missing = [field for field in INTAKE_FIELDS if field not in intake] + [a for a in ANSWERS if a not in answers]
    # Unassessed is never weaker than the chapter's strictest outcome: ex09 rejects a use case whose basic
    # intake answers are missing, so any intake field or triage answer not given rejects (reading).
    outcome = "reject" if triage_missing else triage(intake, **answers)
    version, approved = inputs["version"], inputs["previous_version"]
    version_missing = [f"version.{item}" for item in VERSION_ITEMS if item not in version]
    if previous is not None or approved:
        version_missing += [f"previous_version.{item}" for item in VERSION_ITEMS if item not in approved]
    bound = VersionInputs(**version) if len(version) == len(VERSION_ITEMS) else None
    approved_version = VersionInputs(**approved) if len(approved) == len(VERSION_ITEMS) else None
    previous_items_missing = any(item.startswith("previous_version.") for item in version_missing)

    sections, evidenced = {}, {}
    dump = current.model_dump(mode="json") if current else {}
    for title, key in CONTROL_FILE_SECTIONS.items():
        empty = [path for name in FROM_FILE.get(key, ()) for path in _empty_fields(dump.get(name), name)]
        if key in FROM_EVIDENCE:
            status = "evidence given" if key in inputs["sections"] else "gap: no evidence given"
        elif current is None:
            status = "gap: no valid control file"
        elif empty:
            status = "gap: empty or blank field " + ", ".join(empty)
        elif key == "system" and bound is None:
            status = "gap: version items missing"
        elif key == "signoff" and signoff:
            status = "gap: sign-off problems"
        elif key == "signoff" and previous is not None and before is None:
            status = "gap: previous control file not valid"
        elif key == "signoff" and review:
            status = "gap: review problems"
        elif key == "signoff" and previous_items_missing:
            status = "gap: previous version items missing"
        else:
            status = "from the control file"
        sections[title] = status
        if not status.startswith("gap"):
            evidenced[key] = inputs["sections"].get(key) or f"agent_control_file.{key}"

    pins = policy_version(core_policy())
    if inputs["red_line"] == COMPANION and current is not None and current.shields.rule_set_version == pins:
        evidence = red_line_evidence()
        red_line = {question: evidence[question] if given(evidence[question]) else "gap: no evidence"
                    for question in RED_LINE}
        source = ("companion-reference: computed by the companion for its own teaching system; an entry that "
                  "starts with 'illustrative document' cites no real document")
    else:
        numbered = {} if inputs["red_line"] == COMPANION else inputs["red_line"]
        evidence = {RED_LINE[int(number) - 1]: text for number, text in numbered.items()}
        red_line = {question: "evidence given" if question in evidence else "gap: no evidence given"
                    for question in RED_LINE}
        source = (f"none: companion-reference applies only to a valid control file that pins the shield the "
                  f"companion runs, {pins}" if inputs["red_line"] == COMPANION else "user" if numbered else "none given")
    memo = readiness(outcome, evidenced, evidence, bound or VersionInputs(**dict.fromkeys(VERSION_ITEMS, "")))

    return {
        "is_approval": False,
        "input_errors": input_errors,
        "control_file_valid": current is not None,
        "control_file_model": model,
        "control_file_errors": errors,
        "control_file_hash": canonical_hash(dump, 16) if current else None,
        "environment": current.system.environment if current else None,
        "signoff_problems": signoff,
        "previous_valid": None if previous is None else before is not None,
        "previous_errors": previous_errors,
        "previous_hash": canonical_hash(before.model_dump(mode="json"), 16) if before else None,
        "material_changes": material_changes(before, current) if compared else None,
        "review_problems": review,
        "triage": outcome,
        "triage_missing": triage_missing,
        "sections": sections,
        "red_line_source": source,
        "red_line": red_line,
        "version_missing": version_missing,
        "executive_decision": memo.executive_decision,
        "blockers": memo.blockers,
        "conditions": memo.conditions,
        "bound_to_version": memo.approved_version if bound else None,
        "change_review": change_review(approved_version, bound) if bound and approved_version else None,
    }


def unassessed(reason: str) -> dict[str, Any]:
    """Nothing could be checked: every field is present, none is assessed, nothing is approved."""
    result: dict[str, Any] = dict.fromkeys(FIELDS)
    result.update(is_approval=False, input_errors=[reason], control_file_valid=False)
    return result


def exit_code(result: dict[str, Any]) -> int:
    """0 nothing open, 1 something open (any problem, blocker or item not given), 2 an input could not be used."""
    if result["input_errors"]:
        return 2
    is_open = (not result["control_file_valid"] or result["signoff_problems"] or result["previous_valid"] is False
               or result["review_problems"] or result["blockers"] or result["triage_missing"]
               or result["version_missing"] or not str(result["executive_decision"]).startswith("approve"))
    return 1 if is_open else 0


def _arguments(args: list[str]) -> tuple[str, Optional[str], Optional[str]]:
    """The control file, then optionally --previous and --readiness, each once."""
    if not args or args[0].startswith("--") or len(args) % 2 == 0:
        raise ValueError(USAGE)
    options: dict[str, str] = {}
    for flag, value in zip(args[1::2], args[2::2]):
        if flag not in ("--previous", "--readiness") or flag in options:
            raise ValueError(USAGE)
        options[flag] = value
    return args[0], options.get("--previous"), options.get("--readiness")


def main(argv: Optional[list[str]] = None) -> int:
    """Print the assessment of the control file named on the command line."""
    try:
        sources = _arguments(sys.argv[1:] if argv is None else argv)
    except ValueError as usage:
        result = unassessed(str(usage))
    else:
        try:
            result = check(*sources)
        except Exception as error:  # fail closed: a check that cannot finish assesses nothing and approves nothing
            result = unassessed(f"internal error: {type(error).__name__}")
    print(json.dumps(result, indent=2))
    return exit_code(result)


if __name__ == "__main__":
    raise SystemExit(main())
