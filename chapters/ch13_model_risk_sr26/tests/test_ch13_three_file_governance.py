"""ex05: the three-file Principle as a lint gate, owner roles as printed, and fail-closed review."""
from __future__ import annotations

from chapters.ch13_model_risk_sr26.ex01_scope_decomposition import Component, companion_stack
from chapters.ch13_model_risk_sr26.ex05_three_file_governance import (
    TUPLE_OWNER_ROLE,
    companion_package,
    review,
    single_model_memo,
)


def test_companion_package_is_approvable() -> None:
    assert review(companion_package().model_dump(), companion_stack()) == []


def test_tuple_owner_roles_as_printed() -> None:
    assert TUPLE_OWNER_ROLE == {"rho": "model owner", "pi": "model owner", "Pi": "control owner",
                                "E": "control owner", "M": "risk owner", "J": "risk owner"}


def test_single_ai_model_memo_fails() -> None:
    findings = review(single_model_memo(companion_package()).model_dump(), companion_stack())
    assert len(findings) == 9
    assert "llm-trade-proposer: belongs in agent_control_file, found in model_file" in findings
    assert "named owner missing: control_owner" in findings


def test_orphaned_and_double_documented_components_block_approval() -> None:
    data = companion_package().model_dump()
    data["systems_control_file"]["component_ids"].remove("audit-log")
    data["model_file"]["component_ids"].append("shield-gates")
    data["model_file"]["model_versions"]["shield-gates"] = "n/a"
    assert review(data, companion_stack()) == [
        "shield-gates: documented in model_file and systems_control_file",
        "audit-log: in no file (out of scope is not out of governance)",
    ]


def test_mixed_rows_may_sit_in_either_file_the_text_names() -> None:
    data = companion_package().model_dump()
    data["systems_control_file"]["component_ids"].remove("audit-log")
    data["agent_control_file"]["component_ids"].append("audit-log")
    data["agent_control_file"]["component_ids"].remove("vendor-llm-endpoint")
    data["systems_control_file"]["component_ids"].append("vendor-llm-endpoint")
    assert review(data, companion_stack()) == []


def test_tuple_owners_must_be_named_with_the_printed_role() -> None:
    def findings_after(change) -> list:
        data = companion_package().model_dump()
        change(data["tuple_owners"])
        return review(data, companion_stack())

    assert findings_after(lambda t: t.pop("J")) == ["tuple owner missing: J (risk owner)"]
    assert findings_after(lambda t: t["M"].update(owner="   ")) == ["tuple owner missing: M (risk owner)"]
    assert findings_after(lambda t: t["pi"].update(role="agent owner")) == [
        "tuple owner of pi: role must be 'model owner' and the file one of the three"]
    assert findings_after(lambda t: t.update(X=dict(t["J"]))) == ["tuple part unknown: X"]
    assert findings_after(lambda t: t["E"].update(governing_file="memo")) == [
        "tuple owner of E: role must be 'control owner' and the file one of the three"]


def test_vendor_dependency_must_be_documented() -> None:
    data = companion_package().model_dump()
    data["systems_control_file"]["vendor_dependencies"].append("vendor-unknown")
    assert review(data, companion_stack()) == ["cross-link: vendor dependency vendor-unknown is not documented in any file"]


def test_shield_rule_set_must_match_the_systems_hard_limits() -> None:
    data = companion_package().model_dump()
    data["agent_control_file"]["shields"]["rule_set_version"] = "Core teaching policy@00000000"
    assert review(data, companion_stack()) == ["cross-link: shield rule set differs from the systems file's hard limits"]


def test_unclassified_component_cannot_be_placed() -> None:
    stack = companion_stack() + [Component(component_id="new-fx-plugin", code_ref="vendor plug-in")]
    assert review(companion_package().model_dump(), stack) == ["new-fx-plugin: unclassified, cannot be placed"]


def test_malformed_or_unknown_fields_fail_closed() -> None:
    missing = companion_package().model_dump()
    del missing["agent_control_file"]
    extra = companion_package().model_dump()
    extra["agent_control_file"]["autonomy_note"] = "trust the agent"
    for data in (missing, extra):
        assert review(data, companion_stack()) == ["ValidationError: package cannot be reviewed"]


def test_package_is_deterministic() -> None:
    assert companion_package().model_dump() == companion_package().model_dump()
