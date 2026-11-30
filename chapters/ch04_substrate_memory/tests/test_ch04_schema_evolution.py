"""Tests for ex07: schema-change requests and adaptive formalism."""
from __future__ import annotations

import pytest

from chapters.ch04_substrate_memory import ex07_schema_evolution as ex07
from chapters.ch04_substrate_memory.ex07_schema_evolution import (
    OWNERS,
    REVIEW_DAY,
    MockSchemaDrafter,
    SchemaChangeRequest,
    SchemaRegistry,
    run_evolution,
)

SEMANTICS = ["counterparty_in_resolution", "sanctions_screening", "regulatory_hold"]
EVIDENCE = [{"message_hash": "abc"}]


def test_submission_log() -> None:
    log = [row for row in run_evolution()["registry"].log if row["result"] in ("allow", "reject")]
    assert [(row["version"], row["result"], row["reason"]) for row in log] == [
        (1, "allow", ""), (1, "allow", ""), (1, "allow", ""),
        (1, "reject", "ValidationError"),   # free-text field
        (1, "reject", "ValidationError"),   # value outside the closed code list
        (2, "allow", ""),
        (2, "reject", "ValidationError"),   # a hold reason outside the SCR's semantics
        (1, "allow", ""),                   # an old producer still works
        (2, "reject", "PermissionError"),   # past the review day
    ]


def test_scr_decisions_are_logged() -> None:
    decisions = [(row["sender"], row["result"], row["reason"]) for row in run_evolution()["registry"].log
                 if row["result"].endswith("SCR")]
    assert decisions == [("agent-llm-01", "refuse SCR", "approver is not a registered owner"),
                         ("agent-llm-01", "refuse SCR", "approver is not a registered owner"),
                         ("schema-board-01", "approve SCR", "")]


def test_scr_has_the_seven_fields_and_cites_its_evidence() -> None:
    result = run_evolution()
    assert list(SchemaChangeRequest.model_fields) == [
        "field", "semantics", "justification", "risk", "monitor", "sunset", "owner"]
    rejected = [row["message_hash"] for row in result["registry"].log[3:5]]
    assert result["scr"].justification == rejected
    assert result["scr"].owner in OWNERS and result["scr"].sunset == REVIEW_DAY


def test_llm_may_draft_but_not_approve_or_ask_for_free_text() -> None:
    outcomes = run_evolution()["outcomes"]
    assert outcomes["free-text SCR"].startswith("refused")
    assert outcomes["mock LLM names itself owner"] == "refused (approver is not a registered owner)"
    assert outcomes["mock LLM approves the board's SCR"] == "refused (approver is not a registered owner)"
    assert outcomes["owner approval"].startswith("registered v2")


@pytest.mark.parametrize("owner,drafted_by,approver,reason", [
    ("agent-llm-02", "agent-llm-01", "agent-llm-02", "approver is not a registered owner"),
    ("schema-board-02", "agent-llm-01", "schema-board-01", "approver is not the request's owner"),
    ("schema-board-01", "schema-board-01", "schema-board-01", "the drafter cannot approve"),
])
def test_authority_comes_from_the_owner_registry(owner: str, drafted_by: str, approver: str, reason: str) -> None:
    registry = SchemaRegistry()
    scr = MockSchemaDrafter().draft(EVIDENCE, SEMANTICS, owner=owner)
    with pytest.raises(PermissionError, match=reason):
        registry.apply(scr, drafted_by=drafted_by, approver=approver, day=3)
    assert list(registry.versions) == [1]


def test_an_scr_cannot_redefine_an_existing_field() -> None:
    registry = SchemaRegistry()
    scr = MockSchemaDrafter().draft(EVIDENCE, ["missing_ssi", "other"], field="exception_code")
    with pytest.raises(PermissionError, match="exception_code already exists"):
        registry.apply(scr, drafted_by="agent-llm-01", approver="schema-board-01", day=3)
    assert list(registry.versions) == [1]


@pytest.mark.parametrize("field", ["model_config", "model_dump", "copy", "json", "schema"])
def test_an_scr_cannot_take_a_name_the_schema_library_reserves(field: str) -> None:
    registry = SchemaRegistry()
    scr = MockSchemaDrafter().draft(EVIDENCE, SEMANTICS, field=field)
    with pytest.raises(PermissionError, match="reserved by the schema library"):
        registry.apply(scr, drafted_by="agent-llm-01", approver="schema-board-01", day=3)
    assert list(registry.versions) == [1] and registry.log[-1]["result"] == "refuse SCR"


def test_an_approval_is_logged_only_once_the_version_exists(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("model construction failed")

    monkeypatch.setattr(ex07, "create_model", broken)
    registry = SchemaRegistry()
    with pytest.raises(PermissionError, match="cannot be built: RuntimeError"):
        registry.apply(MockSchemaDrafter().draft(EVIDENCE, SEMANTICS), drafted_by="agent-llm-01",
                       approver="schema-board-01", day=3)
    assert [row["result"] for row in registry.log] == ["refuse SCR"] and list(registry.versions) == [1]


def test_old_data_remain_compatible() -> None:
    assert run_evolution()["compatible"] == (4, 4)


def test_fail_closed_paths() -> None:
    registry = SchemaRegistry()
    body = {"trade_id": "trade-009", "exception_code": "missing_ssi", "amount": 1.0}
    assert registry.submit(body, 7, 1, "desk-01") == "reject"
    assert registry.log[-1]["reason"] == "KeyError"


def test_deterministic() -> None:
    first, second = run_evolution(), run_evolution()
    assert first["registry"].log == second["registry"].log
    assert first["outcomes"] == second["outcomes"]
