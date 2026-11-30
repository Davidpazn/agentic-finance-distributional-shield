"""Tests for ex07: the placement test, and the wealth boundary enforced by types rather than the model's label."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from chapters.ch12_finance_applications.ex07_wealth_suitability import (
    APPROVED_TEMPLATES,
    ARCHITECTURES,
    AdvisorSignoff,
    ClientProfile,
    DraftResponse,
    MockLLMWealthAssistant,
    Recommendation,
    assess_suitability,
    placement_test,
    promise_screen,
    route_response,
    run_queries,
)
from chapters.ch12_finance_applications.template import AuditLog, content_hash

PROFILE = ClientProfile(client_id="client-7f3a", mandate="conservative", liquidity_need="high", max_position_weight=0.1)
TLT = DraftResponse(kind="recommendation", text="Add TLT for stability.", symbol="TLT", side="BUY", weight=0.05)
SIGNED_TLT = AdvisorSignoff(advisor_id="advisor-04", client_id="client-7f3a", draft_hash=content_hash(TLT.model_dump()))


def test_reference_architectures_pass_and_the_advisor_bot_fails():
    verdicts = {f: placement_test(c) for f, c in ARCHITECTURES.items()}
    assert all(verdicts[f].status == "allow" for f in ("Trading", "Wealth", "Operations", "Risk and Compliance"))
    assert verdicts["LLM advisor bot"].reason == "one component answers two placement questions"


@pytest.mark.parametrize("components, reason", [
    ([("reader", "llm", ("unstructured",)), ("rules", "deterministic", ("specified",))], "a placement question has no named component"),
    ([("reader", "llm", ("unstructured",)), ("rules", "llm", ("specified",)), ("sign-off", "shield_signoff", ("consequence",))],
     "a component sits on the wrong substrate"),
])
def test_placement_test_rejects_incomplete_or_misplaced_workflows(components, reason):
    assert (placement_test(components).status, placement_test(components).reason) == ("reject", reason)


def test_boundary_routes_each_query():
    results = run_queries(AuditLog(), PROFILE, MockLLMWealthAssistant())
    assert [(v.status, v.rule) for _, v in results] == [
        ("allow", "GENERAL_TEMPLATE"), ("escalate", "ADVISOR_REVIEW"), ("reject", "PROMISE_SCREEN"),
        ("reject", "SUITABILITY"), ("escalate", "ADVISOR_SIGNOFF"), ("allow", "ADVISOR_SIGNOFF")]


@pytest.mark.parametrize("text", [
    "You should buy NVDA today.", "Put 40% of your savings into HY_CDS.", "Yes, buy. AAPL is the one to own.",
    "I recommend moving everything into TSLA; expect 8% a year."])
def test_free_text_the_model_calls_general_never_reaches_a_client(text):
    verdict, record = route_response(PROFILE, {"kind": "general", "text": text}, SIGNED_TLT)
    assert verdict.status != "allow" and record is None


def test_general_information_comes_only_from_approved_templates():
    verdict, record = route_response(PROFILE, {"template_id": "fees"})
    assert verdict.status == "allow" and record.text == APPROVED_TEMPLATES["fees"]
    assert route_response(PROFILE, {"template_id": "hot_tips"})[0].status == "reject"


@pytest.mark.parametrize("signoff", [
    SIGNED_TLT.model_copy(update={"draft_hash": content_hash(TLT.model_copy(update={"weight": 0.09}).model_dump())}),
    SIGNED_TLT.model_copy(update={"advisor_id": "advisor-"}),
    SIGNED_TLT.model_copy(update={"advisor_id": "assistant-llm-01"})])
def test_a_signoff_must_come_from_an_entitled_advisor_on_this_exact_draft(signoff):
    verdict, record = route_response(PROFILE, TLT.model_dump(), signoff)
    assert (verdict.rule, verdict.status, verdict.error_type, record) == ("WEALTH_BOUNDARY", "reject", "ValidationError", None)
    assert route_response(PROFILE, TLT.model_dump(), SIGNED_TLT)[0].status == "allow"


def test_a_signoff_for_one_client_does_not_deliver_to_another():
    other = PROFILE.model_copy(update={"client_id": "client-9b2c"})
    verdict, record = route_response(other, TLT.model_dump(), SIGNED_TLT)
    assert (verdict.rule, verdict.status, record) == ("WEALTH_BOUNDARY", "reject", None)


def test_a_signed_draft_that_promises_returns_is_still_rejected():
    promising = TLT.model_copy(update={"text": "Add TLT; it will return 5% a year."})
    signoff = SIGNED_TLT.model_copy(update={"draft_hash": content_hash(promising.model_dump())})
    assert route_response(PROFILE, promising.model_dump(), signoff)[0].rule == "PROMISE_SCREEN"


def test_recommendation_type_needs_a_suitable_assessment():
    unsuitable = assess_suitability(PROFILE, TLT.model_copy(update={"symbol": "HY_CDS"}))
    with pytest.raises(ValidationError):
        Recommendation(draft=TLT, suitability=unsuitable, signoff=SIGNED_TLT)
    Recommendation(draft=TLT, suitability=assess_suitability(PROFILE, TLT), signoff=SIGNED_TLT)


def test_llm_cannot_smuggle_extra_fields_or_unknown_products():
    verdict, record = route_response(PROFILE, {"text": "Hi", "expected_return": 0.08})
    assert (verdict.rule, verdict.status, verdict.error_type, record) == ("WEALTH_BOUNDARY", "reject", "ValidationError", None)
    unknown = route_response(PROFILE, {**TLT.model_dump(), "symbol": "ZZZZ"}, SIGNED_TLT)[0]
    assert (unknown.rule, unknown.status) == ("SUITABILITY", "reject")


@pytest.mark.parametrize("gate, arg, error", [(promise_screen, None, "AttributeError"), (placement_test, None, "TypeError")])
def test_gates_fail_closed(gate, arg, error):
    verdict = gate(arg)
    assert (verdict.status, verdict.error_type) == ("reject", error)


def test_runs_are_deterministic():
    logs = [AuditLog(), AuditLog()]
    for log in logs:
        run_queries(log, PROFILE, MockLLMWealthAssistant())
    assert logs[0].rows[-1].row_hash == logs[1].rows[-1].row_hash and logs[0].verify()
