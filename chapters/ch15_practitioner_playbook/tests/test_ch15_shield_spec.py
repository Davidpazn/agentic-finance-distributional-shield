"""Tests for ex06: the testable child-order rule and the restricted-issuer specification."""
from __future__ import annotations

from chapters.ch15_practitioner_playbook.ex06_shield_spec import (
    ISSUER_OF,
    LISTING,
    SHIELD_OUTCOMES,
    SHIELD_SPEC,
    child_order_rule,
    demo_child_orders,
    restricted_issuer_rule,
    safe_fallback_quantity,
    spec_test_cases,
)


def test_child_order_rule_thresholds_as_printed() -> None:
    assert child_order_rule(15_000, 100_000, 1_000_000, 0.1, 0.6).status == "allow"  # "exceed" is strict
    assert child_order_rule(15_001, 100_000, 1_000_000, 0.1, 0.6).codes == ["PARENT_FRACTION_15PCT"]
    assert child_order_rule(2_250, 100_000, 45_000, 0.1, 0.6).status == "allow"
    assert child_order_rule(2_251, 100_000, 45_000, 0.1, 0.6).codes == ["DISPLAYED_SIZE_5PCT"]
    assert child_order_rule(100, 100_000, 45_000, 0.61, 0.6).codes == ["SECTOR_CONCENTRATION"]


def test_safe_fallback_is_rechecked_and_passes() -> None:
    assert safe_fallback_quantity(100_000, 45_000) == 2_250
    cases = {name: (qty, result) for name, qty, result in demo_child_orders()}
    assert cases["oversized child"][1].codes == ["PARENT_FRACTION_15PCT", "DISPLAYED_SIZE_5PCT",
                                                 "SECTOR_CONCENTRATION"]
    assert cases["safe fallback"][0] == 2_250 and cases["safe fallback"][1].status == "allow"
    assert cases["crowded sector"][1].codes == ["SECTOR_CONCENTRATION"]


def test_specification_and_outcomes_as_printed() -> None:
    assert list(SHIELD_SPEC) == ["Rule name", "Policy source", "Input fields", "Computation", "Threshold",
                                 "Output", "Test cases", "Owner", "Exception path", "Logging"]
    assert SHIELD_SPEC["Output"] == "Reject with reason code RESTRICTED_ISSUER"
    assert len(SHIELD_OUTCOMES) == 5
    assert {status for status, _ in SHIELD_OUTCOMES.values()} == {"allow", "escalate", "reject"}


def test_the_five_printed_test_cases_pass() -> None:
    results = spec_test_cases()
    assert [case for case, _, _ in results] == [c.strip().lower() for c in SHIELD_SPEC["Test cases"].split(",")]
    assert all(expected == observed for _, expected, observed in results)


def test_no_agent_override_and_case_management_exception_path() -> None:
    with_override = restricted_issuer_rule("GME", ISSUER_OF, LISTING, 10, override_requested=True)
    assert with_override == restricted_issuer_rule("GME", ISSUER_OF, LISTING, 10)
    assert with_override.exception_path == "case-management"
    assert restricted_issuer_rule("AAPL", ISSUER_OF, LISTING, 11).status == "allow"


def test_fail_closed() -> None:
    assert child_order_rule(1_000, 100_000, None, 0.1, 0.6).codes == ["MISSING_INPUT"]
    assert child_order_rule(1_000, 100_000, 45_000, float("nan"), 0.6).codes == ["MISSING_INPUT"]
    assert child_order_rule(0, 100_000, 45_000, 0.1, 0.6).status == "reject"
    assert restricted_issuer_rule("AAPL", ISSUER_OF, LISTING, 12).codes == ["RESTRICTED_LIST_STALE"]
    assert restricted_issuer_rule("ZZZZ", ISSUER_OF, LISTING, 10).codes == ["SYMBOL_UNMAPPED"]


def test_deterministic() -> None:
    assert spec_test_cases() == spec_test_cases()
    assert demo_child_orders() == demo_child_orders()
