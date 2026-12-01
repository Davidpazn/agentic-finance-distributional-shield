"""ex02: decision impact over glamour, aggregate risk through shared services, fail-closed inventory."""
from __future__ import annotations

from chapters.ch13_model_risk_sr26.ex02_materiality_aggregate_risk import (
    REGISTERED_SERVICES,
    Tier,
    dependency_view,
    inventory_problems,
    materiality_tier,
    synthetic_inventory,
)


def _by_id() -> dict:
    return {w.workflow_id: w for w in synthetic_inventory()}


def test_simple_component_that_moves_money_outranks_glamorous_one() -> None:
    inv = _by_id()
    assert materiality_tier(inv["wf-shield-gates"])[0] == Tier.CRITICAL
    assert materiality_tier(inv["wf-meeting-notes"])[0] == Tier.LOW


def test_sophistication_carries_zero_weight() -> None:
    for w in synthetic_inventory():
        for label in ("if-then rules", "frontier LLM", "deep ensemble"):
            assert materiality_tier(w.model_copy(update={"sophistication": label})) == materiality_tier(w)


def test_each_aggravating_driver_raises_the_tier_by_one_step() -> None:
    notes = _by_id()["wf-meeting-notes"]
    for update in ({"reversible": False}, {"fast_propagation": True}, {"independent_fallback": False}):
        assert materiality_tier(notes.model_copy(update=update))[0] == Tier.MODERATE, update


def test_exposure_and_purpose_set_the_base_tier() -> None:
    notes = _by_id()["wf-meeting-notes"]
    assert materiality_tier(notes.model_copy(update={"exposure": Tier.HIGH}))[0] == Tier.HIGH
    assert materiality_tier(notes.model_copy(update={"purpose": Tier.HIGH}))[0] == Tier.HIGH


def test_shared_entitlements_are_material_although_no_user_is() -> None:
    rows = {r.dependency: r for r in dependency_view(synthetic_inventory())}
    entitlements = rows["svc-entitlements"]
    assert entitlements.max_dependent_tier == Tier.MODERATE and entitlements.material_dependents == 0
    assert entitlements.aggregate_tier == Tier.HIGH and entitlements.escalate


def test_one_dependency_impairing_several_material_workflows_escalates() -> None:
    rows = {r.dependency: r for r in dependency_view(synthetic_inventory())}
    assert rows["corpus-research"].material_dependents == 2 and rows["corpus-research"].escalate
    assert rows["svc-positions"].escalate


def test_shared_foundation_model_escalates_on_fan_out() -> None:
    vendor = {r.dependency: r for r in dependency_view(synthetic_inventory())}["vendor-llm-a"]
    assert (len(vendor.dependents), vendor.material_dependents, vendor.escalate) == (4, 1, True)


def test_escalation_is_monotone_in_dependents() -> None:
    rows = dependency_view(synthetic_inventory())
    for small in rows:
        for large in rows:
            if small.escalate and set(large.dependents) >= set(small.dependents):
                assert large.escalate, (small.dependency, large.dependency)


def test_one_critical_and_many_low_dependents_escalate() -> None:
    inv = _by_id()
    users = [inv["wf-hedge-agent"]] + [inv["wf-meeting-notes"].model_copy(update={"workflow_id": f"wf-low-{i:02d}"})
                                       for i in range(20)]
    shared = [w.model_copy(update={"depends_on": ["svc-shared"]}) for w in users]
    assert dependency_view(shared)[0].escalate


def test_missing_driver_fails_closed_to_critical() -> None:
    notes = _by_id()["wf-meeting-notes"].model_copy(update={"exposure": None})
    tier, note = materiality_tier(notes)
    assert tier == Tier.CRITICAL
    assert note == "ValueError: missing input: exposure"


def test_inventory_without_owner_or_registered_service_is_not_fit() -> None:
    inv = synthetic_inventory()
    assert inventory_problems(inv, REGISTERED_SERVICES) == []
    inv[0] = inv[0].model_copy(update={"owner": None, "depends_on": ["svc-unknown"]})
    assert inventory_problems(inv, REGISTERED_SERVICES) == [
        "wf-meeting-notes: no owner", "wf-meeting-notes: unregistered dependency svc-unknown"]


def test_views_are_deterministic() -> None:
    first = [r.model_dump() for r in dependency_view(synthetic_inventory())]
    assert first == [r.model_dump() for r in dependency_view(synthetic_inventory())]
