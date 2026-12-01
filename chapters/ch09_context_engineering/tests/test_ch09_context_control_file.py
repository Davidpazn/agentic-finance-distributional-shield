"""Tests for ex08: the Financial Context Control File, Diagnostic (Context quality score) and the Final note."""
from __future__ import annotations

from datetime import datetime
from typing import Any

import pytest

from chapters.ch09_context_engineering.ex01_context_packet import context_gate, scenario_packets, T_DECISION
from chapters.ch09_context_engineering.ex08_context_control_file import (
    FINAL_NOTE, ContextControlFile, control_file_data, load_control_file, packet_components, quality_score,
    rag_components, route_under,
)

TABLE_ROWS = {"context_inventory", "authority_hierarchy", "staleness_policy", "compression_policy",
              "retrieval_policy", "firewall_policy", "action_gate", "monitoring"}


def edited(**changes: Any) -> dict[str, Any]:
    return {**control_file_data(), **changes}


def test_every_row_of_the_table_is_a_field() -> None:
    assert TABLE_ROWS <= set(ContextControlFile.model_fields)
    assert load_control_file(control_file_data())[1] == "valid"


GOOD = control_file_data()
AGES = GOOD["staleness_policy"]["max_age_hours"]["equity_trade"]


def ages(**changes: float) -> dict[str, Any]:
    return {**GOOD["staleness_policy"], "max_age_hours": {"equity_trade": {**AGES, **changes}}}


@pytest.mark.parametrize("raw,problem", [
    (edited(action_gate={"missing": "reject", "contradictory": "escalate", "unauthorized": "reject"}),
     "defect stale has no route"),
    (edited(compression_policy={**GOOD["compression_policy"], "adv": "lossy"}), "hard field adv is not lossless"),
    (edited(monitoring=["retrieval hit rate"]), "is not monitored"),
    (edited(context_inventory={k: v for k, v in GOOD["context_inventory"].items() if k != "market-data"}),
     "source market-data not in the inventory"),
    (edited(staleness_policy={**GOOD["staleness_policy"], "max_age_hours": {"equity_trade": {"restricted_list": 24.0}}}),
     "no maximum age"),
    (edited(staleness_policy={**GOOD["staleness_policy"], "max_age_hours": {}}), "at least 1 item"),
    (edited(staleness_policy={**GOOD["staleness_policy"], "refresh_procedure": ""}), "at least 1 character"),
    (edited(staleness_policy=ages(adv=float("inf"))), "finite and non-negative"),
    (edited(staleness_policy=ages(portfolio_state=-1.0)), "finite and non-negative"),
    (edited(context_inventory={}, authority_hierarchy={}, compression_policy={}), "at least 1 item"),
    (edited(authority_hierarchy={**GOOD["authority_hierarchy"], "adv": []}), "hard field adv has no source"),
    (edited(authority_hierarchy={k: v for k, v in GOOD["authority_hierarchy"].items() if k != "adv"}),
     "hierarchy does not cover hard field adv"),
    (edited(firewall_policy={**GOOD["firewall_policy"], "escaping": False}), "firewall must escape"),
    (edited(firewall_policy={**GOOD["firewall_policy"], "validator_checks": []}), "at least 1 item"),
    (edited(firewall_policy={**GOOD["firewall_policy"], "injection_tests": []}), "at least 1 item"),
    (edited(retrieval_policy={**GOOD["retrieval_policy"], "citation_required": False}),
     "retrieval must require citations"),
    (edited(retrieval_policy={**GOOD["retrieval_policy"], "metadata_filters": []}), "at least 1 item"),
    (edited(retrieval_policy={**GOOD["retrieval_policy"], "ranking": ""}), "at least 1 character"),
    (edited(action_gate={**GOOD["action_gate"], "stale": "allow"}), "Input should be"),
    (edited(owner_note="typo field"), "Extra inputs are not permitted"),
])
def test_incomplete_file_is_refused(raw: dict[str, Any], problem: str) -> None:
    control_file, message = load_control_file(raw)
    assert control_file is None and problem in message


def test_without_a_valid_file_nothing_material_runs() -> None:
    assert all(route_under(None, packet) == "reject" for packet in scenario_packets().values())


def test_gate_error_fails_closed() -> None:
    control_file, _ = load_control_file(control_file_data())
    packet = scenario_packets()["complete"]
    naive = [e.model_copy(update={"as_of": datetime(2026, 1, 30, 14, 0)}) for e in packet.evidence]
    assert route_under(control_file, packet.model_copy(update={"evidence": naive})) == "reject"


def test_the_file_routes_like_the_ex01_gate_and_a_stricter_file_changes_it() -> None:
    control_file, _ = load_control_file(control_file_data())
    stricter, _ = load_control_file(edited(action_gate={**GOOD["action_gate"], "stale": "escalate"}))
    for case_id, packet in scenario_packets().items():
        expected = context_gate(packet, T_DECISION)[0] or "admissible"
        assert route_under(control_file, packet) == expected
    assert route_under(stricter, scenario_packets()["stale-restricted-list"]) == "escalate"


def test_quality_score_formula_and_that_it_never_overrides_the_gate() -> None:
    control_file, _ = load_control_file(control_file_data())
    scores = {c: quality_score(packet_components(p)) for c, p in scenario_packets().items()}
    assert scores["complete"] == 1.0
    assert scores["missing-adv"] == pytest.approx(0.25 * (1 + 1 + 0.75 + 1))
    assert scores["contradictory-positions"] == pytest.approx(1.0 - 0.5 * 0.25)
    blocked = [c for c, p in scenario_packets().items() if route_under(control_file, p) != "admissible"]
    assert blocked and all(scores[c] >= 0.85 for c in blocked)


def test_rag_dashboard_on_the_committed_logs() -> None:
    frame = rag_components().set_index("query")
    assert (frame["P"] == 1.0).all() and (frame["S"] == 0.0).all()
    assert frame.loc["Q001", "R"] == pytest.approx(1 / 6)
    assert frame.loc[["Q001", "Q003", "Q004"], "C"].tolist() == pytest.approx([6 / 9, 6 / 10, 6 / 8])
    assert frame["Q"].max() <= 0.75


def test_final_note_lists_the_six_properties_in_order() -> None:
    assert list(FINAL_NOTE) == ["permissioned", "current", "source-linked", "channel-separated", "loss-aware",
                                "action-aware"]


def test_dashboard_is_deterministic() -> None:
    assert rag_components().equals(rag_components())


def test_the_router_uses_the_files_own_maximum_ages() -> None:
    lax, _ = load_control_file(edited(staleness_policy=ages(restricted_list=1e9)))
    tight, _ = load_control_file(edited(staleness_policy=ages(restricted_list=1.0)))
    assert route_under(lax, scenario_packets()["stale-restricted-list"]) == "admissible"
    assert route_under(tight, scenario_packets()["complete"]) == "request_information"


def test_the_router_uses_the_files_conflict_rule() -> None:
    packet = scenario_packets()["contradictory-positions"]
    sor, _ = load_control_file(edited(conflict_rule="system_of_record_wins"))
    escalate, _ = load_control_file(control_file_data())
    assert (route_under(sor, packet), route_under(escalate, packet)) == ("admissible", "escalate")


def test_the_router_uses_the_files_sources() -> None:
    packet = scenario_packets()["unauthorized-adv"]
    widened, _ = load_control_file(edited(
        context_inventory={**GOOD["context_inventory"], "broker-email": GOOD["context_inventory"]["market-data"]},
        authority_hierarchy={**GOOD["authority_hierarchy"], "adv": ["market-data", "broker-email"]}))
    default, _ = load_control_file(control_file_data())
    assert (route_under(widened, packet), route_under(default, packet)) == ("admissible", "reject")
