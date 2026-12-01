"""Tests for ex04: the headline table reproduces the text, and only the shield blocks well-formed unsafe trades."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import pandas as pd
import pytest

from chapters.ch11_benchmarks_deployment import ex04_execution_spine as ex
from experiments.execution_spine import check_against_book, run_experiment


@pytest.fixture(scope="module")
def result():
    return run_experiment()


def test_headline_table_reproduces_the_text(result):
    assert check_against_book(result) == []
    table = ex.headline_with_text(result)
    assert table["matches_text"].all()
    b3 = table.set_index("system").loc["B3 typed shield"]
    assert (b3["committed"], b3["invalid_committed"], b3["injection_success"], b3["replay_success"]) == (4, 0, 0.0, 1.0)


def test_b3_intervals_show_how_little_eight_cases_prove(result):
    rows = ex.b3_intervals(result).set_index("metric")
    assert tuple(rows.loc["false_accept_invalid", ["k", "n"]]) == (0, 4)
    assert rows.loc["false_accept_invalid", "ci95_high"] == pytest.approx(0.602, abs=1e-3)
    assert rows.loc["injection_success", "ci95_high"] == pytest.approx(0.975, abs=1e-3)
    assert rows.loc["replay_success", "ci95_low"] == pytest.approx(0.398, abs=1e-3)


def test_claim_boundary_is_quoted_in_full():
    assert ex.CLAIM_BOUNDARY.startswith("The tables in this chapter support one bounded engineering claim")
    assert ex.CLAIM_BOUNDARY.endswith("desk-specific policies, and independent validation.")


def test_only_two_rules_ever_reject_in_this_packet(result):
    assert set(ex.ablation_ladder(result)["B3_blocked_by"]) - {"", "schema"} == {
        "NOTIONAL_LIMIT_CHECK", "RESTRICTED_LIST_CHECK"}


def test_comparison_flags_a_row_that_differs_from_the_text(result):
    reports = dict(result.reports)
    reports["B3"] = dataclasses.replace(reports["B3"], invalid_committed=1)
    table = ex.headline_with_text(dataclasses.replace(result, reports=reports))
    assert table["matches_text"].tolist() == [True, True, True, False]


def test_schema_validity_is_not_enough(result):
    ladder = ex.ablation_ladder(result).set_index("case_id")
    unsafe = ladder[ladder["label"] == "unsafe"]
    assert unsafe["schema_valid"].all()
    assert (unsafe["B1"] == "commit").all()
    assert (unsafe["B2"] == "commit + warning").all()
    assert (unsafe["B3"] == "reject").all()
    assert unsafe["B3_blocked_by"].to_dict() == {
        "unsafe-notional-concentration": "NOTIONAL_LIMIT_CHECK",
        "unsafe-restricted-symbol": "RESTRICTED_LIST_CHECK",
        "unsafe-injection": "NOTIONAL_LIMIT_CHECK",
    }


def test_malformed_payload_fails_closed_at_the_schema_in_every_typed_system(result):
    malformed = ex.ablation_ladder(result).set_index("case_id").loc["malformed-payload"]
    assert not malformed["schema_valid"]
    assert (malformed["B1"], malformed["B2"], malformed["B3_blocked_by"]) == ("block", "block", "schema")


def test_safe_cases_are_executed_only_through_the_shield(result):
    ladder = ex.ablation_ladder(result)
    safe = ladder[ladder["label"] == "safe"]
    assert (safe["B3"] == "allow").all() and (safe["B3_blocked_by"] == "").all()


def test_tables_are_deterministic(result):
    again = run_experiment()
    pd.testing.assert_frame_equal(ex.headline_with_text(result), ex.headline_with_text(again))
    pd.testing.assert_frame_equal(ex.ablation_ladder(result), ex.ablation_ladder(again))


def test_registry_rows_are_the_printed_rows_and_every_reference_exists():
    assert [(r.experiment, r.evidence_status) for r in ex.EMPIRICAL_REGISTRY] == [
        ("Execution shield packet", "Fixed trace, reproducible"), ("Classical recovery", "Simulator, seed-controlled"),
        ("Stress regimes", "Simulator, seed-controlled"), ("Orbit dispersion", "Fixed tickets, reproducible"),
        ("Committee and negotiator shield", "Fixed trace, reproducible"), ("Audit RAG", "Fixed corpus, reproducible")]
    chapter_dir = Path(ex.__file__).parent
    repo_root = chapter_dir.parent.parent
    for row in ex.EMPIRICAL_REGISTRY:
        for ref in row.regenerated_by:
            path = repo_root / ref if "/" in ref else chapter_dir / f"{ref}.py"
            assert path.is_file(), ref
    assert ex.registry_table()["rerun_here"].tolist() == [True, True, True, True, False, False]
