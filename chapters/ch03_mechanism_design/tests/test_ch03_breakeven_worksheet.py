"""Tests for ex07: the worked calibration table, break-even values, refined inequality and legal term."""
from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from chapters.ch03_mechanism_design import ex07_breakeven_worksheet as ex

BY_NAME = {w.workflow: w for w in ex.CALIBRATION}


def test_calibration_margins_and_signs():
    assert [ex.margin(w) for w in ex.CALIBRATION] == [6, 2, 1, -16, -20]
    assert [ex.assess(w.model_dump()).verdict for w in ex.CALIBRATION] == \
        ["stochastic admissible"] * 3 + ["deterministic substitute"] * 2


def test_decision_labels_are_carried_as_printed():
    assert [w.book_decision for w in ex.CALIBRATION] == [
        "LLM boundary admissible", "LLM draft, human sign-off", "LLM assist only",
        "deterministic core", "stop; dual-control workflow",
    ]


def test_breakeven_values():
    triage = BY_NAME["Settlement-exception triage"]
    assert [ex.breakeven_value(triage, e) for e in ex.ENTRIES] == [8, 4, 4, 1, 3]
    for name, c_det in (("Smart order routing", 22), ("Treasury cash movement", 25)):
        w = BY_NAME[name]
        assert [ex.breakeven_value(w, e) for e in ex.ENTRIES] == [c_det, None, None, None, None]
        assert ex.margin(w.model_copy(update={"c_det": c_det})) == 0


def test_margin_zero_keeps_the_deterministic_substitute():
    tie = dict(workflow="w", c_det=6.0, c_sto=2.0, c_audit=2.0, c_hedge=1.0, c_legal=1.0)
    assert ex.assess(tie) == ("w", 0.0, "deterministic substitute", "margin not positive")  # the inequality is strict


def test_refined_inequality_flips_only_beyond_the_deterministic_tail_charge():
    sor = BY_NAME["Smart order routing"]
    assert ex.det_tail_to_flip(sor) == 16
    assert ex.refined_margin(sor, ex.DeterministicLiability(p_det=0.0, l_det=0.0)) == ex.margin(sor)
    at_flip = ex.assess(sor.model_dump(), {"p_det": 0.02, "l_det": 800.0})  # p_det L_det = 16: equality
    assert at_flip.margin == pytest.approx(0.0) and at_flip.verdict == "deterministic substitute"
    beyond = ex.assess(sor.model_dump(), {"p_det": 0.03, "l_det": 800.0})
    assert beyond.margin == pytest.approx(8.0) and beyond.verdict == "stochastic admissible"


@pytest.mark.parametrize("liability", [
    {"p_det": 5.0, "l_det": 800.0}, {"p_det": math.nan, "l_det": 800.0}, {"p_det": True, "l_det": 800.0},
    {"p_det": 0.03}, {"p_det": 0.03, "l_det": -800.0},
])
def test_invalid_deterministic_liability_fails_closed(liability):
    a = ex.assess(BY_NAME["Smart order routing"].model_dump(), liability)
    assert (a.verdict, a.reason) == ("deterministic substitute", "failed closed on ValidationError")


def test_proxy_is_the_special_case_of_the_stylized_legal_term():
    for care_met in (True, False):
        stylized = ex.legal_cost_stylized(ex.LegalInputs(p_f=0.02, l_f=200.0, chi_care=0.0 if care_met else 1.0,
                                                         p_r=0.01, l_r=200.0))
        proxy = ex.ProxyInputs(p_sto=0.02, q_sto=0.01, loss=200.0, care_met=care_met)
        assert ex.legal_cost_proxy(proxy) == pytest.approx(stylized)
    x = ex.LegalInputs(p_f=0.02, l_f=200.0, chi_care=0.3, p_r=0.01, l_r=800.0, c_defense=0.5, c_remediation=0.5)
    assert ex.legal_cost_stylized(x) == pytest.approx(4.0 + 2.4 + 1.0)


@pytest.mark.parametrize("kwargs", [
    dict(p_sto=0.02, q_sto=-1.0, loss=200.0, care_met=True), dict(p_sto=1.5, q_sto=0.01, loss=200.0, care_met=True),
    dict(p_sto=0.02, q_sto=0.01, loss=math.nan, care_met=True), dict(p_sto=0.02, q_sto=0.01, loss=200.0, care_met="yes"),
])
def test_invalid_legal_inputs_raise_instead_of_pricing(kwargs):
    with pytest.raises(ValidationError):
        ex.ProxyInputs(**kwargs)


@pytest.mark.parametrize("raw, error", [
    ({"workflow": "w", "c_det": 10.0, "c_sto": 1.0}, "ValidationError"),
    ({**BY_NAME["Smart order routing"].model_dump(), "c_hedge": -8.0}, "ValidationError"),
    ({**BY_NAME["Research ingestion from filings"].model_dump(), "c_legal": math.nan}, "ValidationError"),
    ({**BY_NAME["Research ingestion from filings"].model_dump(), "c_latency": 1.0}, "ValidationError"),
    ("12, 3, 2, 0, 1", "ValidationError"),
    ({**BY_NAME["Research ingestion from filings"].model_dump(), "c_det": "12"}, "ValidationError"),
    ({**BY_NAME["Research ingestion from filings"].model_dump(), "c_det": True}, "ValidationError"),
])
def test_invalid_worksheet_fails_closed_to_the_deterministic_substitute(raw, error):
    a = ex.assess(raw)
    assert (a.verdict, a.reason) == ("deterministic substitute", f"failed closed on {error}")


def test_deterministic():
    assert [ex.assess(w.model_dump()) for w in ex.CALIBRATION] == [ex.assess(w.model_dump()) for w in ex.CALIBRATION]
