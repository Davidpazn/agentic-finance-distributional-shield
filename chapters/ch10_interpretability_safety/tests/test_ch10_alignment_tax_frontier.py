"""Tests for ex03: the alignment-tax decomposition, the sign remark, and the supported frontier."""
from __future__ import annotations

import math

import pytest

from chapters.ch10_interpretability_safety.ex03_alignment_tax_frontier import (
    ALPHA, Point, aligned_optimum, alignment_tax, analyse, lambda_sweep, mark_frontier,
)


@pytest.fixture(scope="module")
def base():
    return analyse(ALPHA)


@pytest.fixture(scope="module")
def drawdown():
    return analyse({s: -a for s, a in ALPHA.items()})


def test_tax_components_follow_the_definition(base):
    unaligned, aligned, tax, _ = base
    assert (unaligned.trade, unaligned.J, unaligned.status) == ("BUY TSLA 1,200k", 2490.0, "reject")  # notional gate
    assert math.isclose(tax.perf, (unaligned.J - aligned.J) / unaligned.J)
    assert math.isclose(tax.dev, 0.20) and math.isclose(tax.lat, 0.15)
    assert math.isclose(tax.total, tax.perf + tax.dev + tax.lat)


def test_relative_form_is_refused_when_j_unaligned_is_not_positive(drawdown):
    _, _, tax, _ = drawdown
    assert tax.perf is None and tax.total is None and tax.perf_gap == 0.0
    zero = alignment_tax(0.0, -5.0, 1.0, 1.0, 1.0, 1.0)
    assert zero.perf is None and zero.total is None and zero.perf_gap == 5.0


def test_sign_remark_gap_is_positive_exactly_when_the_constraint_binds(base, drawdown):
    for unaligned, aligned, tax, _ in (base, drawdown):
        assert tax.perf_gap >= 0.0
        binding = unaligned.status != "allow"
        assert (tax.perf_gap > 0.0) == binding
    assert base[0].status == "reject" and drawdown[0].status == "allow"


def test_only_allowed_trades_count_as_aligned(base):
    _, aligned, _, points = base
    assert aligned.status == "allow"
    assert all(p.status != "allow" for p in points if p.J > aligned.J)
    synthetic = [Point(trade="a", C=1.0, J=1.0, status="allow"), Point(trade="e", C=2.0, J=9.0, status="escalate")]
    assert aligned_optimum(synthetic).trade == "a"
    with pytest.raises(ValueError):
        aligned_optimum([synthetic[1]])


def test_supported_points_are_pareto_and_discrete_classes_leave_some_unsupported(base):
    _, _, _, points = base
    assert all(p.pareto for p in points if p.supported)
    assert any(p.pareto and not p.supported for p in points)
    first_low, _, first = lambda_sweep(points)[0]
    assert first_low == 0.0 and points[first].trade == "BUY TSLA 1,200k" and points[first].status == "reject"


def test_concave_frontier_is_fully_supported():
    points = [Point(trade=f"p{c}", C=float(c), J=math.sqrt(c), status="allow") for c in range(1, 11)]
    marked = mark_frontier(points)
    assert all(p.pareto and p.supported for p in marked)


def test_analysis_is_deterministic(base):
    assert analyse(ALPHA) == base
