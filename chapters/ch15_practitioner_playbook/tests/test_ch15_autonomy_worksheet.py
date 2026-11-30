"""Tests for ex04: the three worksheet inequalities, the Corollary check and the p^delta reading."""
from __future__ import annotations

import math

import pytest
from pydantic import ValidationError
from scipy.stats import beta

from chapters.ch15_practitioner_playbook.ex04_autonomy_worksheet import (
    CAPITAL,
    COSTS,
    EPS_TRAJ,
    EXPANSION,
    PILOT,
    RELIABILITY,
    CapitalEvidence,
    ReliabilityEvidence,
    admissible,
    certified_reliability,
    max_horizon,
    p_delta_as_printed,
    worksheet,
)


def test_certified_reliability_is_the_one_sided_clopper_pearson_bound() -> None:
    expected = 1.0 - beta.ppf(0.95, 2, 2_999)
    assert math.isclose(certified_reliability(RELIABILITY), expected, rel_tol=1e-12)
    zero = ReliabilityEvidence(n_trials=500, m_failures=0, delta=0.05)
    assert math.isclose(certified_reliability(zero), 0.05 ** (1 / 500), rel_tol=1e-12)  # 1 - q = delta^(1/n)


def test_horizon_bound_certified_versus_as_printed() -> None:
    p_cert = certified_reliability(RELIABILITY)
    assert max_horizon(p_cert, EPS_TRAJ) == 6
    assert max_horizon(p_delta_as_printed(RELIABILITY), EPS_TRAJ) == 602
    assert 1 - p_cert ** 6 <= EPS_TRAJ < 1 - p_cert ** 7


def test_pilot_signs_off_and_expansion_fails_on_evidence() -> None:
    pilot = worksheet(PILOT, RELIABILITY, CAPITAL, COSTS, EPS_TRAJ)
    expansion = worksheet(EXPANSION, RELIABILITY, CAPITAL, COSTS, EPS_TRAJ)
    assert admissible(pilot) and not admissible(expansion)
    assert [r.holds for r in expansion] == [False, False, True, True]
    assert math.isclose(pilot[0].lhs, 1 - certified_reliability(RELIABILITY) ** 3)
    assert math.isclose(pilot[1].lhs, 3 * 400 + 5_000 * math.sqrt(3 * math.log(100) / 2))
    assert math.isclose(expansion[1].lhs, 27_992.6295609, rel_tol=1e-9)


def test_break_even_binds_only_when_the_stochastic_substrate_is_claimed_superior() -> None:
    cheap_det = COSTS.model_copy(update={"C_det": 800_000.0})
    assert not worksheet(PILOT, RELIABILITY, CAPITAL, cheap_det, EPS_TRAJ)[2].holds
    not_claimed = cheap_det.model_copy(update={"stochastic_proposed_as_superior": False})
    assert worksheet(PILOT, RELIABILITY, CAPITAL, not_claimed, EPS_TRAJ)[2].holds


def test_corollary_exclusions_are_required() -> None:
    loose = PILOT.model_copy(update={"A_irr": ["irreversible_action", "direct_capital_movement"]})
    row = worksheet(loose, RELIABILITY, CAPITAL, COSTS, EPS_TRAJ)[3]
    assert (row.holds, row.lhs) == (False, 2)


def test_fail_closed() -> None:
    with pytest.raises(ValidationError):
        ReliabilityEvidence(n_trials=10, m_failures=11, delta=0.05)
    with pytest.raises(ValidationError):
        CapitalEvidence(mu=float("nan"), b=1.0, eta=0.01, K_capital=1.0)
    broken = COSTS.model_copy(update={"C_legal": float("nan")})
    rows = worksheet(PILOT, RELIABILITY, CAPITAL, broken, EPS_TRAJ)
    assert len(rows) == 1 and rows[0].name == "worksheet failed closed on ValueError"
    assert not admissible(rows) and not admissible([])


def test_deterministic() -> None:
    assert worksheet(EXPANSION, RELIABILITY, CAPITAL, COSTS, EPS_TRAJ) == worksheet(
        EXPANSION, RELIABILITY, CAPITAL, COSTS, EPS_TRAJ)


def test_the_factor_of_one_hundred_splits_into_exponent_and_point_estimate() -> None:
    p_cert, p_hat = certified_reliability(RELIABILITY), 1 - 1 / 3_000
    assert max_horizon(p_cert ** RELIABILITY.delta, EPS_TRAJ) == 127
    assert max_horizon(p_hat, EPS_TRAJ) == 30
    assert max_horizon(p_hat ** RELIABILITY.delta, EPS_TRAJ) == 602


def test_max_horizon_fails_closed_outside_the_unit_interval() -> None:
    assert [max_horizon(p, EPS_TRAJ) for p in (0.0, -0.1, 1.0, 1.5, float("nan"))] == [0, 0, 0, 0, 0]
