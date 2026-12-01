"""Tests for ex08: obedience inequalities, the obedience gap and correlated-equilibrium existence."""
from __future__ import annotations

import math

import numpy as np
import pytest

from chapters.ch04_substrate_memory.ex08_obedience_gap import (
    PATIENCE_PRIOR,
    R_F,
    R_LS,
    R_S,
    certify,
    correlated_equilibrium,
    deviation_gains,
    kernel_rows,
    obedience_gap,
    pure_nash,
    risk_dominance_threshold,
    stage_game,
)

U1, U2 = stage_game(R_S, R_F, R_LS)


def test_example_as_printed_both_profiles_are_nash_and_fast_risk_dominates() -> None:
    assert R_S > R_F > 0 > R_LS
    assert pure_nash(U1, U2) == [("fast", "fast"), ("slow", "slow")]
    assert R_S < risk_dominance_threshold(R_F, R_LS) == 2 * R_F - R_LS


def test_obedience_gap_values() -> None:
    p = PATIENCE_PRIOR
    assert obedience_gap(np.diag([1 - p, p]), U1, U2) == 0.0
    independent = np.outer([1 - p, p], [1 - p, p])
    # Told slow, an agent gains r_F - (p r_S + (1 - p) r_LS) by deviating, with probability p.
    assert math.isclose(obedience_gap(independent, U1, U2), p * (R_F - (p * R_S + (1 - p) * R_LS)))
    p_mixed = (R_F - R_LS) / (R_S - R_LS)
    assert obedience_gap(np.outer([1 - p_mixed, p_mixed], [1 - p_mixed, p_mixed]), U1, U2) < 1e-12


def test_gap_takes_the_max_over_agents_and_sums_over_recommendations() -> None:
    agent_two_binds = np.array([[0.1, 0.5], [0.0, 0.4]])
    assert deviation_gains(agent_two_binds, U1, U2) == pytest.approx([0.5, 1.7])
    assert obedience_gap(agent_two_binds, U1, U2) == pytest.approx(1.7)
    both_recommendations_deviate = np.array([[0.05, 0.45], [0.45, 0.05]])
    assert obedience_gap(both_recommendations_deviate, U1, U2) == pytest.approx(0.65 + 2.15)


def test_welfare_extreme_correlated_equilibria_and_convexity() -> None:
    best, worst = correlated_equilibrium(U1, U2, True), correlated_equilibrium(U1, U2, False)
    assert best.tolist() == [[0.0, 0.0], [0.0, 1.0]]  # the welfare maximum is unique: (slow, slow)
    # The minimum, welfare 4, is attained on a whole edge of the polytope; pin its value, not a vertex.
    assert float((worst * (U1 + U2)).sum()) == pytest.approx(4.0)
    assert obedience_gap(worst, U1, U2) < 1e-12
    for weight in (0.25, 0.5, 0.75):
        assert obedience_gap(weight * best + (1 - weight) * worst, U1, U2) < 1e-12


@pytest.mark.parametrize("seed", range(5))
def test_existence_on_random_finite_games(seed: int) -> None:
    rng = np.random.default_rng(seed)
    u1, u2 = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
    assert obedience_gap(correlated_equilibrium(u1, u2), u1, u2) < 1e-9


def test_mock_models_shared_weights_coordinate_separate_weights_do_not() -> None:
    rows = {r["kernel"]: r for r in kernel_rows()}
    assert rows["mock LLM, shared weights z"]["P(miscoordinate)"] == 0.0
    assert rows["mock LLM, shared weights z"]["label"] == "CE"
    assert abs(rows["mock LLM, separate weights"]["P(slow,slow)"] - PATIENCE_PRIOR ** 2) < 0.02
    assert rows["mock LLM, separate weights"]["label"] == "not an equilibrium"
    assert rows["mock LLM, separate weights"]["gap"] == 0.4966  # agent 2 binds; agent 1 alone gives less
    assert rows["independent, P(slow) = 0.71"]["label"] == "0.05-CE"
    assert 0.0 < rows["independent, P(slow) = 0.71"]["gap"] <= 0.05


def test_malformed_kernel_is_not_certified() -> None:
    label, gap = certify(np.array([[0.5, 0.5], [0.5, 0.5]]), U1, U2)
    assert label == "not certified (ValueError)" and math.isnan(gap)
    assert certify(np.array([[1.0, 0.0, 0.0]]), U1, U2)[0] == "not certified (ValueError)"


def test_deterministic() -> None:
    assert kernel_rows() == kernel_rows()
