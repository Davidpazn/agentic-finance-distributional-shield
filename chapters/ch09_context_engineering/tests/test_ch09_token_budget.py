"""Tests for ex04: Propositions (Water-Filling) and (Dynamic allocation regret bound), and the budget arithmetic."""
from __future__ import annotations

import numpy as np
import pytest

from chapters.ch09_context_engineering.ex04_token_budget import (
    ALPHA, BETA, B_TOTAL, FLOORS, TIGHT_B_TOTAL, numerical_optimum, online_regret, project,
    value_of_first_fifth, water_fill, worked_numbers,
)


@pytest.mark.parametrize("seed", range(5))
def test_water_filling_matches_a_numerical_solver_with_beta_and_floors(seed: int) -> None:
    rng = np.random.default_rng(seed)
    alpha, beta = rng.uniform(0.1, 1.0, 5), rng.uniform(0.0, 500.0, 5)
    floors = rng.uniform(100.0, 2_000.0, 5)
    b = water_fill(alpha, beta, floors, 10_000.0)
    assert b.sum() == pytest.approx(10_000.0, abs=1e-6)
    assert np.abs(b - numerical_optimum(alpha, beta, floors, 10_000.0)).max() < 0.5


def test_kkt_form_of_the_proposition() -> None:
    alpha = ALPHA["factual"]
    b = water_fill(alpha, BETA, FLOORS, TIGHT_B_TOTAL)
    marginal = alpha / (b + BETA)
    interior = b > FLOORS + 1e-6
    lam = marginal[interior][0]
    assert np.allclose(marginal[interior], lam)
    assert np.all(marginal[~interior] <= lam + 1e-12)
    assert b[0] == FLOORS[0]


@pytest.mark.parametrize("kind,category,share", [("factual", 4, 0.60), ("conversational", 3, 0.55), ("tool", 2, 0.50)])
def test_dynamic_shares_of_the_text_are_a_water_filling_solution(kind: str, category: int, share: float) -> None:
    b = water_fill(ALPHA[kind], BETA, FLOORS, B_TOTAL)
    assert b[category] / B_TOTAL == pytest.approx(share, abs=1e-9)


def test_zero_floors_and_offsets_give_the_proportional_split() -> None:
    alpha = ALPHA["factual"]
    assert np.allclose(water_fill(alpha, BETA, np.zeros(5), 1_000.0), [100, 100, 100, 100, 600])
    one_zero = np.array([0.0, 300.0, 300.0, 300.0, 300.0])
    assert np.allclose(water_fill(alpha, BETA, one_zero, 6_000.0), alpha * 6_000.0)
    assert np.allclose(water_fill(alpha, BETA, FLOORS, FLOORS.sum()), FLOORS)


@pytest.mark.parametrize("beta,floors,total", [
    (BETA, FLOORS, float("inf")),
    (np.array([np.nan, 0.0, 0.0, 0.0, 0.0]), FLOORS, B_TOTAL),
    (np.array([-1.0, 0.0, 0.0, 0.0, 0.0]), FLOORS, B_TOTAL),
    (BETA, np.array([-1.0, 300.0, 300.0, 300.0, 300.0]), B_TOTAL),
])
def test_non_finite_or_negative_inputs_raise(beta: np.ndarray, floors: np.ndarray, total: float) -> None:
    with pytest.raises(ValueError):
        water_fill(ALPHA["factual"], beta, floors, total)


def test_infeasible_floors_fail_closed() -> None:
    with pytest.raises(ValueError):
        water_fill(ALPHA["factual"], BETA, FLOORS, FLOORS.sum() - 1.0)
    with pytest.raises(ValueError):
        water_fill(np.array([0.5, 0.5, 0.0, 0.0, 0.0]), BETA, FLOORS, B_TOTAL)


def test_projection_is_feasible_and_fixes_feasible_points() -> None:
    y = np.array([50_000.0, -10.0, 300.0, 9_000.0, 2.0])
    b = project(y, FLOORS, B_TOTAL)
    assert np.all(b >= FLOORS) and b.sum() <= B_TOTAL + 1e-6
    feasible = FLOORS + 1_000.0
    assert np.allclose(project(feasible, FLOORS, B_TOTAL), feasible)


@pytest.fixture(scope="module")
def regret() -> dict[tuple[str, int], tuple[float, float]]:
    runs = [("ascent", 100), ("ascent", 1_000), ("ascent", 10_000), ("frozen", 1_000), ("frozen", 10_000),
            ("descent", 10_000)]
    return {(learner, horizon): online_regret(horizon, learner=learner) for learner, horizon in runs}


def test_gradient_ascent_beats_a_learner_that_never_updates(regret: dict) -> None:
    assert regret[("ascent", 1_000)][0] < 0.5 * regret[("frozen", 1_000)][0]


def test_bound_separates_ascent_from_wrong_sign_steps_at_large_t(regret: dict) -> None:
    average, bound = regret[("ascent", 10_000)]
    assert bound == pytest.approx(1.649, abs=0.001)
    assert average <= bound < regret[("descent", 10_000)][0]


def test_regret_over_sqrt_t_stays_bounded_only_for_the_learner(regret: dict) -> None:
    scaled = {h: regret[("ascent", h)][0] * np.sqrt(h) for h in (100, 1_000, 10_000)}
    assert max(scaled.values()) < 1.0
    assert regret[("frozen", 10_000)][0] * np.sqrt(10_000) > 5.0


def test_first_fifth_of_tokens_buys_most_of_the_value() -> None:
    assert value_of_first_fifth(ALPHA["factual"]) == pytest.approx(0.607, abs=0.001)


def test_worked_arithmetic() -> None:
    rows = {item: (computed, agrees) for item, _, computed, agrees in worked_numbers()}
    assert rows["trading table: total and shares"] == ("128,000; 3/1/5/4/6/9/2/69%", True)
    assert rows["fixed vs dynamic, 1M req/month"] == ("$1.0M / $0.88M (-12%)", True)
    assert rows["static window: per query / 10,000"] == ("$2.00 / $20,000", True)
    assert rows["dynamic window: 52K average"] == ("$10,400", True)
    assert rows["tokens used, static vs dynamic"] == ("58.0K vs 42.6K", False)


def test_online_allocation_is_deterministic() -> None:
    assert online_regret(200) == online_regret(200)
