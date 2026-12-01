"""Tests for ex04: the Almgren-Chriss benchmark, the two reward forms, and the fail-closed gate."""
from __future__ import annotations

import math

import numpy as np
import pytest

from chapters.ch06_rl_for_llm_agents import ex04_benchmark_recovery_gate as ex04
from chapters.ch06_rl_for_llm_agents.ex04_benchmark_recovery_gate import (
    CHECKPOINT_EVERY,
    CONVERGENCE_CHECKPOINTS,
    CONVERGENCE_TOL,
    GATE_MAX_DEVIATION,
    HORIZON_HOURS,
    KAPPA,
    N_STEPS,
    X0,
    TrainingResult,
    ac_schedule,
    benchmark_recovery_gate,
    deviation_over_x0,
    exec_reward,
    exec_reward_as_printed,
    grid_optimum,
    run,
    train,
)

VERDICTS = {verdict.reward_form: verdict for verdict in run()}


def test_gate_uses_the_texts_numbers() -> None:
    assert (GATE_MAX_DEVIATION, CONVERGENCE_TOL, CONVERGENCE_CHECKPOINTS) == (0.02, 1e-3, 5)
    assert (X0, HORIZON_HOURS) == (100_000.0, 2.0)


def test_gate_boundary_at_two_percent(monkeypatch: pytest.MonkeyPatch) -> None:
    converged = TrainingResult(np.ones(N_STEPS - 1), True, 200, np.zeros(N_STEPS + 1))
    monkeypatch.setattr(ex04, "deviation_over_x0", lambda inventory, kappa: 0.02)
    assert benchmark_recovery_gate("at", converged, KAPPA).status == "allow"
    monkeypatch.setattr(ex04, "deviation_over_x0", lambda inventory, kappa: 0.02 + 1e-9)
    assert benchmark_recovery_gate("above", converged, KAPPA).status == "reject"


def test_deviation_uses_the_absolute_gap() -> None:
    t = np.linspace(0.0, HORIZON_HOURS, N_STEPS + 1)
    amplitude = 0.05
    crossing = ac_schedule(X0, KAPPA, HORIZON_HOURS, t) + amplitude * X0 * np.sin(2 * np.pi * t / HORIZON_HOURS)
    deviation = deviation_over_x0(crossing, KAPPA)
    assert math.isclose(deviation, 2 * amplitude / np.pi, rel_tol=0.01)  # a signed gap would integrate to 0
    verdict = benchmark_recovery_gate("crossing", TrainingResult(np.ones(N_STEPS - 1), True, 200, crossing), KAPPA)
    assert verdict.status == "reject"


def test_ac_schedule_solves_its_euler_lagrange_equation() -> None:
    t = np.linspace(0.0, HORIZON_HOURS, 2_001)
    x = ac_schedule(X0, KAPPA, HORIZON_HOURS, t)
    assert math.isclose(x[0], X0) and abs(x[-1]) < 1e-6
    h = t[1] - t[0]
    second = (x[2:] - 2 * x[1:-1] + x[:-2]) / h ** 2
    assert np.allclose(second, KAPPA ** 2 * x[1:-1], rtol=1e-5)


def test_printed_and_consistent_rewards_differ_by_dt_on_the_impact_term() -> None:
    dt = HORIZON_HOURS / N_STEPS
    u, q = np.array(40_000.0), np.array(60_000.0)
    assert math.isclose(float(exec_reward_as_printed(u, 0 * q, dt)), float(exec_reward(u, 0 * q, dt)) / dt)
    assert math.isclose(float(exec_reward_as_printed(0 * u, q, dt)), float(exec_reward(0 * u, q, dt)))


def test_exact_grid_optimum_recovers_ac_only_for_the_time_step_consistent_reward() -> None:
    assert deviation_over_x0(grid_optimum(exec_reward), KAPPA) < 0.001
    assert deviation_over_x0(grid_optimum(exec_reward_as_printed), KAPPA) > 0.10


def test_learned_policy_passes_and_printed_reward_is_halted() -> None:
    consistent, printed = VERDICTS["time-step consistent"], VERDICTS["as printed"]
    assert consistent.converged and consistent.deviation_over_x0 <= GATE_MAX_DEVIATION
    assert consistent.status == "allow" and consistent.action == "proceed_to_richer_simulator"
    assert printed.converged and printed.deviation_over_x0 > GATE_MAX_DEVIATION
    assert printed.status == "reject" and printed.action == "halt_and_audit"


def test_convergence_needs_five_consecutive_stable_checkpoints() -> None:
    too_short = CHECKPOINT_EVERY * (CONVERGENCE_CHECKPOINTS + 1) - 1
    training = train(exec_reward, max_iterations=too_short)
    assert not training.converged
    verdict = benchmark_recovery_gate("time-step consistent", training, KAPPA)
    assert verdict.status == "reject" and verdict.action == "halt_and_audit"


def test_gate_fails_closed() -> None:
    nan_path = TrainingResult(np.ones(N_STEPS - 1), True, 200, np.full(N_STEPS + 1, np.nan))
    assert benchmark_recovery_gate("nan", nan_path, KAPPA).status == "reject"
    broken = TrainingResult(np.ones(N_STEPS - 1), True, 200, np.ones(3))
    verdict = benchmark_recovery_gate("broken", broken, KAPPA)
    assert verdict.status == "reject" and "ValueError" in verdict.reason


def test_deterministic_with_content_derived_row_ids() -> None:
    again = {verdict.reward_form: verdict for verdict in run()}
    assert again == VERDICTS
    assert len({verdict.row_id for verdict in VERDICTS.values()}) == 2
