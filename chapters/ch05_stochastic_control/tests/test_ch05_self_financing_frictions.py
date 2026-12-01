"""Tests for ex03: the self-financing recursions and cost forms of Chapter 5."""
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from chapters.ch05_stochastic_control import ex03_self_financing_frictions as ex


@pytest.mark.parametrize("model", ex.COST_MODELS)
def test_wealth_increment_identity_holds_each_step(model: str) -> None:
    led = ex.run_ledger(model)
    B, W, C, S, q = led["B"], led["W"], led["C"], led["S"], led["q"]
    lhs = np.diff(W)
    rhs = ex.R_F * B[:-1] + np.sum(q[:-1] * np.diff(S, axis=0), axis=1) - C[1:]
    np.testing.assert_allclose(lhs, rhs, rtol=0, atol=1e-6)
    assert W[-1] - W[0] == pytest.approx(np.sum(rhs), abs=1e-3)


def test_cost_forms_match_the_printed_formulas() -> None:
    u, S = np.array([1_000.0, -2_000.0]), np.array([100.0, 50.0])
    assert ex.cost("proportional", u, S) == pytest.approx(ex.C_PROP * (1_000 * 100 + 2_000 * 50))
    assert ex.cost("quadratic", u, S) == pytest.approx(0.5 * ex.LAMBDA_QUAD * (1_000**2 + 2_000**2))
    assert ex.cost("power_law", u, S) == pytest.approx(ex.ETA_POW * (1_000**1.5 + 2_000**1.5))
    assert ex.cost("transient", u, S) == 0.0


def test_transient_impact_is_the_kernel_sum() -> None:
    unimpacted, q = ex.market_and_strategy()
    u = np.diff(q, axis=0, prepend=q[:1])
    S = ex.run_ledger("transient")["S"]
    t = 40
    kernel = ex.KAPPA_TRANSIENT * np.exp(-(t - np.arange(t + 1)) / ex.TAU_TRANSIENT)
    np.testing.assert_allclose(S[t] - unimpacted[t], kernel @ u[: t + 1], rtol=1e-12)


@pytest.fixture(scope="module")
def paths() -> dict[str, Any]:
    return ex.edge_over_paths()


def test_edge_before_costs_is_gone_after_costs(paths: dict[str, Any]) -> None:
    # Profitable before costs: the closed form is many standard errors above zero and agrees with the paths.
    se = paths["sd"] / np.sqrt(ex.N_PATHS)
    assert paths["expected"] == ex.expected_edge() > 10 * se
    assert abs(paths["mean"] - paths["expected"]) < 5 * se
    # Untradeable after them: in expectation no cost form leaves 5% of the edge. Proportional costs barely vary
    # with the path (a flip every other day); the others scale with shares held, so they are bounded below and
    # skewed up, and their mean over the paths can overshoot but not fall far short.
    assert set(paths["left"]) == set(ex.COST_MODELS[1:])
    for model, (left, _) in paths["left"].items():
        assert left < 0.05, model
    left, se_left = paths["left"]["proportional"]
    assert left + 4 * se_left < 0.05


def test_every_true_ledger_reconciles() -> None:
    for row in ex.cost_comparison():
        assert row["status"] == "allow" and row["max_residual"] < ex.RESIDUAL_TOL


def test_reconciliation_fails_closed() -> None:
    tampered = ex.reconcile(ex.tampered_ledger(t_bad=100))
    assert (tampered.status, tampered.first_bad_t) == ("reject", 100)
    rows = ex.ledger_rows(ex.run_ledger("quadratic"))
    rows[-1]["prices"][0] = float("nan")
    last = ex.reconcile(rows)
    assert last.status == "reject" and "ValueError" in last.reason
    rows = ex.ledger_rows(ex.run_ledger("quadratic"))
    del rows[3]["cost"]
    missing = ex.reconcile(rows)
    assert missing.status == "reject" and "ValidationError" in missing.reason


def test_deterministic() -> None:
    assert ex.cost_comparison() == ex.cost_comparison()
    assert ex.edge_over_paths(2) == ex.edge_over_paths(2)
