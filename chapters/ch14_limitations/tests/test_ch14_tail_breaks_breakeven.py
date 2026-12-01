"""Tests for ex04: the text's ratios, tails that move at a fixed p, and the portfolio rule failing closed."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from agentic_spine import make_base_portfolio
from chapters.ch14_limitations import ex04_tail_breaks_breakeven as ex04


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return ex04.breakeven_table()


def test_text_numbers() -> None:
    assert ex04.P_SUCCESS == 0.99 and ex04.STO_COST_RATIO == 0.10
    assert 1.0 / ex04.EPS == pytest.approx(100.0)
    assert ex04.EPS ** 2 == pytest.approx(1e-4) and ex04.EPS == pytest.approx(1e-2)


def test_shared_prior_turns_eps_squared_into_eps() -> None:
    assert ex04.joint_failure(False) == pytest.approx(1e-4, abs=3e-5)
    assert ex04.joint_failure(True) == pytest.approx(1e-2, abs=3e-4)


def test_mean_loss_is_fixed_by_p_and_matches_the_analytic_value(table: pd.DataFrame,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    unit, size, index = ex04.market_loss_per_dollar(), ex04.ERROR_TRADE.notional_value, ex04.SIZE_INDEX
    n_eps = ex04.N_AGENTS * ex04.N_STEPS * ex04.EPS
    expected = n_eps * size * unit.mean()  # E[L] = (failing actions a year) x E[size] x E[loss per dollar]
    assert ex04.expected_loss(unit, False) == pytest.approx(expected)
    fine = 3 * ex04.FINE_SCALE  # E[fine] = scale a / (a - 1) at a = FINE_INDEX = 1.5
    assert ex04.expected_loss(unit, True) == pytest.approx(expected + n_eps * ex04.Q_REG * fine)
    # The naive row has finite variance: its simulated E[L] lies within four standard errors.
    naive = ex04.annual_losses(unit, False, False, False)
    assert table["E[L]"].iloc[0] == naive.mean()
    assert abs(naive.mean() - expected) < 4 * naive.std(ddof=1) / np.sqrt(naive.size)
    # A Pareto size of index 1.5 has infinite variance, so one run's E[L] has no standard error. Its mean is checked
    # through its law instead: support from x_m = size (a - 1) / a, and E[log(S / x_m)] = 1 / a.
    draws = ex04.pareto(np.random.default_rng(ex04.DEFAULT_SEED), size, index, 1_000_000)
    x_m = size * (index - 1.0) / index
    assert draws.min() >= x_m
    assert abs(np.log(draws / x_m).mean() - 1.0 / index) < 4 * (1.0 / index) / np.sqrt(draws.size)
    # The sample mean of such a law can overshoot by any amount but undershoots only a little (light left tail).
    assert (table["E[L]"].iloc[1:3] > 0.85 * expected).all()
    # With each size replaced by its mean (conditioning on everything else), both Pareto rows have finite variance
    # and the naive row's E[L]: neither a heavy-tailed size nor a shared prior moves the mean.
    monkeypatch.setattr(ex04, "pareto", lambda rng, mean, index, n: np.full(n, mean))
    for shared in (False, True):
        losses = ex04.annual_losses(unit, True, shared, False)
        assert abs(losses.mean() - expected) < 4 * losses.std(ddof=1) / np.sqrt(losses.size), shared


def test_each_condition_raises_the_tail_and_delta_c(table: pd.DataFrame) -> None:
    quantile = table[f"q{ex04.QUANTILE:g}(L)"]
    assert quantile.is_monotonic_increasing and quantile.is_unique
    assert table["Delta C"].is_monotonic_increasing and table["Delta C"].is_unique


def test_margin_is_the_break_even_inequality(table: pd.DataFrame) -> None:
    expected = ex04.C_DET - (ex04.STO_COST_RATIO * ex04.C_DET + table["Delta C"])
    assert np.allclose(table["margin"], expected, rtol=0, atol=1e-6)


def test_naive_delta_c_matches_independent_arithmetic(table: pd.DataFrame) -> None:
    # Compound binomial over the same severity pool: E[L] = n eps E[S], Var L = n eps E[S^2] - n eps^2 E[S]^2.
    n, size = ex04.N_AGENTS * ex04.N_STEPS, ex04.ERROR_TRADE.notional_value
    pool = ex04.market_loss_per_dollar() * size
    mean = n * ex04.EPS * pool.mean()
    sd = np.sqrt(n * ex04.EPS * (pool ** 2).mean() - n * ex04.EPS ** 2 * pool.mean() ** 2)
    expected = ex04.C_AUDIT + ex04.COST_OF_CAPITAL * norm.ppf(0.995) * sd + mean
    assert table["Delta C"].iloc[0] == pytest.approx(expected, rel=0.005)
    # Closed form with the spine's TSLA volatility: E[max(X, 0)] = sigma / sqrt(2 pi) for X ~ N(0, sigma^2).
    portfolio = make_base_portfolio()
    i = portfolio.symbols.index("TSLA")
    sigma = np.sqrt(portfolio.covariance_matrix[i][i]) * size
    assert table["E[L]"].iloc[0] == pytest.approx(n * ex04.EPS * sigma / np.sqrt(2 * np.pi), rel=0.03)


@pytest.mark.parametrize("mean, se, positive, expected", [
    (410_000.0, 0.0, 60, "stochastic"),
    (-190_000.0, 0.0, 0, "deterministic"),
    (17_836.0, 2_610.0, 55, "stochastic on average"),
    (-17_836.0, 2_610.0, 5, "deterministic on average"),
    (4_000.0, 2_610.0, 31, "not distinguishable"),
    (-4_000.0, 2_610.0, 29, "not distinguishable"),
    (5_221.0, 2_610.0, 59, "stochastic on average"),
    (5_219.0, 2_610.0, 59, "not distinguishable"),
])
def test_verdict_rule_branches(mean: float, se: float, positive: int, expected: str) -> None:
    assert ex04.verdict(mean, se, positive, 60) == expected


@pytest.mark.parametrize("seed", [ex04.DEFAULT_SEED, 1, 2])
def test_printed_verdicts_and_ratio_hold_across_seeds(seed: int) -> None:
    table = ex04.breakeven_table(seed)
    assert table["verdict"].tolist() == ["stochastic"] * 3 + ["stochastic on average"]
    replicates = table[f"> 0 in {ex04.SEED_REPLICATES}"]
    assert (replicates.iloc[:3] == ex04.SEED_REPLICATES).all() and 0 < replicates.iloc[-1] < ex04.SEED_REPLICATES
    last_mean, last_se = table[f"mean of {ex04.SEED_REPLICATES}"].iloc[-1], table["s.e."].iloc[-1]
    assert last_mean - 2 * last_se > 0
    assert 3.5 < table["Delta C"].iloc[-1] / table["Delta C"].iloc[0] < 4.6
    assert table["Delta C"].is_monotonic_increasing


def test_replicate_mean_and_standard_error_are_computed_from_the_re_simulations(table: pd.DataFrame) -> None:
    unit_loss = ex04.market_loss_per_dollar()
    margins = np.array([ex04.C_DET - (ex04.STO_COST_RATIO * ex04.C_DET + ex04.delta_c(
        ex04.annual_losses(unit_loss, True, True, True, [ex04.DEFAULT_SEED, r]), False)[2])
        for r in range(1, ex04.SEED_REPLICATES + 1)])
    assert table[f"mean of {ex04.SEED_REPLICATES}"].iloc[-1] == pytest.approx(margins.mean())
    assert table["s.e."].iloc[-1] == pytest.approx(margins.std(ddof=1) / np.sqrt(ex04.SEED_REPLICATES))
    assert table[f"> 0 in {ex04.SEED_REPLICATES}"].iloc[-1] == int((margins > 0).sum())


def _task(**overrides: object) -> ex04.TaskProfile:
    return ex04.TaskProfile(name="t", **{**ex04.BASELINE_FLAGS, **overrides})


def test_portfolio_rule_poles_and_middle_band() -> None:
    assert ex04.route(_task())[0] == "stochastic"
    assert ex04.route(_task(reversible=False)) == ("deterministic_authority", "irreversible")
    assert ex04.route(_task(correlated_failures=True))[0] == "deterministic_authority"
    middle = _task(failures_observable=False, autonomy_budget_id="ab-01", residual_risk_owner="risk-owner-01")
    assert ex04.route(middle)[0] == "budgeted_stochastic"


def test_deterministic_pole_wins_over_a_budget() -> None:
    task = _task(regulated=True, autonomy_budget_id="ab-01", residual_risk_owner="risk-owner-01")
    assert ex04.route(task)[0] == "deterministic_authority"


@pytest.mark.parametrize("overrides", [
    {"failures_observable": False},
    {"failures_observable": False, "autonomy_budget_id": "ab-01"},
    {"failures_observable": False, "residual_risk_owner": "risk-owner-01"},
])
def test_middle_band_without_budget_and_owner_is_rejected(overrides: dict) -> None:
    assert ex04.route(_task(**overrides))[0] == "reject"


def test_blank_budget_or_owner_is_not_a_budget_or_owner() -> None:
    blank = _task(failures_observable=False, autonomy_budget_id="  ", residual_risk_owner="\t")
    assert ex04.route(blank)[0] == "reject"


def test_incomplete_profile_fails_closed() -> None:
    decision, reason = ex04.route(ex04.TaskProfile(name="t", reversible=True))
    assert decision == "reject" and "incomplete profile" in reason


def test_exception_in_the_rule_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_args: object, **_kwargs: object) -> dict:
        raise RuntimeError("profile store unavailable")

    monkeypatch.setattr(ex04.TaskProfile, "model_dump", boom)
    decision, reason = ex04.route(_task())
    assert decision == "reject" and "RuntimeError" in reason


def test_illustrative_tasks_and_determinism(table: pd.DataFrame) -> None:
    assert [ex04.route(t)[0] for t in ex04.TASKS] == [
        "stochastic", "deterministic_authority", "deterministic_authority",
        "budgeted_stochastic", "reject", "reject",
    ]
    pd.testing.assert_frame_equal(table, ex04.breakeven_table())
