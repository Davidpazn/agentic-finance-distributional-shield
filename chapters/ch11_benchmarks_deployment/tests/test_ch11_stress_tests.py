"""Tests for ex07: Phase 4 stress tests, F2, and the regime table printed beside the text."""
from __future__ import annotations

import pandas as pd
import pytest

from chapters.ch11_benchmarks_deployment import ex07_stress_tests as ex

M, SEED = 1_500, 21


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    return ex.stress_table(m=M, seed=SEED)


def _row(table: pd.DataFrame, scenario: str, policy: str = "agent") -> pd.Series:
    return table[(table["scenario"] == scenario) & (table["policy"] == policy)].iloc[0]


def test_the_constraints_the_text_prints_hold_with_zero_violations_under_every_stress(table):
    assert (table["vbar_qT_violations"] == 0).all()


def test_s1_widens_shortfall_and_the_filter_sees_the_shift(table):
    nominal, s1 = _row(table, "nominal Regime 3"), _row(table, "S1 volatility x2")
    assert s1["sd_IS"] > 1.4 * nominal["sd_IS"] and s1["CVaR95"] > nominal["CVaR95"]
    assert nominal["NIS"] == pytest.approx(2.0, abs=0.15) and s1["NIS"] > 4.0


def test_s2_volume_conditioning_adapts_where_a_memorized_schedule_does_not(table):
    agent, memorized = _row(table, "S2 liquidity halved"), _row(table, "S2 liquidity halved", "memorized")
    assert agent["intensity"] < 0.85 < memorized["intensity"]
    assert agent["vs_AC_bps"] + 3 * agent["vs_AC_se"] < memorized["vs_AC_bps"]


def test_s3_as_printed_is_invisible_under_zero_mean_alpha(table):
    nominal, s3 = _row(table, "nominal Regime 3"), _row(table, "S3 alpha inverted (as printed)")
    assert nominal["vs_AC_bps"] < -5 and s3["vs_AC_bps"] < -5, "the agent keeps its paired edge over AC"
    combined_se = (nominal["vs_AC_se"] ** 2 + s3["vs_AC_se"] ** 2) ** 0.5
    assert abs(s3["vs_AC_bps"] - nominal["vs_AC_bps"]) < 3 * combined_se < 0.5 * abs(nominal["vs_AC_bps"])


def test_s3_with_directional_alpha_separates_coupled_agent_from_memorized_schedule(table):
    agent = _row(table, "S3 directional alpha inverted")
    memorized = _row(table, "S3 directional alpha inverted", "memorized")
    assert memorized["vs_AC_bps"] - 3 * memorized["vs_AC_se"] > 0 > agent["vs_AC_bps"] + 3 * agent["vs_AC_se"]


def test_s4_invalid_filter_fails_closed_and_the_agent_acts_on_its_prior(table):
    row = _row(table, "S4 filter rho +20%")
    assert row["filter"] == "ValueError" and row["vs_AC_bps"] == pytest.approx(0.0, abs=1e-9)
    assert (table[table["scenario"].str.startswith("S4") & (table["filter"] == "ok")]["NIS"] < 2.5).all()


def test_f2_cap_leaves_only_forced_closing_trades_against_forecast_volume(table):
    uncapped = _row(table, "F2 early agent", "no participation cap")
    capped = _row(table, "F2 early agent", "cap in projection")
    assert capped["forced_pct"] > 0 and capped["breach_forecast_pct"] == pytest.approx(capped["forced_pct"])
    assert uncapped["breach_forecast_pct"] > uncapped["forced_pct"] + 0.1
    assert capped["breach_realized_pct"] < uncapped["breach_realized_pct"]
    assert capped["breach_realized_pct"] > capped["breach_forecast_pct"], "realized volume can fall short of V_hat"


def test_regime_table_prints_the_text_values_beside_the_computed_ones():
    regime = ex.regime_table(m=500, seed=SEED).set_index("metric")
    for metric, values in ex.TEXT_REGIME_TABLE.items():
        assert tuple(regime.loc[metric, [f"R{i} text" for i in (1, 2, 3)]]) == values
    assert (regime.loc["Constraint violations", [f"R{i} computed" for i in (1, 2, 3)]] == 0).all()
    assert regime.loc["IS vs. AC (%)", "R1 computed"] == 0.0
    assert regime.loc["Mean IS (bps)", "R1 s.e."] > 0


def test_the_printed_is_sd_implies_a_very_urgent_schedule():
    kappa_t = ex.kappa_t_for_is_sd(15.3)
    sd, first_share = ex.ac_is_sd_bps(kappa_t)
    assert kappa_t == pytest.approx(42.3, abs=0.2) and sd == pytest.approx(15.3)
    assert first_share == pytest.approx(0.42, abs=0.01)
    assert ex.ac_is_sd_bps(0.0)[0] == pytest.approx(108.1, abs=0.1)


def test_stress_table_is_deterministic(table):
    pd.testing.assert_frame_equal(table, ex.stress_table(m=M, seed=SEED))
