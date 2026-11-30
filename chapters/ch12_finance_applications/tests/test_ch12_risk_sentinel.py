"""Tests for ex09: the sentinel's printed formulas, its action map, shield-gated hedges and fail-closed steps."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from chapters.ch12_finance_applications import ex09_risk_sentinel as ex09
from chapters.ch12_finance_applications.template import AuditLog


@pytest.fixture(scope="module")
def day():
    log = AuditLog()
    return ex09.run_day(log), log


def test_factor_exposure_and_herfindahl_formulas():
    rng = np.random.default_rng(1)
    F, q = rng.normal(size=(10, 5)), rng.normal(size=10)
    assert np.allclose(ex09.factor_exposure(q, F), np.linalg.lstsq(F, q, rcond=None)[0])
    assert ex09.sector_herfindahl(np.ones(4), ["a", "b", "c", "d"]) == pytest.approx(0.25)
    assert ex09.sector_herfindahl(np.array([1.0, -2.0]), ["a", "a"]) == pytest.approx(1.0)


def test_rockafellar_uryasev_cvar_is_the_infimum_and_the_normal_tail_mean():
    losses = np.random.default_rng(2).standard_normal(400_000)
    cvar = ex09.cvar_ru(losses)
    assert all(ex09.ru_objective(z, losses) >= cvar - 1e-12 for z in np.linspace(1.5, 3.5, 41))
    assert cvar == pytest.approx(norm.pdf(norm.ppf(0.99)) / 0.01, rel=0.01)


def test_hotelling_and_the_printed_thresholds():
    assert ex09.hotelling_t2(np.array([1.0, 2.0, 2.0]), np.zeros(3), np.eye(3)) == pytest.approx(9.0)
    assert (round(ex09.YELLOW_T2, 2), round(ex09.ALERT_T2, 2)) == (7.81, 11.34)
    assert ex09.escalation_level(ex09.YELLOW_T2 - 1e-9, 0.0) == "Green" and ex09.escalation_level(ex09.YELLOW_T2 + 1e-9, 0.0) == "Yellow"


@pytest.mark.parametrize("x, level, alert", [(1.0, "Green", False), (1.7, "Yellow", False), (2.0, "Yellow", True)])
def test_monitor_separates_the_yellow_rule_from_the_one_percent_alert(x, level, alert):
    flags = ex09.monitor(np.full(3, x), np.zeros(3), np.eye(3), np.zeros((0, 3)))
    assert (flags["t2"], flags["level"], flags["alert"], flags["anomaly"]) == (pytest.approx(3 * x * x), level, alert, False)


def test_monitor_flags_a_move_beyond_the_rolling_95th_percentile():
    window = np.arange(ex09.WINDOW)[:, None] * np.array([0.01, 0.01, 1.0])
    assert ex09.monitor(np.array([0.5, 0.0, 0.0]), np.zeros(3), np.eye(3), window)["anomaly"]
    assert not ex09.monitor(np.array([0.1, 0.1, 10.0]), np.zeros(3), np.eye(3), window)["anomaly"]
    assert not ex09.monitor(np.array([0.5, 0.0, 0.0]), np.zeros(3), np.eye(3), window[:5])["anomaly"]


def test_herfindahl_as_printed_and_on_gross_exposures():
    state = make_base_portfolio()
    q, sectors = np.array([state.current_exposure[s] for s in state.symbols]), [state.symbol_sector[s] for s in state.symbols]
    assert (round(ex09.sector_herfindahl_as_printed(q, sectors), 3), round(ex09.sector_herfindahl(q, sectors), 3)) == (0.423, 0.353)


@pytest.mark.parametrize("t2, cvar, level", [
    (0.0, 1.01 * ex09.CVAR_LIMIT, "Red"), (0.0, 0.95 * ex09.CVAR_LIMIT, "Orange"),
    (8.0, 0.5 * ex09.CVAR_LIMIT, "Yellow"), (7.0, 0.5 * ex09.CVAR_LIMIT, "Green")])
def test_escalation_map_as_printed(t2, cvar, level):
    assert ex09.escalation_level(t2, cvar) == level


def test_day_walks_through_every_level_with_the_printed_actions(day):
    history, log = day
    first = {lv: next(h["t"] for h in history if h["level"] == lv) for lv in ("Yellow", "Orange", "Red")}
    assert history[0]["level"] == "Green" and first["Yellow"] < first["Orange"] < first["Red"]
    rows = {r.case_id: r for r in log.rows if not r.case_id.endswith("/hedge")}
    assert all((r.status == "allow") == r.case_id.endswith("/Green") for r in rows.values())
    assert any(r.reason.startswith("SELL") for k, r in rows.items() if k.endswith("/Orange"))
    for h in history:
        if h["messages"]:
            assert ("portfolio_manager", ex09.HUMAN_ACTION[h["level"]]) in h["messages"]
    assert not any(h["executed"] for h in history if h["level"] == "Yellow")  # Yellow proposes, it never executes
    severity = ["Green", "Yellow", "Orange", "Red"]
    assert list(ex09.HUMAN_ACTION) == severity[1:]
    assert list(ex09.HUMAN_ACTION.values()) == ["review_recommended", "mandatory_review", "immediate_escalation"]
    hedges = [r for r in log.rows if r.case_id.endswith("/hedge")]
    assert hedges and all(r.status == "allow" and r.rule == "DISTRIBUTIONAL_SHIELD" for r in hedges)
    assert log.verify() and len(log.rows) == ex09.STEPS + len(hedges)


def test_hedges_are_shield_allowed_and_meet_their_target():
    state = make_base_portfolio()
    q = np.array([state.current_exposure[s] for s in state.symbols])
    draws = np.random.default_rng(3).standard_normal((ex09.N_SIMS, len(q))) @ np.linalg.cholesky(np.array(state.covariance_matrix)).T
    target = 0.9 * ex09.cvar_ru(-np.sqrt(2.0) * draws @ q)
    proposal, cost, decision = ex09.cheapest_hedge(q, 2.0, target, draws, state)
    assert decision.status == "allow"
    shield = DistributionalRiskShield(core_policy(), n_simulations=ex09.N_SIMS, random_seed=ex09.SEED, stress_multiplier=2.0)
    assert shield.evaluate(proposal, state).status == "allow"
    q[state.symbols.index(proposal.symbol)] += proposal.signed_notional()
    assert ex09.cvar_ru(-np.sqrt(2.0) * draws @ q) <= target
    assert cost == pytest.approx(proposal.notional_value * ex09.HEDGE_COST_BPS[proposal.symbol] / 1e4)
    assert ex09.cheapest_hedge(q, 2.0, 0.0, draws, state) is None


def test_a_step_that_cannot_measure_escalates(monkeypatch):
    def broken(*_):
        raise np.linalg.LinAlgError("singular calibration covariance")

    monkeypatch.setattr(ex09, "hotelling_t2", broken)
    log = AuditLog()
    assert ex09.run_day(log) == []
    assert {(r.status, r.error_type) for r in log.rows} == {("escalate", "LinAlgError")}


def test_runs_are_deterministic(day):
    log = AuditLog()
    ex09.run_day(log)
    assert log.rows[-1].row_hash == day[1].rows[-1].row_hash
