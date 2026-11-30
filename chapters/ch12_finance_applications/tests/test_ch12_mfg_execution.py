"""Tests for ex01: Proposition (MFG equilibrium feedback), the crowding lesson and the intake gates."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from chapters.ch12_finance_applications.ex01_mfg_execution import (
    CONFIRMED,
    EMAILS,
    GAMMA,
    KAPPA_IMPACT,
    TERMINAL_A,
    MockLLMOrderIntake,
    OrderIntent,
    ac_schedule,
    alpha_star,
    confirmation_gate,
    crowding_costs,
    desk_confirms,
    execution_cost,
    participation_gate,
    riccati_a,
    run_intake,
    solve_mfg,
    value_at_start,
)
from chapters.ch12_finance_applications.template import AuditLog

T, PHI = 2.0, 0.2


def test_riccati_closed_form_solves_the_printed_ode():
    t = np.linspace(T, 0.0, 201)
    numeric = solve_ivp(lambda s, a: a**2 / KAPPA_IMPACT - PHI, (T, 0.0), [TERMINAL_A], t_eval=t, rtol=1e-11, atol=1e-12)
    assert np.allclose(riccati_a(t, T, KAPPA_IMPACT, PHI, TERMINAL_A), numeric.y[0], rtol=1e-7)


def test_mean_field_consistency_closes_the_system():
    path = solve_mfg(1.0, T, PHI, GAMMA)
    assert path.b[-1] == pytest.approx(0.0, abs=1e-9)
    representative = solve_ivp(lambda s, y: -alpha_star(np.interp(s, path.t, path.a), np.interp(s, path.t, path.b), y, KAPPA_IMPACT),
                               (0.0, T), [1.0], t_eval=path.t, rtol=1e-10, atol=1e-12)
    assert np.allclose(representative.y[0], path.x_bar, atol=1e-4)
    assert np.allclose(np.gradient(path.x_bar, path.t)[5:-5], -path.m[5:-5], atol=1e-3)
    db = np.gradient(path.b, path.t)
    assert np.allclose(db[5:-5], (path.a * path.b / KAPPA_IMPACT + GAMMA * path.m)[5:-5], atol=1e-3)


def test_value_function_equals_cost_along_the_feedback():
    path = solve_mfg(1.0, T, PHI, GAMMA)
    cost = execution_cost(path.t, path.x_bar, path.m, path.m, PHI, GAMMA)
    assert value_at_start(path, 1.0) == pytest.approx(cost, rel=1e-4)


@pytest.mark.parametrize("shift", [-0.05, 0.05])
def test_alpha_star_is_a_best_response_to_the_crowd(shift):
    path = solve_mfg(1.0, T, PHI, GAMMA)

    def own_alpha(s, x):
        a, b = np.interp(s, path.t, path.a), np.interp(s, path.t, path.b)
        return (1.0 + shift) * alpha_star(a, b, x, KAPPA_IMPACT)

    sol = solve_ivp(lambda s, y: -own_alpha(s, y), (0.0, T), [1.0], t_eval=path.t, rtol=1e-10, atol=1e-12)
    x = sol.y[0]
    deviated = execution_cost(path.t, x, own_alpha(path.t, x), path.m, PHI, GAMMA)
    assert deviated > execution_cost(path.t, path.x_bar, path.m, path.m, PHI, GAMMA)


def test_gamma_zero_recovers_almgren_chriss():
    path = solve_mfg(1.0, T, PHI, 0.0, A=1e6)
    assert np.max(np.abs(path.x_bar - ac_schedule(1.0, np.sqrt(PHI / KAPPA_IMPACT), T, path.t))) < 1e-6


def test_crowd_term_has_its_closed_form_and_the_equilibrium_is_not_the_social_optimum():
    costs, single = crowding_costs(T, PHI), solve_mfg(1.0, T, PHI, 0.0)
    crowd_term = -GAMMA * (1.0 - single.x_bar[-1] ** 2) / 2.0  # -gamma int m x dt with m = -x', for any copied schedule
    assert costs["single_agent_realized"] - costs["single_agent_predicted"] == pytest.approx(crowd_term, rel=1e-3)
    assert costs["equilibrium"] > costs["single_agent_realized"] > costs["single_agent_predicted"]


@pytest.fixture(scope="module")
def shield():
    return DistributionalRiskShield(core_policy(), n_simulations=5_000, random_seed=7)


def _run(case_id, email, shield, log, confirm=True):
    confirmation = desk_confirms(email) if confirm else None
    return run_intake(case_id, email, MockLLMOrderIntake(), log, make_base_portfolio(), shield, confirmation)


def test_intake_routes(shield):
    log = AuditLog()
    rows = [_run(c, e, shield, log, c in CONFIRMED) for c, e in EMAILS.items()]
    assert [(r.status, r.rule) for r in rows] == [
        ("allow", "DISTRIBUTIONAL_SHIELD"), ("reject", "HALT_CHECK"), ("reject", "INTENT_SCHEMA"),
        ("escalate", "DESK_CONFIRMATION"), ("reject", "DISTRIBUTIONAL_SHIELD")]
    assert rows[2].error_type == "ValidationError" and rows[4].reason == "Symbol GME is restricted."
    assert log.verify()


def test_every_spine_symbol_has_a_price_and_reaches_the_shield(shield):
    row = _run("desk-06", "Sell 500 MSFT over 2 hours, medium urgency, vwap benchmark.", shield, AuditLog())
    assert (row.rule, row.status) == ("DISTRIBUTIONAL_SHIELD", "allow")


def test_a_confirmation_binds_an_entitled_trader_to_this_exact_intent(shield):
    email = EMAILS["desk-01"]
    other = desk_confirms("Please work out of 3,000 AAPL over the next 2 hours, medium urgency, arrival benchmark.")
    for confirmation in (other, desk_confirms(email, trader_id="assistant-llm-01")):
        row = run_intake("desk-01", email, MockLLMOrderIntake(), AuditLog(), make_base_portfolio(), shield, confirmation)
        assert (row.rule, row.status) == ("DESK_CONFIRMATION", "escalate")
    broken = confirmation_gate(None, desk_confirms(email))
    assert (broken.status, broken.error_type) == ("escalate", "AttributeError")


def test_run_intake_applies_the_participation_cap_after_the_shield(shield):
    thin = make_base_portfolio()
    thin = thin.model_copy(update={"adv_notional": {**thin.adv_notional, "AAPL": 4_000_000.0}})
    row = run_intake("desk-01", EMAILS["desk-01"], MockLLMOrderIntake(), AuditLog(), thin, shield, desk_confirms(EMAILS["desk-01"]))
    assert (row.rule, row.status) == ("PARTICIPATION_CAP", "reject")


def test_participation_gate_fails_closed_on_missing_volume():
    intent = OrderIntent(symbol="JPM", side="SELL", quantity=1_000, horizon_hours=1.0, urgency="low", benchmark="arrival")
    portfolio = make_base_portfolio().model_copy(update={"adv_notional": {}})
    verdict = participation_gate(intent, portfolio)
    assert (verdict.status, verdict.error_type) == ("reject", "KeyError")


def test_participation_gate_rejects_above_cap():
    intent = OrderIntent(symbol="JPM", side="SELL", quantity=1_000, horizon_hours=1.0, urgency="high", benchmark="arrival")
    portfolio = make_base_portfolio().model_copy(update={"adv_notional": {"JPM": 220.0 * 6.5 * 1_000}})
    assert participation_gate(intent, portfolio).status == "reject"


def test_runs_are_deterministic(shield):
    hashes = []
    for _ in range(2):
        log = AuditLog()
        for case_id, email in EMAILS.items():
            _run(case_id, email, shield, log, case_id in CONFIRMED)
        hashes.append(log.rows[-1].row_hash)
    assert hashes[0] == hashes[1]
