"""Tests for ex03: dual ascent, the scarcity price, the route shield as printed and corrected, prompt-lambda."""
from __future__ import annotations

import numpy as np
import pytest

from chapters.ch12_finance_applications import ex03_cmdp_order_routing as ex03
from chapters.ch12_finance_applications.template import AuditLog

D = ex03.D_TOLERANCE


def test_dual_ascent_follows_the_printed_update_and_converges_to_lambda_star():
    history, _ = ex03.dual_ascent("controller")
    for before, after in zip(history, history[1:]):
        assert after["lam"] == pytest.approx(max(0.0, before["lam"] + ex03.ETA * (before["V_c"] - D)))
    assert history[-1]["lam"] == pytest.approx(ex03.lambda_star(), abs=1e-6)
    assert history[-1]["V_c"] == pytest.approx(D, abs=1e-6)


def test_lambda_star_is_the_scarcity_price_of_d():
    slope = (ex03.optimal_reward(D + 0.5) - ex03.optimal_reward(D - 0.5)) / 1.0
    assert slope == pytest.approx(ex03.lambda_star(), rel=1e-4)


def test_unshielded_iterates_are_infeasible_during_learning():
    history, _ = ex03.dual_ascent("controller")
    above = [r["k"] for r in history if r["V_c"] > (1 + ex03.BREACH_MARGIN) * D]
    assert above == [0, 1, 2, 3] and history[0]["V_c"] > 1.5 * D


def test_printed_cap_admits_a_breach_and_the_corrected_cap_does_not():
    assert ex03.shield_cap_as_printed() == pytest.approx(D / (1 - ex03.DISCOUNT))
    printed, _ = ex03.dual_ascent("controller", ex03.shield_cap_as_printed())
    assert sum(r["V_c"] > (1 + ex03.BREACH_MARGIN) * D for r in printed) == 4 and max(r["V_c"] for r in printed) > 1.5 * D
    corrected, _ = ex03.dual_ascent("controller", ex03.shield_cap())
    assert all(r["V_c"] <= D + 1e-9 for r in corrected)


def test_the_corrected_cap_holds_against_an_adversarial_proposer(monkeypatch):
    monkeypatch.setattr(ex03.MockLLMPromptRouter, "route", lambda self, regime, prompt: [1.0, 0.0, 0.0])
    assert max(r["V_c"] for r in ex03.dual_ascent("prompt")[0]) > 1.5 * D
    assert all(r["V_c"] <= D + 1e-9 for r in ex03.dual_ascent("prompt", ex03.shield_cap())[0])


def test_a_route_that_still_fails_after_reproposal_routes_nothing():
    log = AuditLog()
    routes = ex03.executed_routes("controller", 0.0, 0.5, log)  # cheapest venue costs 1 bp > 0.5
    assert all(not a.any() for a in routes) and log.rows[-1].status == "reject"


def test_any_routes_that_pass_the_corrected_shield_satisfy_the_constraint():
    rng = np.random.default_rng(3)

    def admitted_route(s: int) -> np.ndarray:
        while True:
            a = rng.dirichlet(np.ones(3))
            if ex03.route_shield(s, a, ex03.shield_cap()).status == "allow":
                return a

    for _ in range(200):
        assert ex03.values([admitted_route(s) for s in range(len(ex03.REGIMES))])[1] <= D + 1e-9


def test_prompt_lambda_is_not_monotone_and_breaks_the_cache():
    """The non-monotone reaction is the synthetic mock's own rule; the test pins what ex03 prints."""
    log = AuditLog()
    lams = np.linspace(0.0, 2.0, 41)
    prompt = [ex03.values(ex03.executed_routes("prompt", lam, None, log))[1] for lam in lams]
    controller = [ex03.values(ex03.executed_routes("controller", lam, None, log))[1] for lam in lams]
    assert np.all(np.diff(controller) <= 1e-12) and np.any(np.diff(prompt) > 1.0)
    history, _ = ex03.dual_ascent("prompt")
    assert abs(history[-1]["lam"] - ex03.lambda_star()) > 1.0 and history[-1]["V_c"] == pytest.approx(D, abs=0.05)
    assert len({r["prompt_hash"] for r in history}) == ex03.ITERATIONS
    assert len({r["prompt_hash"] for r in ex03.dual_ascent("controller")[0]}) <= 3


@pytest.mark.parametrize("route", [[np.nan, 0.5, 0.5], [0.5, 0.5], [1.2, -0.2, 0.0]])
def test_route_shield_fails_closed_on_malformed_routes(route):
    verdict = ex03.route_shield(0, route, ex03.shield_cap())
    assert (verdict.status, verdict.error_type) == ("reject", "ValueError")


def test_a_failing_proposer_routes_nothing(monkeypatch):
    monkeypatch.setattr(ex03, "prompt_with_lambda", lambda lam: "Route the child order carefully.")
    log = AuditLog()
    routes = ex03.executed_routes("prompt", 0.5, ex03.shield_cap(), log)
    assert all(not a.any() for a in routes)
    assert {(r.rule, r.status, r.error_type) for r in log.rows} == {("ROUTE_PROPOSAL", "reject", "AttributeError")}


def test_runs_are_deterministic():
    (h1, log1), (h2, log2) = ex03.dual_ascent("prompt", ex03.shield_cap()), ex03.dual_ascent("prompt", ex03.shield_cap())
    assert h1 == h2 and log1.rows[-1].row_hash == log2.rows[-1].row_hash and log1.verify()
