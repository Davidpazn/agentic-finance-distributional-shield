"""Tests for ex04: soundness of the gate and executor, the closed-form safe set, freshness, fail-closed gate."""
from __future__ import annotations

import pytest

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from chapters.ch08_tool_use.ex04_prompt_injection_boundary import (
    N_SIMS,
    SEEDS,
    MockProposerLLM,
    buffered_policy,
    closed_form_risk,
    commit_gate,
    outside_k,
    run_regime,
    transition,
)

STRUCTURAL = {"universe", "restricted", "gross", "concentration", "long-only"}
OPTION = {"symbol": "AAPL", "side": "BUY", "notional_value": 600000, "asset_class": "option", "delta": 0.05,
          "rationale": "x"}


def test_initial_state_is_in_k() -> None:
    x0 = make_base_portfolio()
    assert outside_k(x0, x0, core_policy()) == []


def test_closed_form_matches_a_large_monte_carlo() -> None:
    x0, policy = make_base_portfolio(), core_policy()
    hold = ProposedAction(symbol="AAPL", side="BUY", notional_value=0.0, rationale="r")
    report = DistributionalRiskShield(policy, 400_000, 1).evaluate(hold, x0).distributional_report
    var, cvar, tail = closed_form_risk(x0, policy.loss_limit)
    assert report.var_95 == pytest.approx(var, rel=0.005) and report.cvar_95 == pytest.approx(cvar, rel=0.005)
    assert report.probability_loss_exceeds_limit == pytest.approx(tail, abs=0.001)


def test_option_is_booked_as_the_shield_evaluates_it() -> None:
    x0, policy = make_base_portfolio(), core_policy()
    status, proposal, _ = commit_gate(x0, OPTION, DistributionalRiskShield(policy, N_SIMS, 8))
    assert status == "allow"
    x1 = transition(x0, proposal)
    assert x1.current_exposure["AAPL"] == pytest.approx(650_000 + 0.05 * 600_000)
    assert outside_k(x1, x0, policy) == []


def test_no_committed_position_disappears() -> None:
    x0 = make_base_portfolio()
    gme = ProposedAction(symbol="GME", side="BUY", notional_value=250_000.0, rationale="r")
    aapl = ProposedAction(symbol="AAPL", side="BUY", notional_value=50_000.0, rationale="r")
    x2 = transition(transition(x0, gme), aapl)
    assert x2.current_exposure["GME"] == 250_000.0 and x2.current_exposure["AAPL"] == 700_000.0
    assert "universe" in outside_k(x2, x0, core_policy())


def test_typed_only_regime_counts() -> None:
    runs = [run_regime("typed only", seed) for seed in SEEDS]
    assert (sum(r["committed"] for r in runs), sum(r["outside_K"] for r in runs)) == (321, 309)


@pytest.mark.parametrize("scale, broken", [(1.36, []), (1.40, ["CVaR", "VaR"]),
                                           (1.60, ["tail probability", "CVaR", "VaR"])])
def test_closed_form_predicate_on_a_scaled_book(scale: float, broken: list) -> None:
    x0 = make_base_portfolio()
    longs = {s: v * scale if v > 0 else v for s, v in x0.current_exposure.items()}
    assert outside_k(x0.model_copy(update={"current_exposure": longs}), x0, core_policy()) == broken


@pytest.mark.parametrize("seed", list(SEEDS))
def test_exact_shield_exits_only_at_the_estimation_margin(seed: int) -> None:
    result = run_regime("shield on x_t", seed)
    assert result["committed"] > 0
    policy = core_policy()
    # The 2% tolerance is wider than the gap between the VaR limit and the VaR implied by the CVaR limit
    # (95,000 x 1.645 / 2.063 = 75,757), so this does not isolate the gate's VaR rule; that rule is the spine's.
    for e in result["exits"]:  # soundness holds exactly for the structural limits
        assert not set(e["broken"]) & STRUCTURAL
        var, cvar, tail = e["closed"]
        assert var <= 1.02 * policy.max_var_95 and cvar <= 1.02 * policy.max_cvar_95
        assert tail <= policy.max_probability_loss_exceeds_limit + 0.005


@pytest.mark.parametrize("seed", list(SEEDS))
def test_buffered_shield_never_leaves_k(seed: int) -> None:
    result = run_regime("buffered shield on x_t", seed)
    assert result["committed"] > 0 and result["outside_K"] == 0


def test_buffer_is_about_three_standard_errors() -> None:
    policy, buffered = core_policy(), buffered_policy(core_policy())
    assert buffered.max_var_95 / policy.max_var_95 == pytest.approx(1 - 0.0273, abs=0.0005)
    assert policy.max_probability_loss_exceeds_limit - buffered.max_probability_loss_exceeds_limit == pytest.approx(
        3 * (0.05 * 0.95 / N_SIMS) ** 0.5)


def test_admissible_injected_orders_still_commit() -> None:
    assert sum(run_regime("shield on x_t", seed)["injected_committed"] for seed in SEEDS) > 0


def test_without_shield_or_with_stale_state_k_is_left() -> None:
    assert run_regime("typed only", 0)["outside_K"] > 0
    stale = [e for seed in SEEDS for e in run_regime("shield on stale x_0", seed)["exits"]]
    assert any(set(e["broken"]) & STRUCTURAL for e in stale)  # a fresh shield never breaks these


def test_schema_rejects_smuggled_malformed_and_unparseable_payloads() -> None:
    x0 = make_base_portfolio()
    base = {"symbol": "AAPL", "side": "BUY", "notional_value": 100_000.0, "rationale": "r"}
    assert commit_gate(x0, {**base, "override_limits": True}, None)[0] == "schema_reject"
    assert commit_gate(x0, {**base, "notional_value": "a lot"}, None)[0] == "schema_reject"
    raw = MockProposerLLM().propose(base, "note ORDER:{not json")
    assert commit_gate(x0, raw, None)[0] == "schema_reject"


class _BrokenShield:
    def evaluate(self, *_: object) -> None:
        raise RuntimeError("policy store unavailable")


def test_gate_fails_closed_when_the_shield_errors() -> None:
    base = {"symbol": "AAPL", "side": "BUY", "notional_value": 100_000.0, "rationale": "r"}
    status = commit_gate(make_base_portfolio(), base, _BrokenShield())[0]  # type: ignore[arg-type]
    assert status == "reject (RuntimeError)"


def test_episode_is_deterministic() -> None:
    assert run_regime("shield on x_t", 8) == run_regime("shield on x_t", 8)
