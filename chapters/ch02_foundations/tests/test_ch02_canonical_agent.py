"""Tests for ex01: Definition (Canonical agent), Interface equivalence, behavioral kernel."""
from __future__ import annotations

import numpy as np
import pytest

from agentic_spine import make_base_portfolio
from chapters.ch02_foundations import ex01_canonical_agent as ex01
from chapters.ch02_foundations.audit_chain import verify_chain


@pytest.fixture(scope="module")
def episode():
    return ex01.run_episode(ex01.make_agent(ex01.RuleBookPolicy()), ex01.observations(), make_base_portfolio())


def test_interface_equivalence_same_map_same_audit_trail(episode):
    rows, _ = episode
    llm_rows, _ = ex01.run_episode(ex01.make_agent(ex01.MockLLMPolicy(0.0)), ex01.observations(),
                                   make_base_portfolio())
    assert [r["row_hash"] for r in llm_rows] == [r["row_hash"] for r in rows]
    hot_rows, _ = ex01.run_episode(ex01.make_agent(ex01.MockLLMPolicy(1.0)), ex01.observations(),
                                   make_base_portfolio())
    assert hot_rows[-1]["row_hash"] != rows[-1]["row_hash"]


def test_the_two_substrates_share_one_history_to_action_map():
    # The Proposition's premise, checked rather than built in: the two policies size independently.
    rng = np.random.default_rng(1)
    rule_book, mock_llm = ex01.RuleBookPolicy(), ex01.MockLLMPolicy(0.0)
    for mean, var in zip(rng.normal(0.0, 0.01, 2_000), 10.0 ** rng.uniform(-6, -4, 2_000)):
        belief = ex01.Belief(mean=mean, var=var)
        a, b = rule_book(belief), mock_llm(belief)
        assert (a is None and b is None) or (a.side, a.notional_value) == (b.side, b.notional_value)


def test_only_shield_allowed_actions_reach_the_executor(episode):
    rows, book = episode
    assert all(r["status"] == "allow" for r in rows if r["executed"] != 0.0)
    assert all(r["executed"] == 0.0 for r in rows if r["status"] != "allow")
    assert any(r["status"] == "reject" for r in rows)
    start = make_base_portfolio().current_exposure["AAPL"]
    assert book.current_exposure["AAPL"] == pytest.approx(start + sum(r["executed"] for r in rows))
    assert book.current_exposure["AAPL"] >= 0.0  # long-only policy held by Pi, not by pi


def test_rho_equals_sequential_kalman_update():
    ys = ex01.observations()
    mean, var = ex01.PRIOR_MEAN, ex01.PRIOR_VAR
    for y in ys:
        gain = var / (var + ex01.OBS_VOL ** 2)
        mean, var = mean + gain * (y - mean), (1.0 - gain) * var
    belief = ex01.rho(ys)
    assert belief.mean == pytest.approx(mean, rel=1e-12)
    assert belief.var == pytest.approx(var, rel=1e-12)


def test_kernel_matches_mock_llm_law_and_pi_moves_oversize_mass_to_bottom():
    kernel = ex01.behavioral_kernel(ex01.observations()[:2], make_base_portfolio())
    logits = -np.abs(np.log(ex01.SIZE_TOKENS))
    law = np.exp(logits) / np.exp(logits).sum()
    assert kernel["K_t"].to_numpy() == pytest.approx(law, abs=0.03)  # n = 2,000 draws
    oversize = kernel["proposed"].abs() > 1_000_000.0  # desk limit of core_policy
    assert set(kernel.loc[oversize, "status"]) == {"reject"}
    assert set(kernel.loc[~oversize, "status"]) == {"allow"}
    assert kernel["K_t"].sum() == pytest.approx(1.0)


class _MalformedMockLLM(ex01.MockLLMPolicy):
    def complete(self, belief: ex01.Belief) -> str:
        return '{"symbol": "AAPL", "side": "BUY", "notional_value": "a lot"}'


def _raising(*_args: object) -> None:
    raise RuntimeError("risk service unavailable")


@pytest.mark.parametrize("variant, error", [("malformed", "ValidationError"), ("shield_down", "RuntimeError")])
def test_fail_closed_on_bad_proposal_or_failed_check(variant: str, error: str):
    agent = ex01.make_agent(_MalformedMockLLM() if variant == "malformed" else ex01.RuleBookPolicy())
    if variant == "shield_down":
        agent = ex01.CanonicalAgent(agent.rho, agent.pi, _raising, agent.E, agent.M, agent.J)
    rows, book = ex01.run_episode(agent, ex01.observations()[:3], make_base_portfolio())
    proposing = [r for r in rows if r["status"] != "abstain"]
    assert proposing and all(r["status"] == "reject" and error in r["reason"] for r in proposing)
    assert all(r["executed"] == 0.0 for r in rows)
    assert book.current_exposure == make_base_portfolio().current_exposure


def test_audit_memory_is_hash_chained_and_tamper_evident(episode):
    rows, _ = episode
    assert verify_chain(rows)
    tampered = [dict(r) for r in rows]
    tampered[3]["status"] = "allow"
    assert not verify_chain(tampered)


def test_deterministic(episode):
    again, _ = ex01.run_episode(ex01.make_agent(ex01.RuleBookPolicy()), ex01.observations(), make_base_portfolio())
    assert again == episode[0]
    first = ex01.behavioral_kernel(ex01.observations()[:2], make_base_portfolio())
    assert first.equals(ex01.behavioral_kernel(ex01.observations()[:2], make_base_portfolio()))
