"""Tests for ex08: Definition (Receding-horizon policy), the shield as its safety layer, and the audit chain."""
from __future__ import annotations

import math
from typing import Any, Optional

import pytest
from pydantic import ValidationError

from agentic_spine import DistributionalRiskShield, ProposedAction, RiskPolicy, core_policy, make_base_portfolio
from chapters.ch05_stochastic_control import ex08_receding_horizon_shield as ex
from chapters.ch05_stochastic_control._audit import content_hash

N_SIMS = 5_000


def child_policy(**update: Any) -> RiskPolicy:
    return core_policy().model_copy(update={"desk_risk_limit": ex.CHILD_LIMIT, **update})


class SpyShield(DistributionalRiskShield):
    """Records every evaluate() call; can override the verdict on the rewritten (projected) proposal."""

    def __init__(self, policy: RiskPolicy, rewrite_status: Optional[str] = None):
        super().__init__(policy, n_simulations=N_SIMS, random_seed=ex.DEFAULT_SEED)
        self.calls: list[tuple[float, str, str]] = []
        self.rewrite_status = rewrite_status

    def evaluate(self, proposal, portfolio_state):  # type: ignore[override]
        verdict = super().evaluate(proposal, portfolio_state)
        if self.rewrite_status and proposal.rationale == "projected onto A_safe":
            verdict = verdict.model_copy(update={"status": self.rewrite_status, "reason": "overridden on re-evaluation"})
        self.calls.append((proposal.notional_value, proposal.rationale, verdict.status))
        return verdict


def step_at(shield: DistributionalRiskShield, q: float = 600_000.0, t: int = 5, phi: ex.Phi = ex.phi_zero) -> dict[str, Any]:
    """By default the phi = 0 episode's first projected step: 600,000 left with three steps to go."""
    env = ex.AgenticFinancialSystem(admissibility=shield.policy)
    return ex.core_step(env, shield, make_base_portfolio(), q, t, ex.MockLLMPlanner(), phi)


@pytest.fixture(scope="module")
def episodes() -> dict[str, list[dict[str, Any]]]:
    return {phi.__name__: ex.run_episode(phi, n_simulations=N_SIMS) for phi in (ex.phi_zero, ex.phi_almgren_chriss)}


def test_environment_is_the_eight_tuple() -> None:
    env = ex.AgenticFinancialSystem(admissibility=core_policy())
    parts = ("state_space", "observation_space", "action_space", "transition", "observe", "reward", "gamma",
             "admissibility")  # X, O, A, P, Psi, R, gamma, K
    assert len(parts) == 8 and all(hasattr(env, part) for part in parts)
    assert env.transition(100.0, 30.0) == 70.0 and env.observe(70.0) == 70.0
    assert env.reward(100.0, 30.0) == pytest.approx(-(ex.ETA * 900 + ex.LAMBDA_RISK * ex.SIGMA**2 * 4900))
    with pytest.raises(ValidationError):
        ex.AgenticFinancialSystem(admissibility=core_policy(), extra_field=1)


def test_ac_schedule_helper() -> None:
    assert ex.ac_schedule(600.0, 0.3, 8, 0) == pytest.approx(600.0)
    assert ex.ac_schedule(600.0, 0.3, 8, 8) == pytest.approx(0.0)
    assert ex.ac_schedule(600.0, 0.3, 8, 3) == pytest.approx(600.0 * math.sinh(0.3 * 5) / math.sinh(0.3 * 8))
    assert ex.KAPPA_AC == pytest.approx(math.sqrt(ex.LAMBDA_RISK * ex.SIGMA**2 / ex.ETA))


def test_core_takes_the_argmax_and_only_its_first_step(episodes: dict[str, list[dict[str, Any]]]) -> None:
    env = ex.AgenticFinancialSystem(admissibility=core_policy())
    plans = [ex.CandidatePlan(**raw) for raw in ex.MockLLMPlanner().propose(600_000.0, 0)]
    best = max(plans, key=lambda p: ex.plan_value(env, p, 600_000.0, 0, ex.phi_almgren_chriss))
    first = episodes["phi_almgren_chriss"][0]
    assert first["plan_id"] == best.plan_id and first["executed"] == pytest.approx(best.sells[0])
    assert len(best.sells) == ex.H_WINDOW


def test_terminal_cost_decides_whether_the_shield_binds(episodes: dict[str, list[dict[str, Any]]]) -> None:
    ac, myopic = episodes["phi_almgren_chriss"], episodes["phi_zero"]
    assert all(r["status"] == "allow" for r in ac) and ac[-1]["inventory_after"] == pytest.approx(0.0, abs=1e-6)
    assert [r["route"] for r in myopic[:5]] == ["hold"] * 5
    projected = [r for r in myopic if r["route"] == "project"]
    assert len(projected) == 3
    for r in projected:  # both verdicts recorded; the executed action is the rewritten proposal
        assert (r["proposed_status"], r["status"]) == ("reject", "allow")
        assert r["proposed"] > ex.CHILD_LIMIT >= r["executed"] > 0
        rewritten = ProposedAction(symbol="AAPL", side="SELL", notional_value=r["executed"],
                                   rationale="projected onto A_safe")
        assert r["action_hash"] == content_hash(rewritten.model_dump(mode="json")) != r["proposal_hash"]
    assert myopic[-1]["route"] == "escalate" and myopic[-1]["inventory_after"] > 100_000


def test_projected_step_is_re_evaluated_before_it_executes() -> None:
    spy = SpyShield(child_policy())
    step = step_at(spy)
    notional, rationale, status = spy.calls[-1]
    assert step["route"] == "project" and step["executed"] == notional
    assert (rationale, status) == ("projected onto A_safe", "allow")
    vetoed = step_at(SpyShield(child_policy(), rewrite_status="reject"))
    assert (vetoed["executed"], vetoed["route"], vetoed["status"]) == (0.0, "hold", "reject")
    assert vetoed["proposed_status"] == "reject" and vetoed["action_hash"] == ""


def test_escalate_branches_never_execute() -> None:
    first = SpyShield(child_policy(max_adv_fraction=1e-12))  # every size breaches the ADV limit: escalate
    step = step_at(first, t=0, phi=ex.phi_almgren_chriss)
    assert (step["status"], step["route"], step["executed"], step["action_hash"]) == ("escalate", "escalate", 0.0, "")
    assert len(first.calls) == 1  # no projection after an escalate
    rewrite = step_at(SpyShield(child_policy(), rewrite_status="escalate"))
    assert (rewrite["proposed_status"], rewrite["status"], rewrite["route"]) == ("reject", "escalate", "escalate")
    assert rewrite["executed"] == 0.0 and rewrite["action_hash"] == ""


def test_projection_treats_escalated_sizes_as_inadmissible() -> None:
    spy = SpyShield(child_policy(max_adv_fraction=1e-5))  # 1e-5 of AAPL's $8bn ADV: sizes above 80,000 escalate
    step = step_at(spy)
    assert step["route"] == "project" and 79_800.0 < step["executed"] <= 80_000.0
    assert spy.calls[-1] == (step["executed"], "projected onto A_safe", "allow")


def test_no_admissible_size_holds_and_rejects() -> None:
    step = step_at(SpyShield(child_policy(restricted_list=["AAPL"])))
    assert (step["status"], step["route"], step["executed"]) == ("reject", "hold", 0.0)
    assert step["reason"] == "Symbol AAPL is restricted."


def test_plan_that_does_not_fit_the_window_never_wins(episodes: dict[str, list[dict[str, Any]]]) -> None:
    env = ex.AgenticFinancialSystem(admissibility=core_policy())
    long_plan = ex.CandidatePlan(plan_id="long", sells=[0.0] * 6, rationale="r")
    assert ex.plan_value(env, long_plan, 100_000.0, 6, ex.phi_almgren_chriss) == -math.inf
    short_plan = ex.CandidatePlan(plan_id="short", sells=[50_000.0, 50_000.0], rationale="r")
    assert ex.plan_value(env, short_plan, 600_000.0, 0, ex.phi_almgren_chriss) == -math.inf  # window is 3 at t=0

    class LongPlanner(ex.MockLLMPlanner):
        def propose(self, q: float, t: int) -> list[dict[str, Any]]:
            return super().propose(q, t) + [{"plan_id": "long", "sells": [0.0] * 6, "rationale": "r"}]

    rows = ex.run_episode(ex.phi_almgren_chriss, planner=LongPlanner(), n_simulations=N_SIMS)
    assert "long" not in {r["plan_id"] for r in rows}
    assert [r["executed"] for r in rows] == [r["executed"] for r in episodes["phi_almgren_chriss"]]


def test_fail_closed_planner_and_shield() -> None:
    class BrokenPlanner(ex.MockLLMPlanner):
        def propose(self, q: float, t: int) -> list[dict[str, Any]]:
            raise TimeoutError("model timed out")

    class MalformedPlanner(ex.MockLLMPlanner):
        def propose(self, q: float, t: int) -> list[dict[str, Any]]:
            return [{"plan_id": "nan", "sells": [float("nan")], "rationale": "r"},
                    {"plan_id": "neg", "sells": [-1.0], "rationale": "r"}, {"plan_id": "missing"}]

    for planner, reason in ((BrokenPlanner(), "TimeoutError"), (MalformedPlanner(), "no valid, feasible plan")):
        rows = ex.run_episode(ex.phi_almgren_chriss, planner=planner, n_simulations=N_SIMS)
        assert all(r["executed"] == 0.0 for r in rows)
        assert all(r["status"] == "reject" and reason in r["reason"] for r in rows[:-1])
        assert rows[-1]["status"] == "escalate"

    class DeadShield(DistributionalRiskShield):
        def evaluate(self, proposal, portfolio_state):  # type: ignore[override]
            raise ConnectionError("risk engine down")

    env = ex.AgenticFinancialSystem(admissibility=core_policy())
    step = ex.core_step(env, DeadShield(core_policy()), ex.make_base_portfolio(), 600_000.0, 0,
                        ex.MockLLMPlanner(), ex.phi_almgren_chriss)
    assert (step["status"], step["route"], step["executed"]) == ("reject", "hold", 0.0)
    assert "ConnectionError" in step["reason"]


def test_audit_chain_replays_and_detects_tampering(episodes: dict[str, list[dict[str, Any]]]) -> None:
    rows = episodes["phi_zero"]
    assert rows[0]["prev_hash"] == "0" * 64 and ex.verify_chain(rows)
    replay = ex.run_episode(ex.phi_zero, n_simulations=N_SIMS)
    assert [r["row_hash"] for r in replay] == [r["row_hash"] for r in rows]
    tampered = [dict(r) for r in rows]
    tampered[6]["executed"] = 150_000.0
    assert not ex.verify_chain(tampered)
    tampered[6]["row_hash"] = content_hash({k: v for k, v in tampered[6].items() if k != "row_hash"})
    assert not ex.verify_chain(tampered)  # re-hashing the edited row breaks the next row's prev_hash link
