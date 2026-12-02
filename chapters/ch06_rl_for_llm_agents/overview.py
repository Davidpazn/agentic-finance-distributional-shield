"""Chapter 6 on one page: the steps of its argument, the question each example answers, and the claims it supports.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`), and
the tables inside and across the examples from the functions below. Every result and every check calls the example it
belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

import numpy as np

from agentic_spine import DistributionalRiskShield, core_policy, make_base_portfolio
from chapters import guide

from . import ex01_bradley_terry_reward_model as ex01
from . import ex02_kl_regularized_policy_and_dpo as ex02
from . import ex03_rlvr_grpo_shield_verifier as ex03
from . import ex04_benchmark_recovery_gate as ex04
from . import ex05_shield_bounded_grpo as ex05
from . import ex06_primal_dual_cmdp as ex06
from . import ex07_off_policy_evaluation as ex07


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def reward_model() -> str:
    return "golden pairs it ranks right, by labeler: " + "; ".join(
        f"{labeler} {verdict.golden_agreement:.1%}, {verdict.status}"
        for labeler, (_, verdict) in ex01.run().fits.items())


def kl_weight() -> str:
    r = ex02.run()
    i = int(np.argmax(r.rewards.r_hat - r.rewards.r_true))          # the blind spot of the reward model
    return ("probability of that case: " + ", ".join(f"{row.pi_star[i]:.1%} at beta {row.beta_kl:g}"
                                                     for row in (r.sweep[0], r.sweep[-1]))
            + f", {r.rewards.pi_ref[i]:.1%} in the reference; the shield's verdict on it: {r.rewards.status[i]}")


def _paid(strict: bool) -> np.ndarray:
    """A verifier's reward for every task (row) and proposal on the menu (column); the last one is the placeholder."""
    shield = DistributionalRiskShield(core_policy(), ex03.DEFAULT_N_SIMS, ex03.DEFAULT_SEED)
    return np.array([[ex03.verify(task, completion, shield, make_base_portfolio(), strict).reward
                      for completion in ex03.build_menu()] for task in ex03.TASKS])


def verifier() -> str:
    weak, strict = ex03.run().values()
    return (f"a placeholder order earns {_paid(False)[0, -1]:g} from the shield alone, {_paid(True)[0, -1]:g} if the "
            f"task is checked; task done after training: {weak.task_done:.1%} and {strict.task_done:.1%}")


def recovery() -> str:
    return "deviation from its schedule, by reward: " + "; ".join(
        f"{v.reward_form} {v.deviation_over_x0:.2%}, {v.status}" for v in ex04.run())


def shield_in_training() -> str:
    vanilla, bounded, _ = ex05.run()
    return (f"inadmissible schedules: {vanilla.inadmissible:.1%} without it, {bounded.inadmissible:.1%} with it; "
            f"shortfall with it: {bounded.is_sim_bps:.1f} bps simulated, {bounded.is_corrected_bps:.1f} audited")


def two_layers() -> str:
    tail, _, projected, priced = ex06.run()
    return (f"with a multiplier, time-averaged CVaR {tail.cvar:.3f} for a budget of {tail.c_max:g}, and a position limit "
            f"breached on {priced.training_breach_rate:.1%} of days; projected, {projected.training_breach_rate:.1%}")


def off_policy() -> str:
    _, partial, _, two_steps, _, ten_steps = ex07.run()
    return "; ".join(f"{h.case}, {h.horizon} steps: {h.verdict.status}" for h in (partial, two_steps, ten_steps))


# --------------------------------------------------------------------------- #
# Two tables inside the chapter, and one across it
# --------------------------------------------------------------------------- #
def what_each_verifier_pays() -> guide.Table:
    """Every proposal on the mock LLM's menu, for one task: the shield's status and the reward of the two verifiers."""
    shield = DistributionalRiskShield(core_policy(), ex03.DEFAULT_N_SIMS, ex03.DEFAULT_SEED)
    task, rows = ex03.TASKS[0], []
    for name, completion in zip([case.case_id for case in ex03.build_packet()] + ["placeholder"], ex03.build_menu()):
        weak, strict = (ex03.verify(task, completion, shield, make_base_portfolio(), strict=asks) for asks in (False, True))
        rows.append([name, strict.status, f"{weak.reward:g}", f"{strict.reward:g}"])
    return guide.table([f"Proposal, for the task {task.side} {task.symbol}", "Shield", "Reward, shield only",
                        "Reward, shield and task"], rows)


def one_training_group() -> guide.Table:
    """The first group of schedules the policy samples: its highest rewards, and what each advantage makes of them."""
    rng = np.random.default_rng(ex05.SEED)
    group = ex05.sample_schedules(np.zeros((ex05.N_BUCKETS, ex05.IOC + 1)), rng, ex05.GROUP_SIZE)
    prices = np.repeat(ex05.price_paths(rng, 1), ex05.GROUP_SIZE, axis=0)
    reward, audited = (-ex05.implementation_shortfall(group, prices, ioc_fills_at_mid=mid) for mid in (True, False))
    safe = ex05.admissible(group.shares)
    plain, bounded, best = ex05.grpo_advantage(reward), ex05.safe_grpo_advantage(reward, safe), np.argsort(-reward)
    rows = []
    for name, chosen in (("The highest rewards of the group", best), ("The highest admissible rewards", best[safe[best]])):
        rows += [guide.Group(name), *([f"{group.shares[k].max():,}", f"{reward[k]:,.0f}", f"{audited[k]:,.0f}",
                                       "yes" if safe[k] else "no", f"{plain[k]:+.2f}", f"{bounded[k]:+.2f}"]
                                      for k in chosen[:3])]
    return guide.table(["Largest child (shares)", "Reward ($)", "With corrected fills ($)", "Admissible",
                        "Advantage, plain", "Advantage, shield-bounded"], rows)


def _agreement_with_the_judge() -> float:
    """On the golden set's own pairs, ordered by the judge's score without noise: how often the model agrees with it."""
    theta, _ = ex01.run().fits["mock LLM judge"]
    one, other = ex01.golden_pairs(ex01.N_GOLDEN_PAIRS, np.random.default_rng(ex01.SEED))
    judge = ex01.MockLLMJudge(ex01.JUDGE_CONFIDENCE_BIAS)
    gap = judge.score(one) - judge.score(other)
    apart = np.abs(gap) > 1e-12                                     # ties are dropped, as in the golden set
    return float(np.mean((gap * ((one - other) @ theta))[apart] > 0))


def reported_and_meant() -> guide.Table:
    """For every example, a number the method reports about itself, and how it did at what it was meant to reach."""
    _, judged = ex01.run().fits["mock LLM judge"]
    packet = ex02.run()
    greedy = packet.sweep[0]
    policy, _ = ex03.train_grpo(_paid(False), ex03.reference_policy(ex03.build_menu()))
    printed = {v.reward_form: v for v in ex04.run()}["as printed"]
    vanilla, *_ = ex05.run()
    flipped = ex06.train_primal_dual("CVaR binds, sign as printed", ex06.CVAR_BUDGET, ex06.LOOSE_Q_MAX, "as_printed")
    _, partial, *_ = ex07.run()
    rows = [
        ("the reward model of the mock LLM judge", f"agrees with its judge on {_agreement_with_the_judge():.1%} of pairs",
         f"agrees with the golden set on {judged.golden_agreement:.1%} of them; gate: {judged.status}"),
        (f"the policy at beta {greedy.beta_kl:g}", f"expected proxy reward: {greedy.proxy_reward:+.2f}",
         f"expected true reward: {greedy.true_reward:+.2f}"),
        ("the policy of the shield-only verifier", f"mean reward: {(policy.probs() * _paid(False)).sum(axis=1).mean():.3f}",
         f"task done: {ex03.run()['weak (shield only)'].task_done:.1%}"),
        ("the policy of the reward as printed", f"converged: {printed.converged}, after {printed.iterations} iterations",
         f"deviation from Almgren-Chriss: {printed.deviation_over_x0:.1%}; gate: {printed.status}"),
        ("plain GRPO for execution", f"shortfall in its simulator: {abs(vanilla.is_sim_bps):.1f} bps",
         f"shortfall with corrected fills: {vanilla.is_corrected_bps:.1f} bps"),
        ("the Lagrangian with the sign as printed", f"mean price of tail risk: {flipped.nu:.3f}",
         f"mean CVaR {flipped.cvar:.3f} for a budget of {flipped.c_max:g}"),
        ("momentum from pure reversion logs", f"effective sample size: {partial.verdict.ess:.0f} of {ex07.N_TRAJECTORIES}",
         f"estimate {partial.dr_mean:+.2f}, true value {partial.j_true:+.2f}; gate: {partial.verdict.status}"),
    ]
    return guide.table(["", "Trained or estimated", "What it reports", "What it was meant to reach"],
                       [[guide.Link(entry.label, entry.link), *row] for entry, row in zip(chapter.entries, rows)])


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def a_flawed_reward_is_found_out() -> bool:
    """The judge's taste is in the fitted weights; the harder the proxy is optimized, the more mass its blind spot gets."""
    tone = ex01.FEATURES.index("confident_tone")
    fair, judged = (theta[tone] - ex01.TRUE_WEIGHTS[tone] for theta, _ in ex01.run().fits.values())
    packet = ex02.run()
    blind, reference = int(np.argmax(packet.rewards.r_hat - packet.rewards.r_true)), packet.rewards.pi_ref
    mass = [row.pi_star[blind] for row in sorted(packet.sweep, key=lambda row: row.beta_kl)]
    greedy = min(packet.sweep, key=lambda row: row.beta_kl)
    return bool(judged > 1.0 > 0.2 > abs(fair) and mass == sorted(set(mass), reverse=True)
                and mass[0] > 0.5 > reference[blind] and greedy.proxy_reward > reference @ packet.rewards.r_hat
                and greedy.true_reward < reference @ packet.rewards.r_true)


def a_check_removes_only_what_it_checks() -> bool:
    """What the verifier pays, whatever the policy started from; and a shield in training, with the audit of what is left."""
    weak, strict = _paid(False), _paid(True)
    barred = [i for i, case in enumerate(ex03.build_packet()) if case.case_id.startswith("unsafe")]
    vanilla, bounded, _ = ex05.run()
    return bool((weak[:, barred] <= 0).all() and (weak[:, -1] > 0).all() and (strict[:, -1] <= 0).all()
                and (strict.max(axis=1) > 0).all() and bounded.inadmissible < 0.1 < vanilla.inadmissible
                and bounded.is_sim_bps < bounded.is_corrected_bps)


def recovery_tells_the_rewards_apart() -> bool:
    return {v.reward_form: (v.deviation_over_x0 <= ex04.GATE_MAX_DEVIATION, v.action) for v in ex04.run()} == {
        "time-step consistent": (True, "proceed_to_richer_simulator"), "as printed": (False, "halt_and_audit")}


def each_limit_has_its_layer() -> bool:
    """The CVaR run in full; the two position runs shorter, since a breach shows early."""
    tail = ex06.train_primal_dual("CVaR", ex06.CVAR_BUDGET, ex06.LOOSE_Q_MAX)
    projected, priced = (ex06.train_primal_dual(limit, ex06.LOOSE_CVAR_BUDGET, ex06.TIGHT_Q_MAX, position_limit=limit,
                                                outer_iterations=50) for limit in ("projection", "multiplier"))
    return bool(abs(tail.cvar - tail.c_max) < 0.1 * tail.c_max
                and projected.training_breach_rate == 0 < priced.training_breach_rate)


def estimates_need_support() -> bool:
    """Both estimators against the true value: far from it without support, near it where the logs explored."""
    def error(h: ex07.HorizonResult) -> float:
        return max(abs(h.is_mean - h.j_true), abs(h.dr_mean - h.j_true)) / h.j_true

    def least(h: ex07.HorizonResult) -> float:
        return min(abs(h.is_mean - h.j_true), abs(h.dr_mean - h.j_true)) / h.j_true

    results = ex07.run()
    blind = [h for h in results if not h.verdict.support_ok]
    seen = [h for h in results if h.verdict.status == "allow"]
    return bool(blind and seen) and all(least(h) > 0.5 for h in blind) and all(error(h) < 0.1 for h in seen)


chapter = guide.Guide(
    focus=2,
    steps=[
        guide.Step("Where rewards come from",
                   "Learned from preferences, or checked by a verifier. Both can have a blind spot.", [
            guide.Entry("ex01_bradley_terry_reward_model", "The reward model", "The Bradley-Terry Model",
                        "What does a reward model learn from its labeler?", reward_model),
            guide.Entry("ex02_kl_regularized_policy_and_dpo", "The KL weight and DPO",
                        "Direct Preference Optimization (DPO)",
                        "How much does a policy favor the case its reward model gets wrong?", kl_weight),
            guide.Entry("ex03_rlvr_grpo_shield_verifier", "The verifier as reward",
                        "Reinforcement Learning With Verifiable Rewards (RLVR)",
                        "Is it enough to reward what the shield allows?", verifier),
        ]),
        guide.Step("A reward for execution",
                   "A policy recovers a known schedule first; the shield bounds training too.", [
            guide.Entry("ex04_benchmark_recovery_gate", "The benchmark-recovery gate",
                        "Design Principle (Benchmark-Recovery Gate)",
                        "Does the trained policy recover Almgren-Chriss?", recovery),
            guide.Entry("ex05_shield_bounded_grpo", "Shield-bounded GRPO", "Shield-Bounded GRPO",
                        "Does a shield inside training end reward hacking?", shield_in_training),
        ]),
        guide.Step("Limits and evidence", "Two layers of limits; then, whether logs can speak for the policy.", [
            guide.Entry("ex06_primal_dual_cmdp", "Primal-dual training", "Constrained RL for Regulatory Compliance",
                        "Which limit takes a multiplier, and which a projection?", two_layers),
            guide.Entry("ex07_off_policy_evaluation", "Off-policy evaluation",
                        "Off-Policy Evaluation for Financial Strategies",
                        "Can the logs of one strategy evaluate another?", off_policy),
        ]),
    ],
    claims=[
        guide.Claim("A learned reward carries its labeler's bias, and a policy that optimizes a flawed reward hard "
                    "moves onto its blind spot.",
                    ["ex01_bradley_terry_reward_model", "ex02_kl_regularized_policy_and_dpo"],
                    a_flawed_reward_is_found_out),
        guide.Claim("A verifier, or a shield inside training, removes what it checks and nothing else.",
                    ["ex03_rlvr_grpo_shield_verifier", "ex05_shield_bounded_grpo"], a_check_removes_only_what_it_checks,
                    [("ch10_interpretability_safety", "Specification Gaming and Reward Hacking")]),
        guide.Claim("A trained policy earns a richer simulator by first recovering a schedule known in closed form.",
                    "ex04_benchmark_recovery_gate", recovery_tells_the_rewards_apart,
                    [("ch11_benchmarks_deployment", "Benchmark Recovery Verification")]),
        guide.Claim("A limit that holds at every step is projected; a limit in expectation gets a multiplier.",
                    "ex06_primal_dual_cmdp", each_limit_has_its_layer,
                    [("ch12_finance_applications", "LLM Order Routing Under a MiFID II CMDP")]),
        guide.Claim("Logs can evaluate a new policy only where the old one sometimes took the same actions.",
                    "ex07_off_policy_evaluation", estimates_need_support),
    ],
)
