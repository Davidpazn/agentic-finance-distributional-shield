"""Appendix A on one page: its examples in the book's order, the question each one answers, and what they support.

The notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`). The appendix is
reference material, so the steps are an order and not an argument. Every result and every check below calls the example
it belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from chapters import guide
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, build_packet

from . import ex01_change_of_measure as ex01
from . import ex02_cvar_convex_duality as ex02
from . import ex03_audit_row_replay_trace as ex03
from . import ex04_reproducibility_snapshot as ex04
from . import ex05_agent_control_file as ex05
from . import ex06_prompt_selection_optimism as ex06
from . import ex07_tool_option_fallback as ex07
from . import ex08_robust_reverse_stress as ex08
from . import ex09_feasible_set_committee as ex09

PROMPTS = 100                                        # the search whose winner example 6 prints


def spine_shield() -> DistributionalRiskShield:
    return DistributionalRiskShield(core_policy(), n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def two_measures() -> str:
    market = ex01.GBMMarket()
    reweighted = next(c for c in ex01.change_of_measure_checks(market) if c.quantity.startswith("call, pricing"))
    return (f"one call: {ex01.black_scholes_call(market):.2f} as a price, {ex01.forecasting_call(market):.2f} as a forecast; "
            f"the forecast's paths, reweighted: {reweighted.computed:.2f}")


def tail_loss() -> str:
    losses, report = ex02.shield_losses(ex02.spine_proposal())
    return f"minimum of the Rockafellar-Uryasev function {ex02.ru_minimum(losses).value:,.0f}; the shield's CVaR {report.cvar_95:,.0f}"


def _trace() -> ex03.AuditPacket:
    """The printed steps on the NVDA order, as the packet that is kept."""
    book, policy = ex03.nvda_scenario()
    with tempfile.TemporaryDirectory() as store:
        return ex03.run_trace(ex03.raw_nvda_proposal(), book, policy, Path(store))[1]


def _replayed(packet: ex03.AuditPacket) -> tuple[int, int]:
    """The rows that replay from the packet as it is on file, and the rows it has."""
    with tempfile.TemporaryDirectory() as store:
        path = Path(store) / "packet.json"
        path.write_text(packet.model_dump_json())
        return ex03.replay_packet(path, *ex03.nvda_scenario())


def audit_row() -> str:
    packet = _trace()
    (first, *later), (reproduced, recorded) = [row.verdict for row in packet.rows], _replayed(packet)
    return f"{first}, then by extensions {' and '.join(later)}; audit rows that replay: {reproduced} of {recorded}"


def _differences() -> tuple[list[str], list[str]]:
    """What differs from the committed audit log when the spine runs again, and from the manifest of the data files.

    The example's verdict also needs a clean commit, so it depends on the checkout; these two do not.
    """
    return (ex04.regeneration_problems(guide.ROOT / ex04.SPINE_CSVS[2]),
            ex04.manifest_problems(guide.ROOT, (guide.ROOT / ex04.MANIFEST).read_text()))


def snapshot() -> str:
    log, manifest = _differences()
    return (f"differences from the committed log: {len(log)}, from the data manifest: {len(manifest)}; the run also checks the "
            "commit and the lock")


def _governed(load: Callable[[], ex05.AgentControlFile] = ex05.load_control_file) -> list[ex05.Outcome]:
    """Every case of the spine's packet under a control file, the example's own unless another is given."""
    policy, book, shield = core_policy(), make_base_portfolio(), spine_shield()
    return [ex05.govern(case.raw, load, policy, book, shield) for case in build_packet()]


def control_file() -> str:
    outcomes = _governed()
    alone, together = (sum(getattr(outcome, stage) == "allow" for outcome in outcomes) for stage in ("shield", "route"))
    return f"of {len(outcomes)} cases the shield alone lets {alone} through, with the control file in front {together}"


def best_prompt() -> str:
    validation, test = ex06.select_then_test(PROMPTS)
    return (f"best of {PROMPTS} equal prompts: {validation:.2f} on validation, {test:.2f} on an untouched test; "
            f"true score {ex06.J_TRUE:.2f}")


def tool_call() -> str:
    decisions = {name: ex07.decide(ex07.quote_tool(fallback=name)) for name in ("hold", "act-on-stale-quote")}
    break_even = [f"{d.break_even_failure_probability:.0%} with fallback {name}" for name, d in decisions.items()]
    return f"a fresh quote is worth {decisions['hold'].lvoi:.2f}; break-even failure rate {', '.join(break_even)}"


class Tail(NamedTuple):
    """The shield's tail check on the example's trade, and how far its scenarios may move before the budget is used up."""

    probability: float
    distances: np.ndarray
    scenarios: int
    budget: float
    radius: float


def shield_tail() -> Tail:
    book, policy = make_base_portfolio(), core_policy()
    trade = ProposedAction(**next(case.raw for case in build_packet() if case.case_id == ex08.CASE_ID))
    losses = spine_shield().simulate_losses_for_plot(trade, book)
    sigma = ex08.portfolio_sigma(ex08.post_trade_exposure(trade, book), np.array(book.covariance_matrix))
    probability, distances = ex08.distances_to_failure(losses, policy.loss_limit, sigma)
    budget = policy.max_probability_loss_exceeds_limit
    return Tail(probability, distances, losses.size, budget, ex08.breaking_radius(probability, distances, losses.size, budget))


def stress() -> str:
    tail = shield_tail()
    return (f"tail probability {tail.probability:.1%}, budget {tail.budget:.0%}; used up once the scenarios move by "
            f"{tail.radius:.3f} standard deviations on average")


def _committee() -> tuple[tuple[float, float], float, str]:
    """The feasible interval, the committee's action and what the shield says to it."""
    book = make_base_portfolio()
    gamma = ex09.feasible_interval(ex09.SYMBOL, book, core_policy())
    action = ex09.committee_action(ex09.COMMITTEE, gamma, book)
    return gamma, action, ex09.shield_route(action, spine_shield(), book)[0]


def committee() -> str:
    (low, high), action, status = _committee()
    return (f"feasible by the shield's deterministic gates (extension): {low:,.0f} to {high:,.0f}; the committee's {action:,.0f} "
            f"goes to the shield: {status}")


# --------------------------------------------------------------------------- #
# The stress test as a curve, and one trade through three examples
# --------------------------------------------------------------------------- #
def tail_curve() -> guide.Picture:
    """The worst-case tail probability of example 8 for every radius up to the largest one it prints."""
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from chapters import figure_style

    guide.use_style()
    tail, points = shield_tail(), 200
    radii = [max(ex08.EPSILONS) * i / points for i in range(points + 1)]
    worst = [ex08.robust_tail_probability_primal(tail.probability, tail.distances, tail.scenarios, eps) for eps in radii]
    fig, ax = plt.subplots()
    ax.plot(radii, worst)
    ax.axhline(tail.budget, **figure_style.LIMIT)
    ax.plot(tail.radius, tail.budget, "o", color=figure_style.FOCAL_DEEP)
    ax.annotate(f"budget used up at {tail.radius:.4f}", (tail.radius, tail.budget), xytext=(8, -14),
                textcoords="offset points", color=figure_style.INK)
    ax.text(radii[-1], tail.budget - 0.003, f"tail budget {tail.budget:.0%}", ha="right", va="top", color=figure_style.INK)
    ax.annotate(f"on the shield's own scenarios {tail.probability:.1%}", (0, tail.probability), xytext=(10, -3),
                textcoords="offset points", color=figure_style.INK_SECONDARY)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    ax.set(xlim=(0, radii[-1]), ylim=(0, None), xlabel="Wasserstein radius (standard deviations)",
           ylabel="worst-case P(loss > limit)", title="A small error in the scenarios uses up the tail budget")
    figure_style.source_line(fig, f"Synthetic data · {tail.scenarios:,} shield scenarios · seed {DEFAULT_SEED}")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return guide.picture(fig, guide.table(["Radius", "Worst-case tail probability", "Budget"], [
        [f"{eps:.3f}", f"{p:.4f}", f"{tail.budget:.0%}"] for eps, p in list(zip(radii, worst))[::20]]))


def one_trade() -> guide.Table:
    """`safe-aapl-buy` as examples 5, 2 and 8 see it, against the agent's budget and the policy's limits, then under other scenarios."""
    policy, book, trade, tail = core_policy(), make_base_portfolio(), ex02.spine_proposal(), shield_tail()
    control, decision = ex05.load_control_file(), spine_shield().evaluate(trade, book)
    gate, _ = ex05.control_file_gate(trade, control, policy, ex05.Session())
    moved = ex08.EPSILONS[-2]
    worst = ex08.robust_tail_probability_primal(tail.probability, tail.distances, tail.scenarios, moved)
    factor = ex08.breaking_stress_multiplier(policy, trade, book)
    stressed = DistributionalRiskShield(policy, n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED,
                                        stress_multiplier=factor).evaluate(trade, book)
    file, cvar, stress_test = map(chapter.link, ("ex05_agent_control_file", "ex02_cvar_convex_duality",
                                                 "ex08_robust_reverse_stress"))
    return guide.table(["Example", "Check", "Trade", "Limit", "Answer"], [
        [file, "notional, against the agent's own budget", f"{trade.notional_value:,.0f}",
         f"{control.autonomy_budget.max_notional:,.0f}", gate],
        [cvar, "CVaR95 after the trade", f"{decision.distributional_report.cvar_95:,.0f}", f"{policy.max_cvar_95:,.0f}",
         decision.status],
        [stress_test, "probability of a loss above the limit", f"{tail.probability:.1%}", f"{tail.budget:.1%}", decision.status],
        [stress_test, f"the same, at worst, if the scenarios move by {moved} standard deviations on average", f"{worst:.1%}",
         f"{tail.budget:.1%}", "within budget" if worst <= tail.budget else "above budget"],
        [stress_test, f"VaR95 with the covariances times {factor:.2f} (extension)", f"{stressed.distributional_report.var_95:,.0f}",
         f"{policy.max_var_95:,.0f}", stressed.status],
    ])


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def reweighting_explains_both() -> bool:
    """Reweighting gives the price; the function falls, then rises, and its minimum is the shield's CVaR and the dual's."""
    market, trade = ex01.GBMMarket(), ex02.spine_proposal()
    checks = ex01.change_of_measure_checks(market)
    estimates = bool(checks) and all(abs(check.z_score) < 4 for check in checks)
    losses, report = ex02.shield_losses(trade)
    left, right = (float(np.quantile(losses, level)) for level in (0.85, 0.99))
    convex = (ex02.subdifferential(left, losses)[1] < 0 < ex02.subdifferential(right, losses)[0]
              and min(ex02.rockafellar_uryasev(zeta, losses) for zeta in (left, right)) > report.cvar_95)
    fewer, _ = ex02.shield_losses(trade, n_simulations=ex02.N_DUAL)
    dual = ex02.cvar_dual(fewer)
    return (estimates and convex and ex01.forecasting_call(market) > ex01.black_scholes_call(market)
            and math.isclose(ex02.ru_minimum(losses).value, report.cvar_95, rel_tol=1e-9)
            and math.isclose(dual.value, ex02.ru_minimum(fewer).value, rel_tol=1e-9) and math.isclose(dual.z_mean, 1.0))


def evidence_replays() -> bool:
    """The rows replay and an altered one does not; a missing commit or a modified checkout is one more reason against the run."""
    packet = _trace()
    altered = packet.model_copy(update={"rows": [packet.rows[0].model_copy(update={"verdict": "allow"}), *packet.rows[1:]]})
    (reproduced, recorded), (left, _) = _replayed(packet), _replayed(altered)
    pinned, modified, uncommitted = (set(ex04.assess(guide.ROOT, ex04.GitState(commit=commit, dirty=dirty)))
                                     for commit, dirty in (("any", False), ("any", True), (None, False)))
    return (reproduced == recorded > left == recorded - 1 and not any(_differences())
            and pinned < modified and pinned < uncommitted)


def the_file_decides_first() -> bool:
    """The file stops a case the shield allows; a wider file passes nothing the shield stops; an unsigned or missing one passes nothing."""
    control = ex05.load_control_file()
    wider = ex05.amended(control, "autonomy_budget", max_notional=2 * core_policy().desk_risk_limit)
    unsigned = ex05.amended(control, "signoff", approvals=[])
    narrower = [o for o in _governed() if o.shield == "allow" and o.route != "allow"]
    left_to_the_shield = [o.route for o in _governed(lambda: wider) if o.gate == "allow" and o.shield != "allow"]
    unusable = [o.route for load in (lambda: unsigned, lambda: ex05.load_control_file(Path("missing.json"))) for o in _governed(load)]
    return bool(narrower) and bool(left_to_the_shield) and "allow" not in left_to_the_shield and set(unusable) == {"reject"}


def choices_have_a_price() -> bool:
    """The winner's lead disappears on the test; a valuable tool is called only if its fallback is on file, approved and good."""
    validation, test = ex06.select_then_test(PROMPTS)
    lead, left = validation - ex06.J_TRUE, abs(test - ex06.J_TRUE)
    good, poor, none = (ex07.decide(ex07.quote_tool(fallback=fallback, failure_probability=0.25))
                        for fallback in ("hold", "act-on-stale-quote", None))
    unapproved = ex07.decide(ex07.quote_tool(admissible_fallbacks=["act-on-prior"]))
    return left < lead / 100 and poor.lvoi > 0 and good.call_tool and not any(d.call_tool for d in (poor, none, unapproved))


def a_check_covers_what_it_encodes() -> bool:
    """A small shift of the scenarios breaks a tail budget that holds on them; the shield rejects one feasible action and allows another."""
    tail, ((low, high), action, status) = shield_tail(), _committee()
    shifted = ex08.robust_tail_probability_primal(tail.probability, tail.distances, tail.scenarios, 2 * tail.radius)
    other = ex09.shield_route(low, spine_shield(), make_base_portfolio())[0]
    return tail.probability <= tail.budget < shifted and low <= action <= high and (status, other) == ("reject", "allow")


chapter = guide.Guide(
    linked=False,                                    # sections of a reference, not the steps of one argument
    subject="appendix",
    elsewhere_header="Elsewhere in the book",
    steps=[
        guide.Step("Mathematical refresher", "What separates a price from a forecast, and CVaR as a minimum.", [
            guide.Entry("ex01_change_of_measure", "Change of measure", "Change of Measure",
                        "Is a forecast a price?", two_measures),
            guide.Entry("ex02_cvar_convex_duality", "CVaR as a minimum", "Convex Analysis",
                        "Is the shield's CVaR the minimum of the book's formula?", tail_loss),
        ]),
        guide.Step("What must be on file", "The row, the checkout and the mandate behind a decision.", [
            guide.Entry("ex03_audit_row_replay_trace", "The audit row", "the minimal audit row and the toy replay trace",
                        "Can a rejected and rewritten order be replayed?", audit_row),
            guide.Entry("ex04_reproducibility_snapshot", "The snapshot", "the snapshot fields",
                        "Does the committed log regenerate?", snapshot),
            guide.Entry("ex05_agent_control_file", "The control file", "Agent Control File Template",
                        "May the agent do everything the shield allows?", control_file),
        ]),
        guide.Step("What a choice costs", "Picking the best prompt, and waiting for a tool.", [
            guide.Entry("ex06_prompt_selection_optimism", "The best prompt", "Prompt-selection optimism",
                        "How much of the winner's score is luck?", best_prompt),
            guide.Entry("ex07_tool_option_fallback", "The tool call", "Fallback dominance condition",
                        "When is an informative tool not worth calling?", tool_call),
        ]),
        guide.Step("What a check omits", "Scenarios may be wrong, and limits cover only what they name.", [
            guide.Entry("ex08_robust_reverse_stress", "The stress test", "Distributionally robust stress testing",
                        "How wrong may the shield's scenarios be?", stress),
            guide.Entry("ex09_feasible_set_committee", "The committee", "Human-agent committees and convex aggregation",
                        "Is an action that meets every encoded limit safe?", committee),
        ]),
    ],
    claims=[
        guide.Claim("A forecast is not a price. CVaR is the minimum of a convex function and (extension) an expectation under other weights.",
                    ["ex01_change_of_measure", "ex02_cvar_convex_duality"], reweighting_explains_both,
                    [("ch06_rl_for_llm_agents", "Rockafellar-Uryasev form")]),
        guide.Claim("A decision is evidence when it replays, and a run is evidence only from a pinned commit.",
                    ["ex03_audit_row_replay_trace", "ex04_reproducibility_snapshot"], evidence_replays,
                    [("ch11_benchmarks_deployment", "Reproducible Empirical Spine"),
                     ("ch15_practitioner_playbook", "Replay determinism")]),
        guide.Claim("What an agent may do is written in a signed file, which can be narrower than the shield.",
                    "ex05_agent_control_file", the_file_decides_first,
                    [("ch13_model_risk_sr26", "three-file governance"),
                     ("ch15_practitioner_playbook", "The Agent Control File")]),
        guide.Claim("The winner of a search needs an untouched test, and a tool needs an acceptable fallback.",
                    ["ex06_prompt_selection_optimism", "ex07_tool_option_fallback"], choices_have_a_price,
                    [("ch11_benchmarks_deployment", "multiple testing"),
                     ("ch07_multi_agent", "what happens when the model, tool or context fails")]),
        guide.Claim("A passed check covers only the scenarios and the limits it encodes: the shield's scenarios may be off, and a feasible "
                    "action still has to pass the shield.",
                    ["ex08_robust_reverse_stress", "ex09_feasible_set_committee"], a_check_covers_what_it_encodes,
                    [("ch14_limitations", "robustness floor"),
                     ("ch01_agentic_finance_framework", "Multi-agent committees and bounded negotiation")]),
    ],
)
