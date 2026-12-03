"""Chapter 5 on one page: the steps of its argument, the question each example answers, and the claims it supports.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`).
Every result and every check below calls the example it belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

import inspect
from collections import Counter
from functools import lru_cache
from typing import Any

import numpy as np

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from chapters import guide
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

from . import ex01_predictor_vs_controller as ex01
from . import ex02_five_obstructions as ex02
from . import ex03_self_financing_frictions as ex03
from . import ex04_belief_filtering as ex04
from . import ex05_lqg_value_loss as ex05
from . import ex06_reflexivity_gate as ex06
from . import ex07_entropy_gibbs_policy as ex07
from . import ex08_receding_horizon_shield as ex08

# One run of each slower example serves the table, the figures and the checks.
scenarios = lru_cache(maxsize=None)(ex01.run_scenarios)
second_buy = lru_cache(maxsize=None)(ex02.constraints_are_endogenous)
edge = lru_cache(maxsize=None)(ex03.edge_over_paths)
losses = lru_cache(maxsize=None)(ex05.value_loss_table)
regimes = lru_cache(maxsize=None)(ex06.regime_decisions)
reference = lru_cache(maxsize=None)(lambda: ex07.admissible_reference(make_base_portfolio()))
episode = lru_cache(maxsize=None)(ex08.run_episode)


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def controller() -> str:
    calm, spread, *_ = scenarios()
    verdicts = Counter(row["status"] for row in scenarios())
    return (f"a size (one mean, two variances: USD {calm['a_star']:,.0f} and {spread['a_star']:,.0f}) and a verdict "
            f"({', '.join(f'{n} {status}' for status, n in verdicts.items())})")


def obstructions() -> str:
    plan, crowded = ex02.myopic_optimization_is_generically_suboptimal(), _at_capacity()
    return (f"the same buy twice: {', then '.join(row['status'] for row in second_buy())}; greedy selling costs "
            f"{-plan['greedy_value']:.1f}, Bellman {-plan['bellman_value']:.1f}; a Sharpe of "
            f"{crowded['sharpe_predicted']:.2f} becomes {crowded['sharpe_realised']:.2f}")


def _at_capacity() -> dict[str, float]:
    """Obstruction 5 at the largest own capital for which the strategy still earns something."""
    return [row for row in ex02.data_generating_process_is_an_equilibrium_object() if row["sharpe_realised"] > 0][-1]


def frictions() -> str:
    left = sorted(edge()["left"].items(), key=lambda item: -item[1][0])
    return (f"of USD {edge()['expected'] / 1e6:.1f}M, on average over {ex03.N_PATHS} paths: "
            + ", ".join(f"{_words(m)} {share:+.0%}" for m, (share, _) in left))


def _words(name: str) -> str:
    return name.replace("_", " ")


def _keeps_the_history() -> bool:
    """Whether the Kalman belief, updated step by step, is the posterior computed from all observations at once."""
    _, o = ex04.simulate()
    means, covariances, _ = ex04.kalman_filter(o)
    at_once = {t: ex04.batch_posterior(o, t) for t in (1, 10, 30, 60)}
    return all(np.allclose(means[t], mean, rtol=0, atol=1e-9) and np.allclose(covariances[t], covariance, rtol=0, atol=1e-9)
               for t, (mean, covariance) in at_once.items())


def filtering() -> str:
    heavy = next(row for row in ex04.filter_accuracy() if row["heavy_tails"])
    return (f"{'nothing' if _keeps_the_history() else 'something'} against the posterior on the whole history; with outliers the Kalman "
            f"error is {heavy['kf_rmse']:.2f}, a particle filter's {heavy['pf_rmse']:.2f}")


def value_loss() -> str:
    table = losses()
    rows, ratios = table["rows"], [row["endo_loop"] / table["idle_loss"] for row in table["rows"]]
    return (f"it covers the loss in {sum(row['endo_loop'] >= row['loss'] for row in rows)} of {len(rows)} channels (extension: its modulus), "
            f"but is {min(ratios):.1f} to {max(ratios):,.0f} times the loss of doing nothing")


def _buy() -> float:
    """The one buy that example 6 puts to its gate in every regime."""
    return float(inspect.signature(ex06.regime_decisions).parameters["notional"].default)


def reflexivity() -> str:
    limits = [d.notional_authority for d in regimes().values() if d.status != "escalate" and d.notional_authority]
    return (f"a buy of USD {_buy():,.0f}: " + ", ".join(f"{name} {d.status}" for name, d in regimes().items())
            + f"; the limit falls from USD {max(limits):,.0f} to {min(limits):,.0f}")


def _best_sizes() -> tuple[float, float]:
    """The best size without limits, and the best one that the shield admits."""
    score, admitted = ex07.score(ex07.GRID), reference() > 0
    return (ex07.MEAN / (ex07.GAMMA_MV + ex07.LAMBDA_MV * ex07.VAR),
            float(ex07.GRID[admitted][np.argmax(score[admitted])]))


def exploration() -> str:
    outside = max(row["p_inadmissible"] for row in ex07.tau_sweep(reference()))
    free, admitted = _best_sizes()
    return (f"{outside:.0%} at each of {len(ex07.TAUS)} temperatures, as its reference has none; its best size is USD {admitted:,.0f}, "
            f"not the unconstrained {free:,.0f}")


def horizon() -> str:
    myopic, planned = episode(ex08.phi_zero)[-1], episode(ex08.phi_almgren_chriss)[-1]
    return (f"without it, USD {myopic['inventory_after']:,.0f} is left at the deadline ({myopic['status']}); with an "
            f"Almgren-Chriss value, USD {planned['inventory_after']:,.0f}")


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def only_a_controller_sizes() -> bool:
    """A bare signal is no order; one mean gives two sizes; the verdict is the shield's; a missing or malformed belief gives no order."""
    calm, spread, *_ = scenarios()
    broken = [row for row in scenarios() if row["a_star"] is None]
    sized = [row for row in scenarios() if row["proposal"] is not None]
    return (bool(ex01.predictor_signal_as_order("AAPL", "BUY")) and calm["a_star"] > 2 * spread["a_star"]
            and all(row["status"] == _verdict(**row["proposal"]) for row in sized) and {row["status"] for row in sized} == {"allow", "reject"}
            and bool(broken) and all(row["status"] == "reject" and row["proposal"] is None for row in broken))


def _verdict(**proposal: Any) -> str:
    """What a shield of our own says to an order on the base portfolio."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    return shield.evaluate(ProposedAction(**proposal), make_base_portfolio()).status


def _buy_aapl(notional: float) -> str:
    return _verdict(symbol="AAPL", side="BUY", notional_value=float(notional), rationale="the chapter's buy")


def every_obstruction_is_there() -> bool:
    """The price moves with the trade, the limit with the book, the Sharpe ratio with the capital; and the other two obstructions."""
    biased = [row for row in ex02.price_depends_on_action() if row["u"] != 0]
    first, other = ex02.point_forecasts_are_generically_insufficient()
    plan, capital = ex02.myopic_optimization_is_generically_suboptimal(), ex02.data_generating_process_is_an_equilibrium_object()
    sharpe = [row["sharpe_realised"] for row in capital]
    return (all(abs(row["bias_mc"] - row["bias_theory"]) < 0.01 < abs(row["bias_theory"]) for row in biased)
            and first["a_star"] != other["a_star"] and [row["status"] for row in second_buy()] == ["allow", "reject"]
            and plan["bellman_value"] > plan["greedy_value"] and all(more > less for more, less in zip(sharpe, sharpe[1:])))


def _escalated() -> tuple[float, float]:
    """The share of windows in which the belief-health gate escalates, before and after the unannounced break."""
    status = ex04.gate_timeline()
    before, after = status[ex04.NIS_WINDOW - 1:ex04.BREAK_AT - 1], status[ex04.BREAK_AT - 1:]
    return before.count("escalate") / len(before), after.count("escalate") / len(after)


def the_state_is_whole() -> bool:
    """Wealth is trading gains and interest less costs, and each cost form takes at least 95% of the edge; the belief is the posterior
    on the whole history. The gates refuse a ledger with an unexplained gain and a belief whose model has broken."""
    ledgers = ex03.cost_comparison()
    adds_up = all(abs(row["dW"] - (row["trading"] + row["interest"] - row["costs"])) < 1 for row in ledgers)
    before, after = _escalated()
    return (adds_up and sum(row["costs"] > 0 for row in ledgers) == 3 and all(share < 0.05 for share, _ in edge()["left"].values())
            and _keeps_the_history()
            and all(row["status"] == "allow" for row in ledgers) and ex03.reconcile(ex03.tampered_ledger()).status == "reject"
            and before == 0 and after > 0.9)


def the_bound_holds_and_is_vacuous() -> bool:
    """In every channel: no finite bound from the printed modulus; the one from the closed loop is above the loss, and above doing nothing."""
    table = losses()
    return bool(table["rows"]) and all(not np.isfinite(row["endo_printed"]) and row["loss"] < row["endo_loop"] < np.inf
                                       and 0 < table["idle_loss"] < row["endo_loop"] for row in table["rows"])


def authority_falls_with_feedback() -> bool:
    """The accumulated error grows with the modulus and is the sum of the proof's recursion. The limit falls, and is enforced."""
    errors = [ex06.delta_weighted_sum(rho, ex06.T_REVIEW, 1.0) for rho in (0.5, 0.9, 1.0, 1.1)]
    proof = [ex06.delta_by_recursion(rho, ex06.T_REVIEW, 1.0) for rho in (0.5, 0.9, 1.0, 1.1)]
    calm, crowded, squeeze = sorted((d for d in regimes().values() if d.rho_ucb is not None), key=lambda d: d.rho_ucb)
    just_below = ex06.regime_decisions(notional=0.99 * crowded.notional_authority)
    just_above = ex06.regime_decisions(notional=1.01 * crowded.notional_authority)
    return (np.allclose(errors, proof) and all(less < more for less, more in zip(errors, errors[1:]))
            and calm.notional_authority > crowded.notional_authority > squeeze.notional_authority
            and [d.status for d in (calm, crowded, squeeze)] == ["allow", "reject", "escalate"] and regimes()["no data"].status == "reject"
            and just_below["crowded"].status == "allow" and just_above["crowded"].status == "reject"
            and ex06.regime_decisions(notional=1.0)["squeeze"].status == "escalate")


class _SellAllNow(ex08.MockLLMPlanner):
    """A planner whose only plan is to sell everything at once."""

    def propose(self, q: float, t: int) -> list[dict[str, Any]]:
        rest = min(ex08.H_WINDOW, ex08.T_DEADLINE - t) - 1
        return [{"plan_id": "all", "sells": [q] + [0.0] * rest, "rationale": "now"}]


def only_admissible_steps_run() -> bool:
    """No temperature gives weight to a size that a shield of our own refuses. Whatever the plan, no executed step is over the limit."""
    admitted = np.array([_buy_aapl(size) == "allow" for size in ex07.GRID])
    policies = [ex07.gibbs_policy(ex07.score(ex07.GRID), reference(), tau)[0] for tau in ex07.TAUS]
    explores = all(policy[~admitted].sum() == 0 and (policy[admitted] > 0).sum() > 1 for policy in policies)
    rows = [*episode(ex08.phi_zero), *episode(ex08.phi_almgren_chriss), *ex08.run_episode(ex08.phi_zero, planner=_SellAllNow())]
    executed = [row for row in rows if row["executed"] > 0]
    return (admitted.any() and not admitted.all() and explores and any(row["proposed"] > ex08.CHILD_LIMIT for row in rows)
            and bool(executed) and all(row["status"] == "allow" and row["executed"] <= ex08.CHILD_LIMIT for row in executed))


# --------------------------------------------------------------------------- #
# Figures for three examples
# --------------------------------------------------------------------------- #
def _axes(height: float) -> tuple[Any, Any]:
    import matplotlib.pyplot as plt

    guide.use_style()
    return plt.subplots(figsize=(7.2, height))


def _finish(fig: Any) -> None:
    from chapters import figure_style

    figure_style.source_line(fig)
    fig.tight_layout(rect=(0, 0.04, 1, 1))


def edge_after_costs() -> guide.Picture:
    """Example 3: the share of the expected edge that each cost form leaves, with the error of the mean."""
    from matplotlib.ticker import PercentFormatter

    from chapters import figure_style

    left = sorted(edge()["left"].items(), key=lambda item: item[1][0])
    fig, ax = _axes(2.6)
    ax.barh(range(len(left)), [share for _, (share, _) in left], height=0.5, color=figure_style.SILVER)
    ax.errorbar([share for _, (share, _) in left], range(len(left)), xerr=[se for _, (_, se) in left], fmt="o", markersize=5,
                color=figure_style.FOCAL_COLOR, elinewidth=1.2, zorder=3)
    ax.axvline(0, **figure_style.LIMIT)
    ax.grid(False)
    ax.set(title="What each cost form leaves of the expected edge", yticks=range(len(left)), xlabel="share of the expected edge",
           yticklabels=[_words(model) for model, _ in left])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    _finish(fig)
    return guide.picture(fig, guide.table(["Cost form", "Share left", "Standard error"], [
        [_words(model), f"{share:+.1%}", f"{se:.1%}"] for model, (share, se) in reversed(left)]))


def bound_and_loss() -> guide.Picture:
    """Example 5: the simulated loss and the bound on it, per error channel, next to the loss of doing nothing."""
    from chapters import figure_style

    table = losses()
    rows = table["rows"][::-1]
    fig, ax = _axes(2.8)
    ax.hlines(range(len(rows)), [r["loss"] for r in rows], [r["endo_loop"] for r in rows], color=figure_style.SILVER, linewidth=1)
    ax.plot([r["loss"] for r in rows], range(len(rows)), "o", markersize=6)
    ax.plot([r["endo_loop"] for r in rows], range(len(rows)), "D", markersize=5, color=figure_style.INK_SECONDARY)
    ax.axvline(table["idle_loss"], **figure_style.LIMIT)
    top = len(rows) - 1
    ax.text(rows[top]["loss"], top + 0.28, "simulated loss", fontsize=9, color=figure_style.FOCAL_COLOR, ha="center")
    ax.text(table["idle_loss"] * 1.4, top + 0.28, "bound (extension: its modulus)", fontsize=9, color=figure_style.INK_SECONDARY)
    ax.text(table["idle_loss"] * 0.85, -0.42, "loss of doing nothing", fontsize=9, ha="right", va="center")
    ax.grid(False)
    ax.set(xscale="log", ylim=(-0.7, top + 0.7), yticks=range(len(rows)), yticklabels=[r["channel"] for r in rows],
           title="The bound holds, and is wider than the loss of doing nothing", xlabel="discounted loss, log scale")
    _finish(fig)
    return guide.picture(fig, guide.table(["Error channel", "Simulated loss", "Bound", "Bound over loss of doing nothing"], [
        [r["channel"], f"{r['loss']:.3f}", f"{r['endo_loop']:,.1f}", f"{r['endo_loop'] / table['idle_loss']:,.1f}x"]
        for r in table["rows"]]))


def inventory_paths() -> guide.Picture:
    """Example 8: the inventory left at each time, without and with a terminal value."""
    from chapters import figure_style

    episodes = {"no terminal value": episode(ex08.phi_zero), "Almgren-Chriss terminal value": episode(ex08.phi_almgren_chriss)}
    left = {label: [row["inventory_after"] + row["executed"] for row in rows] for label, rows in episodes.items()}
    myopic, planned = left
    deadline = episodes[myopic][-1]
    fig, ax = _axes(3.1)
    ax.plot([x / 1e3 for x in left[myopic]], marker="o", markersize=4, **figure_style.COMPARISON)
    ax.plot([x / 1e3 for x in left[planned]], marker="o", markersize=4, **figure_style.FOCAL)
    ax.text(3, left[myopic][3] / 1e3 + 25, myopic, fontsize=9, color=figure_style.INK_SECONDARY, ha="center")
    ax.text(2.8, left[planned][3] / 1e3 - 40, planned, fontsize=9, color=figure_style.FOCAL_COLOR, ha="right")
    ax.text(deadline["t"] + 0.15, deadline["inventory_after"] / 1e3, f"{deadline['inventory_after'] / 1e3:,.0f} left: {deadline['status']}",
            fontsize=9, va="center")
    ax.set(title="Without a terminal value, selling waits until the limit stops it", xlabel="time t, with the deadline at the end",
           ylabel="AAPL left, USD thousand", xlim=(-0.3, deadline["t"] + 1.7), ylim=(-25, 680))
    _finish(fig)
    return guide.picture(fig, guide.table(["t", *left], [[t, *(f"{x:,.0f}" for x in both)]
                                                         for t, both in enumerate(zip(*left.values()))]))


# --------------------------------------------------------------------------- #
# Across the examples
# --------------------------------------------------------------------------- #
def alone_or_inside() -> guide.Table:
    """Each question answered twice: by a forecast or one step alone, and with the agent's own state, costs, limits and effects."""
    link = {entry.ref[:4]: chapter.link(entry.ref) for entry in chapter.entries}
    calm, spread, *_ = scenarios()
    pushed = ex02.price_depends_on_action()[-1]
    plan, crowded = ex02.myopic_optimization_is_generically_suboptimal(), _at_capacity()
    shares = [share for share, _ in edge()["left"].values()]
    free, admitted = _best_sizes()
    return guide.table(["Question", "Example", "A forecast or one step alone", "Inside the control problem"], [
        ["How much to buy on one expected return", link["ex01"],
         f"BUY AAPL, with no {' and no '.join(_words(field) for field in ex01.predictor_signal_as_order('AAPL', 'BUY'))}",
         f"USD {calm['a_star']:,.0f} or {spread['a_star']:,.0f}, depending on the variance"],
        ["Where the price goes while the agent buys", link["ex02"], f"a drift of {abs(pushed['forecast']):.1f}",
         f"a drift of {pushed['E_dS_mc']:.1f}, from its own trading"],
        ["Whether the same buy may be repeated", link["ex02"], second_buy()[0]["status"],
         f"{second_buy()[1]['status']}: {second_buy()[1]['reason']}"],
        ["How to sell before a deadline", link["ex02"], f"lots of {plan['greedy_schedule']}: cost {-plan['greedy_value']:.1f}",
         f"lots of {plan['bellman_schedule']}: cost {-plan['bellman_value']:.1f}"],
        [f"The Sharpe ratio with USD {crowded['own_capital_bn']:.0f}bn deployed", link["ex02"],
         f"{crowded['sharpe_predicted']:.2f}", f"{crowded['sharpe_realised']:.2f}"],
        ["The edge of a daily strategy", link["ex03"], f"USD {edge()['expected'] / 1e6:.1f}M",
         f"on average between {min(shares):+.0%} and {max(shares):+.0%} of it, after costs"],
        [f"A buy of USD {_buy():,.0f}, when agents follow each other", link["ex06"], f"{_buy_aapl(_buy())}, by the shield alone",
         "; ".join(f"{name}: {d.status}" for name, d in regimes().items() if d.rho_ucb is not None)],
        ["The best size of a buy", link["ex07"], f"USD {free:,.0f}", f"USD {admitted:,.0f}, the best the shield admits"],
    ])


chapter = guide.Guide(
    focus=1,
    steps=[
        guide.Step("Forecasts are not actions", "An order needs a controller, and five obstructions show why.", [
            guide.Entry("ex01_predictor_vs_controller", "Predictor and controller",
                        "Predictors, Controllers, and Financial Agents", "What does a controller add to a forecast?", controller),
            guide.Entry("ex02_five_obstructions", "The five obstructions", "Why Prediction Alone Fails",
                        "How does acting on a good forecast go wrong (three of the five ways)?", obstructions),
        ]),
        guide.Step("The state to control", "A ledger with every cost in it, and a filtered belief.", [
            guide.Entry("ex03_self_financing_frictions", "The ledger with frictions", "Self-Financing Dynamics With Frictions",
                        "What share of the expected edge is left after costs?", frictions),
            guide.Entry("ex04_belief_filtering", "The filtered belief", "Belief State and Filtering",
                        "What does a belief updated step by step lose?", filtering),
        ]),
        guide.Step("What errors cost", "Bounds on the loss from wrong beliefs and from reflexive flow.", [
            guide.Entry("ex05_lqg_value_loss", "The value-loss bound", "A Linear-Quadratic Instance: Explicit Constants",
                        "Is the bound on the loss tight enough to use?", value_loss),
            guide.Entry("ex06_reflexivity_gate", "The reflexivity gate", "Reflexivity Correction",
                        "What does the gate (extension) do as the agents' flow feeds back more?", reflexivity),
        ]),
        guide.Step("A policy fit to deploy", "Explore admissible sizes only; act one shielded step at a time.", [
            guide.Entry("ex07_entropy_gibbs_policy", "The Gibbs policy", "Theorem (Entropy-regularized verification)",
                        "How likely is an exploring policy to propose an inadmissible size?", exploration),
            guide.Entry("ex08_receding_horizon_shield", "The receding horizon",
                        "Receding-Horizon Control and the Deployment Idiom", "What does the terminal value change?", horizon),
        ]),
    ],
    claims=[
        guide.Claim("A forecast is an input: a size and a verdict come only from a controller, which fails closed.",
                    "ex01_predictor_vs_controller", only_a_controller_sizes),
        guide.Claim("Prices, limits and returns depend on the agent's own actions, so a good forecast is not enough.",
                    "ex02_five_obstructions", every_obstruction_is_there,
                    [("ch07_multi_agent", "Crowding externality"), ("ch12_finance_applications", "MFG equilibrium feedback")]),
        guide.Claim("The state is a ledger that pays every cost and a belief that keeps the whole history (extension: a gate checks each).",
                    ["ex03_self_financing_frictions", "ex04_belief_filtering"], the_state_is_whole,
                    [("ch11_benchmarks_deployment", "State Estimation via Extended Kalman Filter")]),
        guide.Claim("With the closed-loop modulus (extension) the loss from errors is bounded, and at the error sizes used here the bound is vacuous.",
                    "ex05_lqg_value_loss", the_bound_holds_and_is_vacuous),
        guide.Claim("Errors add up faster the more the agents' own flow feeds back, so the gate lets one agent trade less (extension: the gate).",
                    "ex06_reflexivity_gate", authority_falls_with_feedback,
                    [("ch07_multi_agent", "Flash Crashes and Systemic Risk From Agent Interaction")]),
        guide.Claim("Exploration stays inside the admissible set, and of a plan only a step that the shield allows is executed.",
                    ["ex07_entropy_gibbs_policy", "ex08_receding_horizon_shield"], only_admissible_steps_run),
    ],
)
