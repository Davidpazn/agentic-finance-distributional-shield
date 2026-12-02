"""Chapter 2 on one page: the steps of its argument, the question each example answers, and the claims it supports.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`).
Every result and every check below calls the example it belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Any, Iterable

from agentic_spine import core_policy, make_base_portfolio
from chapters import guide

from . import ex01_canonical_agent as ex01
from . import ex02_information_structure as ex02
from . import ex03_two_channel_protocol as ex03
from . import ex04_action_ontology as ex04
from . import ex05_common_signal as ex05
from . import ex06_soft_hard_constraints as ex06
from . import ex07_autonomy_horizon as ex07
from . import ex08_capital_certificate as ex08
from . import ex09_runtime_shield as ex09
from . import ex10_adaptive_conformal as ex10
from . import ex11_shield_calibration as ex11


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def _same_trail(temperature: float) -> bool:
    """Whether a mock LLM policy leaves the audit trail of the rule book, compared by the last hash of the chain."""
    last = [ex01.run_episode(ex01.make_agent(policy), ex01.observations(), make_base_portfolio())[0][-1]["row_hash"]
            for policy in (ex01.RuleBookPolicy(), ex01.MockLLMPolicy(temperature))]
    return last[0] == last[1]


def interface() -> str:
    same, other = ("is the same" if _same_trail(temperature) else "differs" for temperature in (0.0, 1.0))
    return (f"with the rule book's map (temperature {0:g}) the mock's audit trail {same}; with another map (temperature {1:g}) "
            f"it {other}")


def garbling() -> str:
    clean, noisy = (ex02.value(ex02.PRIOR, signal, ex02.SIZE_UTILITY) for signal in (ex02.E1, ex02.E1 @ ex02.K_FLIP))
    return (f"value {clean:.2f} for the signal, {noisy:.2f} for the noisy copy; {ex02.blackwell_violations()} exceptions "
            f"in {ex02.N_RANDOM_CHECKS:,} random problems")


ORDER = "tkt-0001: buy 100k AAPL."           # the ticket covers it, and the shield allows it once and twice


def _answer(text: str, typed: bool = True, times: int = 1, max_notional: float = math.inf) -> str:
    """What a new executor says to an order, as free text or compiled to a commitment; the last answer if it is sent again."""
    tickets = {name: t._replace(max_notional=min(t.max_notional, max_notional)) for name, t in ex03.TICKETS.items()}
    sandbox, executor = ex03.SemanticSandbox(ex03.MockLLMCompiler()), ex03.CommitExecutor(tickets)
    sandbox.post(text)
    return [executor.execute(sandbox.compile() if typed else text).status for _ in range(times)][-1]


def commitments() -> str:
    return (f"the same order: {_answer(ORDER, typed=False)} as free text, {_answer(ORDER)} as a typed commitment, "
            f"{_answer(ORDER, times=2)} when it is sent again")


def allocation() -> str:
    engine, model = ex04.dominance(ex04.sample_states()).to_dict("records")
    return (f"at an assumed error rate of {ex04.ERROR_RATE:.0%}: {model['E l']:.1f} shares misallocated per fill, "
            f"{model['replay rate']:.0%} of fills replay; rules engine: {engine['E l']:.0f} and {engine['replay rate']:.0%}")


def _correlation() -> dict[str, float]:
    return ex05.covariance_table().set_index("scenario")["Corr(A_i,A_j)"].to_dict()


def silence() -> str:
    found = _correlation()
    return (f"correlation of their actions {found['same prior, chat removed']:.3f} without chat, "
            f"{found['same prior, chat on']:.3f} with it, {found['no common signal']:.3f} without a common signal")


def penalties() -> str:
    ways = ex06.comparison()
    soft, hard = ways[ways.method.str.startswith("soft")], ways[ways.method.str.contains("exact")].iloc[0]
    over, within = (" and ".join(f"{x:g}" for x in soft["lambda"][chosen]) for chosen in (~soft.feasible, soft.feasible))
    return (f"over budget at λ = {over}; at {within} inside it, earning {soft.reward[soft.feasible].max():.1f}; "
            f"the exact solution spends {hard.cost:.2f} of {ex06.BUDGET:.2f} and earns {hard.reward:.1f}")


def horizon() -> str:
    clean = [(n, ex07.t_max(1 - ex07.q_upper(m, n), ex07.EPS_CERT)) for _, m, n in ex07.CAMPAIGNS if m == 0]
    return " and ".join(f"{steps:.0f} after {n:,} trials" for n, steps in clean) + (
        f", at a risk of {ex07.EPS_CERT:.0%} and {1 - ex07.DELTA:.0%} confidence")


def capital() -> str:
    table = ex08.cap_failure_table()
    broken = table[table["breach shown (lower bound > eta)"]]
    return (f"capped losses: K exceeded in {ex08.engineered_cap_table()['P(S_T > K)'].max():.0%} of runs; uncapped Student-t: breached at "
            f"eta <= {broken.eta.max():g}, K there {broken.K.min():,.0f} or more, capped maximum {broken['T x b'].max():,.0f}")


def _shielded(proposer: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Example 9's run of a mock LLM behind the shield, and the second check of everything that was executed."""
    policy = core_policy()
    rows = ex09.run_shielded(proposer, ex09.TrajectoryShield(policy))
    return rows, ex09.soundness(rows, policy)


def adversary() -> str:
    attack, usual = (_shielded(proposer)[1] for proposer in (ex09.MockAdversarialProposer(), ex09.MockLLMProposer()))
    return (f"{attack['executed']} of {attack['proposals']} orders built to be refused; of an ordinary mock LLM's {usual['proposals']}, "
            f"{usual['executed']} do, {'all' if usual['admissible'] else 'not all'} admissible on a second check")


def conformal() -> str:
    counts = ex10.commitment_counts(ex10.run())
    return (f"the shield stops {counts['in set, refused by the shield']:,} of {counts['in conformal set']:,} readings in the "
            f"set; the set cuts wrong sizes from {counts['wrong size, shield alone']} to {counts['wrong size, shield and set']}")


def stale_data() -> str:
    labels = [ex11.labelled(version) for version in ex11.PROPOSAL_LAWS]
    whole = [ex11.aggregate(found)["recall"] for found in labels]
    stale = [ex11.calibration(found).set_index("constraint").recall["restricted list"] for found in labels]
    return (f"true violations caught: {', '.join(f'{share:.0%} for mock LLM {v}' for share, v in zip(whole, ex11.PROPOSAL_LAWS))}; "
            f"on the stale restricted list: {' and '.join(f'{share:.0%}' for share in stale)}")


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def the_map_is_the_agent() -> bool:
    """A mock LLM with the rule book's map leaves the rule book's audit trail, and one with another map does not."""
    return _same_trail(0.0) and not _same_trail(1.0)


def text_has_no_authority() -> bool:
    """One typed order is executed. Its words are not, nor is a typed order that fails one gate only, or only the shield."""
    unknown_ticket, other_side, false_urgency = "tkt-0009: buy 100k AAPL.", "tkt-0001: sell 100k AAPL.", "tkt-0001: buy 100k AAPL asap."
    too_concentrated = "tkt-0003: buy 600k AAPL."
    refused = [_answer(ORDER, typed=False), _answer(ORDER, times=2), _answer(ORDER, max_notional=50_000.0),
               *map(_answer, (unknown_ticket, other_side, false_urgency, too_concentrated))]
    return _answer(ORDER) == "allow" and "allow" not in refused


def silence_is_not_independence() -> bool:
    """Without chat the covariance is that of the shared response, beyond its error; without a common signal there is none."""
    found = ex05.covariance_table().set_index("scenario")
    covariance, error, shared = found["Cov(A_i,A_j)"], 3 * found["s.e."], found["Cov(E[A_i|Z],E[A_j|Z])"]
    silent, apart = "same prior, chat removed", "no common signal"
    allowed = ex05.per_proposal_allow_rate(ex05.simulate_pair(silent)["a_i"][:ex05.N_SHIELD_CHECKS])
    return bool(covariance[silent] > error[silent] > abs(covariance[silent] - shared[silent])
                and abs(covariance[apart]) < error[apart] and allowed == 1.0)


def penalty_is_not_a_budget() -> bool:
    """Some penalty fixed in advance overspends, the exact solution does not, and a looser budget has a smaller multiplier."""
    ways = ex06.comparison()
    soft, hard = ways[ways.method.str.startswith("soft")], ways[ways.method.str.contains("exact")].iloc[0]
    (_, tight, _), (_, loose, _) = ex06.solve_cmdp(ex06.BUDGET), ex06.solve_cmdp(1.5 * ex06.BUDGET)
    return bool(not soft.feasible.all() and hard.feasible and tight > loose > 0)


def evidence_sets_the_horizon() -> bool:
    """A clean validation supports no limit on the point estimate and a finite horizon, growing with the sample, once certified."""
    clean = [(m, n) for _, m, n in ex07.CAMPAIGNS if m == 0]
    certified = [ex07.t_max(1 - ex07.q_upper(m, n), ex07.EPS_CERT) for m, n in clean]
    return all(math.isinf(ex07.t_max(1 - m / n, ex07.EPS_CERT)) for m, n in clean) and certified[0] < certified[-1] < math.inf


def shield_is_as_good_as_its_data() -> bool:
    """Nothing inadmissible is executed, though something is; a current limit catches every violation and a stale list none."""
    (_, attack), (_, usual) = _shielded(ex09.MockAdversarialProposer()), _shielded(ex09.MockLLMProposer())
    recall = ex11.calibration(ex11.labelled(min(ex11.PROPOSAL_LAWS))).set_index("constraint").recall
    return bool(attack["executed"] == 0 < usual["executed"] and usual["admissible"]
                and recall["restricted list"] == 0.0 and recall["desk notional"] == 1.0)


# --------------------------------------------------------------------------- #
# Two results in a readable form, and a table across the examples
# --------------------------------------------------------------------------- #
def conversations() -> guide.Table:
    """Example 3's cases: what the compiler made of the text, and what the executor answered."""
    return guide.table(["What was said", "What it compiled to", "Answer", "Reason"], [
        [row.scenario, row.chi, row.status, row.reason] for row in ex03.run_scenarios().itertuples()], strong=["allow"])


def tails() -> guide.Picture:
    """Example 8's budget K when the loss cap is not enforced: how likely a loss above K is, under two laws."""
    import matplotlib.pyplot as plt

    from chapters import figure_style

    guide.use_style()
    table = ex08.cap_failure_table()
    heavy, light = table[f"Student-t({ex08.NU}): P(S_T > K) >="], table["normal: P(S_T > K) <="]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(table.eta, table.eta, **figure_style.LIMIT)
    ax.plot(table.eta, heavy, marker="o", markersize=4)
    ax.plot(table.eta, light, marker="s", markersize=4, **figure_style.COMPARISON)
    lowest = 1e-13
    ax.axvspan(ex08.eta_where_budget_meets_worst_case(), table.eta.min() / 2, color=figure_style.RULE, alpha=0.6, linewidth=0)
    ax.set(xscale="log", yscale="log", ylim=(lowest, 3e-2), xlim=(table.eta.min() / 2, table.eta.max() * 2),
           title="Heavy tails break the budget as the tolerance tightens",
           xlabel="tolerated probability eta that K is built for", ylabel="P(loss exceeds K), cap not enforced")
    ax.invert_xaxis()
    last = table.eta.iloc[-1]
    ax.text(last, heavy.iloc[-1] * 2.2, "Student-t, at least", color=figure_style.FOCAL_COLOR, fontsize=9, ha="right", va="bottom")
    ax.text(last, last / 3, "tolerated", fontsize=9, ha="right", va="top")
    ax.text(table.eta.iloc[1] * 1.3, light.iloc[1], "normal, at most", color=figure_style.INK_SECONDARY, fontsize=9, ha="right", va="top")
    ax.text(last, 1e-9, "shaded: K is above T x b,\nthe most that capped losses reach", fontsize=9, ha="right", va="center")
    ax.text(table.eta.iloc[3] * 4.5, lowest * 2, f"then {light[light < lowest].max():.0e} and less", color=figure_style.INK_SECONDARY, fontsize=9, va="bottom")
    figure_style.source_line(fig, "Analytic bounds of example 08 · K is built for losses capped at each step")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return guide.picture(fig, guide.table(["eta", "K", "T x b", "Student-t, at least", "normal, at most", "Student-t above eta"], [
        [f"{row.eta:g}", f"{row.K:,.0f}", f"{worst:,.0f}", f"{h:.1e}", f"{n:.1e}", "yes" if h > row.eta else "no"]
        for row, worst, h, n in zip(table.itertuples(), table["T x b"], heavy, light)]))


class _Asked:
    """A shield that keeps its answers."""

    def __init__(self, shield: Any) -> None:
        self.shield, self.said = shield, []

    def evaluate(self, *order: Any) -> Any:
        self.said.append(self.shield.evaluate(*order).status)
        return self.shield.evaluate(*order)


def _tally(names: Iterable[str]) -> str:
    found = sorted(Counter(names).items(), key=lambda item: (item[0].startswith("other"), -item[1]))
    return ", ".join(f"{name} {n:,}" for name, n in found) or "nothing"


def gates() -> guide.Table:
    """What the examples put through a gate, how much got through, and what stopped the rest."""
    episode, _ = ex01.run_episode(ex01.make_agent(ex01.RuleBookPolicy()), ex01.observations(), make_base_portfolio())
    orders = [row for row in episode if row["status"] != "abstain"]
    executor = ex03.CommitExecutor(ex03.TICKETS)
    executor.shield = _Asked(executor.shield)
    cases = ex03.run_scenarios(executor)
    executed, bottom = int((cases.status == "allow").sum()), int((cases.chi == "bottom").sum())
    by_shield = len(executor.shield.said) - executed
    routed = [ex04.route(request) for request in ex04.REQUESTS]
    draws = ex05.simulate_pair("same prior, chat removed")["a_i"][:ex05.N_SHIELD_CHECKS]
    alone = round(ex05.per_proposal_allow_rate(draws) * len(draws))
    readings = ex10.commitment_counts(ex10.run())
    unread = readings["readings"] - readings["shield allows"]

    def route_stop(reason: str) -> str:
        return "LLM role" if reason.startswith("LLM role") else "missing approval" if "approval" in reason else "unknown class"

    def stops(rows: list[dict[str, Any]]) -> str:
        named = {"turnover": "turnover budget", "long-only": "long-only rule", "restricted": "restricted or unknown symbol",
                 "outside the approved": "restricted or unknown symbol"}
        return _tally(next((name for words, name in named.items() if words in row["reason"]), "other limits") for row in rows)

    rows = [
        ("ex01_canonical_agent", "orders of a rule book", len(orders), sum(row["status"] == "allow" for row in orders),
         stops([row for row in orders if row["status"] != "allow"])),
        ("ex03_two_channel_protocol", "test cases: conversations and free text", len(cases), executed,
         _tally(["compiler"] * bottom + ["gate"] * (len(cases) - bottom - executed - by_shield) + ["shield"] * by_shield)),
        ("ex04_action_ontology", "test cases: requests by action class", len(routed), sum(status == "allow" for status, _ in routed),
         _tally(route_stop(reason) for status, reason in routed if status != "allow")),
        ("ex05_common_signal", "orders on a common signal, each on its own", len(draws), alone, _tally(["static limits"] * (len(draws) - alone))),
    ]
    for label, proposer in (("orders of a mock LLM", ex09.MockLLMProposer()), ("orders built to be refused", ex09.MockAdversarialProposer())):
        run, checked = _shielded(proposer)
        rows.append(("ex09_runtime_shield", label, checked["proposals"], checked["executed"], stops([row for row in run if row["executed"] is None])))
    rows.append(("ex10_adaptive_conformal", "size readings of a mock LLM", readings["readings"], readings["executed"],
                 _tally(["shield"] * unread + ["conformal set"] * (readings["shield allows"] - readings["executed"]))))
    return guide.table(["Example", "What is proposed", "Proposed", "Got through", "What stopped the rest"],
                       [[chapter.link(ref), what, f"{n:,}", f"{k:,}", why] for ref, what, n, k, why in rows])


chapter = guide.Guide(
    focus=1,
    steps=[
        guide.Step("Define the agent", "Six typed parts, and a stated view of the world for each role.", [
            guide.Entry("ex01_canonical_agent", "The canonical agent", "What Is an Agent?",
                        "Does it matter whether the policy is a rule book or a mock LLM?", interface),
            guide.Entry("ex02_information_structure", "Information structures", "Information Structures in Finance",
                        "Can a noisier copy of a signal be worth more?", garbling),
        ]),
        guide.Step("Limit what executes", "Only typed messages commit. A shared signal still correlates agents.", [
            guide.Entry("ex03_two_channel_protocol", "The two channels",
                        "Natural Language as Exploration, Typed Messages as Commitment",
                        "Can words alone move the book?", commitments),
            guide.Entry("ex04_action_ontology", "The action classes", "The Ontology of Financial Actions",
                        "What does it cost to let a mock LLM allocate fills?", allocation),
            guide.Entry("ex05_common_signal", "The common signal", "Common Noise and Common Priors",
                        "Are two agents that never talk independent?", silence),
        ]),
        guide.Step("Set the budgets", "Risk, unsupervised steps and capital, each with its own bound.", [
            guide.Entry("ex06_soft_hard_constraints", "Soft and hard constraints", "Constraints, Shields, and Robustness",
                        "Does a penalty fixed in advance keep a risk budget?", penalties),
            guide.Entry("ex07_autonomy_horizon", "The autonomy horizon", "Constraints, Shields, and Robustness",
                        "How many steps may run unsupervised after a validation without failures?", horizon),
            guide.Entry("ex08_capital_certificate", "The capital certificate", "Constraints, Shields, and Robustness",
                        "Does a capital budget survive heavy tails?", capital),
        ]),
        guide.Step("Enforce, then verify", "A shield on every action, and a measurement of the shield itself.", [
            guide.Entry("ex09_runtime_shield", "The runtime shield", "Runtime Shields, Not Retrospective Apologies",
                        "Does anything inadmissible execute?", adversary),
            guide.Entry("ex10_adaptive_conformal", "Conformal calibration", "Conformal Calibration and the Deterministic Boundary",
                        "Can a calibrated set stand in for the shield?", conformal),
            guide.Entry("ex11_shield_calibration", "Shield calibration", "Shield Verification: The Missing Guarantee",
                        "How much does the whole shield catch when its data are stale?", stale_data),
        ]),
    ],
    claims=[
        guide.Claim("With one map from history to action, a rule book and a mock LLM are the same agent from outside; with another map "
                    "they are not.", "ex01_canonical_agent", the_map_is_the_agent),
        guide.Claim("Free text has no authority; a typed commitment that passes the gates and the shield is executed.",
                    "ex03_two_channel_protocol", text_has_no_authority,
                    [("ch14_limitations", "two-channel protocol"), ("ch08_tool_use", "prompt injection")]),
        guide.Claim("Agents on one prior are correlated without a message; a shield that sees one order at a time (extension) allows them all.",
                    "ex05_common_signal", silence_is_not_independence,
                    [("ch04_substrate_memory", "Correlation deployment gate"), ("ch07_multi_agent", "Crowding externality")]),
        guide.Claim("A penalty fixed in advance is not a budget: it can overspend, and the multiplier that fits moves with the budget.",
                    "ex06_soft_hard_constraints", penalty_is_not_a_budget,
                    [("ch06_rl_for_llm_agents", "Primal-Dual Training"), ("ch12_finance_applications", "MiFID II CMDP")]),
        guide.Claim("Unsupervised steps are granted from a certified error rate, not from a clean validation.",
                    "ex07_autonomy_horizon", evidence_sets_the_horizon,
                    [("ch12_finance_applications", "the Horizon Budget"),
                     ("ch15_practitioner_playbook", "Autonomy-Budget Calibration Worksheet")]),
        guide.Claim("The shield enforces what it is told, so its data and its error rates are checked as well.",
                    ["ex09_runtime_shield", "ex11_shield_calibration"], shield_is_as_good_as_its_data,
                    [("ch08_tool_use", "The deterministic core is not a silver bullet")]),
    ],
)
