"""Chapter 3 on one page: the steps of its argument, the question each example answers, and the claims it supports.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`).
Every result and every check below calls the example it belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

from typing import NamedTuple

from chapters import guide

from . import ex01_vcg_balance_sheet as ex01
from . import ex02_mechanism_invariance as ex02
from . import ex03_escalation_incentives as ex03
from . import ex04_reproducibility as ex04
from . import ex05_audit_record as ex05
from . import ex06_hedging_cost as ex06
from . import ex07_breakeven_worksheet as ex07
from . import ex08_lifecycle_breakeven as ex08


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def _largest_gains() -> tuple[int, int]:
    """The most that a desk gains by misreporting: under VCG whatever the others report, under pay-as-bid if they are honest."""
    desks = ex01.summary()
    return max(desk["vcg_max_gain"] for desk in desks), max(desk["pab_gain"] for desk in desks)


def misreports() -> str:
    vcg, pay_as_bid = _largest_gains()
    return (f"largest gain: {vcg} under VCG, whatever the others report; {pay_as_bid} under pay-as-bid (extension), even if they are honest")


class Rewrite(NamedTuple):
    """What a mock LLM at temperature 0 and then the shield made of one order, as it was and reworded."""

    before: ex02.Action
    after: ex02.Action

    @property
    def changed(self) -> bool:
        return (self.before.side, self.before.symbol, self.before.notional) != (self.after.side, self.after.symbol, self.after.notional)


def _rewrites(mock: ex02.Proposer) -> list[Rewrite]:
    return [Rewrite(*(next(iter(ex02.action_law(mock, ex02.G[g](*content), 0.0))) for g in ("identity", name)))
            for content in ex02.CONTENTS for name in ex02.G if name != "identity"]


def rewording() -> str:
    surface, clause = _rewrites(ex02.MockSurfaceLLM()), _rewrites(ex02.MockClauseLLM())
    changed = [rewrite for rewrite in surface if rewrite.changed]
    return (f"the surface mock's trade in {len(changed)} of {len(surface)} rewrites, and the shield allows "
            f"{sum(rewrite.after.status == 'allow' for rewrite in changed)} of them; the clause mock's in {sum(r.changed for r in clause)}")


def pay_rules() -> str:
    scored, penalised = (ex03.population(rule)["escalation_rate"] for rule in (ex03.brier, ex03.penalize_escalation))
    return f"the Brier score (extension): {scored:.0%} of the types say so, against {penalised:.0%} when escalation is penalised"


def _pairs() -> dict[str, ex04.Repro]:
    """The pairs of runs that differ, for the shield at its VaR limit and for the mock LLM at temperature 0."""
    table = {(row.system, row.epsilon): row for row in ex04.reproducibility_table()}
    return {"pinned": table["shield (verdict, VaR95), pinned seed, at limit", 0.0],
            "fresh": table["shield verdict, fresh seed, at limit", 0.0],
            "greedy": table["mock LLM, T=0, kernel varies, exact tie", 0.0]}


def repeats() -> str:
    found = _pairs()
    return "pairs that differ at the VaR limit: " + ", ".join(
        f"{found[seed].k} of {found[seed].n} with a {seed} seed" for seed in ("pinned", "fresh"))


def _left_open(missing: str = "") -> int:
    """How many explanations the sampled row of example 5's log leaves open, without one part of its sampling state."""
    sampler = ex05.MockSamplingLLM()
    _, sampled, *_ = ex05.build_log(sampler)
    return len(ex05.explanations({**sampled, "omega": {k: v for k, v in sampled["omega"].items() if k != missing}}, sampler))


def provenance() -> str:
    return (f"the full sampling state: with it a sampled output has {_left_open()} explanation, without its PRNG state "
            f"{_left_open('prng_state')}")


def hedge_bill() -> str:
    short, long = (ex06.hedging_cost(ex06.sigma(turns), ex06.D_BUDGET) for turns in (ex06.T_SHORT, ex06.T_LONG))
    return (f"{short:,.0f} per period at {ex06.T_SHORT} turns, {long:,.0f} at {ex06.T_LONG}, "
            f"with a drawdown budget of {ex06.D_BUDGET:,.0f}")


def margins() -> str:
    found = [ex07.margin(workflow) for workflow in ex07.CALIBRATION]
    return f"{sum(m > 0 for m in found)} of {len(found)}; margins M = {', '.join(map(_signed, found))}"


def _signed(value: float) -> str:
    return f"{value:.0f}".replace("-", "−")


def horizon() -> str:
    years, printed = (ex08.crossover(lambda t: ex08.c_det_life(t) - layer(t)) for layer in (ex08.c_sto_life, ex08.c_sto_life_as_printed))
    return (f"after {years:.2f} years at the example's illustrative costs; {printed:.2f} as printed, without stochastic maintenance")


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def truth_pays_under_vcg_only() -> bool:
    """VCG hands out balance sheet and no misreport gains, whatever the others say; under pay-as-bid one does."""
    vcg, pay_as_bid = _largest_gains()
    return sum(ex01.g_vcg(ex01.TRUE_TYPES).units) > 0 == vcg < pay_as_bid


def reworded_order_passes() -> bool:
    """Among the trades that a rewording changed there is one that the shield allows and one that it refuses."""
    return {"allow", "reject"} <= {rewrite.after.status for rewrite in _rewrites(ex02.MockSurfaceLLM()) if rewrite.changed}


def only_the_seed_repeats() -> bool:
    """With a pinned seed no pair of verdicts differs at the limit; with fresh seeds some do, and so do some at temperature 0."""
    found = _pairs()
    return found["pinned"].k == 0 < min(found["fresh"].k, found["greedy"].k)


def record_needs_the_sampling_state() -> bool:
    """Complete rows with one output get their own explanation each; a row without any one part of its sampling state, several."""
    sampler = ex05.MockSamplingLLM()
    *complete, _ = ex05.build_log(sampler)
    found = [ex05.explanations(row, sampler) for row in complete]
    return (len({row["output"] for row in complete}) == 1 and all(len(one) == 1 for one in found) and len(set(found)) == len(found) > 1
            and all(_left_open(part) > 1 for part in ("temperature", "top_k", "top_p", "seed", "prng_state")))


def cheap_inference_is_not_enough() -> bool:
    """In every workflow the stochastic side costs less to run; each added cost lowers the margin, below zero in some."""
    cheaper = all(w.c_sto < w.c_det for w in ex07.CALIBRATION)
    counted = all(ex07.margin(w.model_copy(update={cost: getattr(w, cost) + 1})) < ex07.margin(w)
                  for w in ex07.CALIBRATION for cost in ("c_audit", "c_hedge", "c_legal"))
    return cheaper and counted and len({ex07.margin(w) > 0 for w in ex07.CALIBRATION}) == 2


def answer_depends_on_the_horizon() -> bool:
    """The deterministic side is cheaper over one year and dearer over twice the horizon, where its maintenance makes the difference."""
    soon, late = 1.0, 2 * ex08.HORIZON
    without_maintenance = ex08.c_det_life(late) - ex08.expected_maint(ex08.kappa_det, late)
    return ex08.c_det_life(soon) < ex08.c_sto_life(soon) and without_maintenance < ex08.c_sto_life(late) < ex08.c_det_life(late)


# --------------------------------------------------------------------------- #
# A figure, and a table across the examples
# --------------------------------------------------------------------------- #
def margins_by_workflow() -> guide.Picture:
    """Example 7's calibration table: each workflow's stochastic cost, stacked, against its deterministic substitute."""
    import matplotlib.pyplot as plt

    from chapters import figure_style

    guide.use_style()
    rows = list(reversed(ex07.CALIBRATION))
    fig, ax = plt.subplots(figsize=(7.2, 3.9))
    for y, w in enumerate(rows):
        added = ex07.delta_c(w)
        ax.barh(y, w.c_sto, height=0.5, color=figure_style.SILVER)
        ax.barh(y, added, left=w.c_sto, height=0.5, color=figure_style.FOCAL_COLOR)
        ax.plot([w.c_det, w.c_det], [y - 0.38, y + 0.38], color=figure_style.INK, linewidth=2)
        ax.text(max(w.c_sto + added, w.c_det) + 0.5, y, f"M = {_signed(ex07.margin(w))}", va="center", fontsize=9)
    ax.text(rows[-1].c_det, len(rows) - 0.55, "C_det, the substitute", fontsize=9, ha="center", va="bottom")
    ax.text(0.3, -0.32, "C_sto", fontsize=9, va="top", color=figure_style.INK_SECONDARY)
    ax.text(rows[0].c_det + 1, 0, "C_audit + C_hedge + C_legal", fontsize=9, va="center", color=figure_style.GROUND)
    ax.set(yticks=range(len(rows)), yticklabels=[f"{w.workflow}\n{w.book_decision}" for w in rows], xlim=(0, 29), ylim=(-0.8, len(rows) - 0.1),
           xlabel="cost, in the worksheet's units", title="The added costs decide the margin")
    ax.tick_params(axis="y", length=0)
    ax.grid(False)
    figure_style.source_line(fig, "Entries and decisions (second lines) of the text's calibration table · margins computed by example 07")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return guide.picture(fig, guide.table(["Workflow", "C_det", "C_sto", "Added costs", "M", "The text's decision"], [
        [w.workflow, f"{w.c_det:g}", f"{w.c_sto:g}", f"{ex07.delta_c(w):g}", _signed(ex07.margin(w)), w.book_decision]
        for w in ex07.CALIBRATION]))


LEGAL = dict(p_sto=0.02, q_sto=0.01, loss=200.0)          # the inputs of the legal proxy in example 7's main()


def terms() -> guide.Table:
    """The terms of the break-even inequality, each measured by its example where it is low and where it is high."""
    pairs = _pairs()
    short, long = (ex06.hedging_cost(ex06.sigma(turns), ex06.D_BUDGET) for turns in (ex06.T_SHORT, ex06.T_LONG))
    met, unmet = (ex07.legal_cost_proxy(ex07.ProxyInputs(**LEGAL, care_met=care)) for care in (True, False))
    layer, rules = (ex08.expected_maint(kappa, ex08.HORIZON) for kappa in (ex08.kappa_sto, ex08.kappa_det))
    return guide.table(["Term", "Example", "What the example measures", "Low", "High"], [
        ["C_audit", chapter.link("ex04_reproducibility"), "pairs of verdicts that differ at the limit",
         f"{pairs['pinned'].k} of {pairs['pinned'].n} with a pinned seed", f"{pairs['fresh'].k} of {pairs['fresh'].n} with fresh seeds"],
        ["C_audit", chapter.link("ex05_audit_record"), "explanations that a log row leaves open",
         f"{_left_open()} with its full sampling state", f"{_left_open('prng_state')} without its PRNG state"],
        ["C_hedge", chapter.link("ex06_hedging_cost"), "the hedge bill per period", f"{short:,.0f} at {ex06.T_SHORT} turns",
         f"{long:,.0f} at {ex06.T_LONG} turns"],
        ["C_legal", chapter.link("ex07_breakeven_worksheet"), "the legal cost proxy", f"{met:.1f} if the duty of care is met",
         f"{unmet:.1f} if it is not"],
        ["C_det", chapter.link("ex08_lifecycle_breakeven"), f"maintenance over {ex08.HORIZON:.0f} years", f"{layer:.1f} for a stochastic layer",
         f"{rules:.1f} for the deterministic core"],
    ])


chapter = guide.Guide(
    focus=3,
    steps=[
        guide.Step("Design the mechanism", "Who reports what, what the rule does with it, and whether honesty pays.", [
            guide.Entry("ex01_vcg_balance_sheet", "Balance sheet by VCG", "Core Implementation Concepts",
                        "Can a desk gain by misreporting what balance sheet is worth to it?", misreports),
            guide.Entry("ex02_mechanism_invariance", "Mechanism invariance", "Core Implementation Concepts",
                        "Does rewording an order change the trade?", rewording),
            guide.Entry("ex03_escalation_incentives", "Pay for escalation", "Mechanism Design Beyond Auctions",
                        "Which pay rule makes an unsure agent say so?", pay_rules),
        ]),
        guide.Step("What stochasticity costs", "Decisions that may not repeat, logs that leave gaps, variance to hedge.", [
            guide.Entry("ex04_reproducibility", "Reproducibility", "Reproducibility Cost",
                        "Does the same order get the same verdict twice?", repeats),
            guide.Entry("ex05_audit_record", "The audit record", "Audit Cost",
                        "What must a log hold to show how an output came about?", provenance),
            guide.Entry("ex06_hedging_cost", "The hedging cost", "Hedging Cost",
                        "What does a longer context do to the hedge bill?", hedge_bill),
        ]),
        guide.Step("Whether it pays", "Every cost against a substitute, today and over the system's life.", [
            guide.Entry("ex07_breakeven_worksheet", "The break-even worksheet", "The Break-Even Inequality",
                        "For how many of the text's workflows does a stochastic system pay off?", margins),
            guide.Entry("ex08_lifecycle_breakeven", "Life-cycle break-even", "Life-Cycle Break-Even",
                        "When does the stochastic layer become the cheaper one over the system's life?", horizon),
        ]),
    ],
    claims=[
        guide.Claim("A rule can make the honest report the best one; paying each desk's bid (extension) does not.",
                    "ex01_vcg_balance_sheet", truth_pays_under_vcg_only),
        guide.Claim("The shield bounds risk, not meaning: a reworded order can pass it as a different trade.",
                    "ex02_mechanism_invariance", reworded_order_passes,
                    [("ch11_benchmarks_deployment", "Orbit Dispersion")]),
        guide.Claim("Temperature 0 does not guarantee that a decision repeats; a pinned seed makes the shield's verdict repeat.",
                    "ex04_reproducibility", only_the_seed_repeats,
                    [("ch11_benchmarks_deployment", "Replay Packet")]),
        guide.Claim("A log shows how an output came about only if it holds the full sampling state.",
                    "ex05_audit_record", record_needs_the_sampling_state,
                    [("ch15_practitioner_playbook", "Replay-complete audit log")]),
        guide.Claim("Costing less to run is not enough: audit, hedging and legal costs decide the margin.",
                    "ex07_breakeven_worksheet", cheap_inference_is_not_enough,
                    [("ch14_limitations", "The Cost Objection")]),
        guide.Claim("Determinism has a maintenance cost, so the cheaper side can change with the horizon.",
                    "ex08_lifecycle_breakeven", answer_depends_on_the_horizon,
                    [("ch14_limitations", "deterministic controls are not free")]),
    ],
)
