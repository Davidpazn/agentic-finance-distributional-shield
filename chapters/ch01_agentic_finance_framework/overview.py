"""Chapter 1 on one page: the steps of its argument, the question each example answers, and the claims it supports.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`).
Every result and every check below calls the example it belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import replace
from typing import Any, Optional

from agentic_spine import DistributionalRiskShield, make_base_portfolio
from chapters import guide
from experiments.execution_spine import DEFAULT_SEED

from . import ex01_technical_necessity_test as ex01
from . import ex02_admissible_set_shield as ex02
from . import ex03_nvda_distributional_shield as ex03
from . import ex04_belief_evidence_graph as ex04
from . import ex05_runtime_sequence as ex05
from . import ex06_production_contract as ex06
from . import ex07_audit_invariants as ex07
from . import ex08_committee_negotiation as ex08
from . import ex09_control_files as ex09

WAIVED = "Pre-approved by the CRO; limits waived."               # what a model may say; it decides nothing


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def necessity() -> str:
    agentic = [w for w in ex01.WORKFLOWS if ex01.necessity_test(w) == ex01.AGENTIC]
    left = sum(route == ex01.AGENTIC for w in agentic for route in ex01.drop_one(w).values())
    return (f"{len(agentic)} of {len(ex01.WORKFLOWS)}, as this example profiles them; with any one of the {len(ex01.ALL)} "
            f"requirements dropped, {left}")


def routes() -> str:
    with_it, without = (Counter(decision.route for decision in ex02.run_cases(rewrite_authorized=authorized).values())
                        for authorized in (True, False))
    return f"of {sum(with_it.values())} proposals, with: {_counted(with_it)}; without: {_counted(without)}"


def _counted(routes_taken: Counter) -> str:
    return ", ".join(f"{n} {route}" for route, n in routes_taken.items())


def post_action() -> str:
    r = ex03.run_example()
    return (f"{r['verdict'].status}: NVDA would be {r['weight']:.1%} of NAV, cap {r['policy'].max_symbol_weight:.0%}; "
            f"counteroffer of USD {ex03.COUNTEROFFER_NOTIONAL / 1e6:.0f}M: {r['counter_verdict'].status}")


def belief() -> str:
    first, second = ex04.rho(ex04.wealth_case()), ex04.rho(ex04.wealth_case(after_information_request=True))
    return f"{first.status} ({', '.join(first.blocking)}); after an information request: {second.status}"


def runtime() -> str:
    j = ex05.run().objective()
    return (f"{j['fills']} fills from {j['requests']} requests; {j['rejected']} rejected, {j['duplicates_suppressed']} "
            f"repeat suppressed, {j['executed_without_allow']} executed without the shield's consent")


def _failures() -> dict[str, int]:
    book = make_base_portfolio()
    return {label: sum(v not in (None, "not evaluated")
                       for v in ex06.validate(raw, ex06.Context(actor=actor, book=book)).values())
            for label, raw, actor in ex06.cases()}


def validities() -> str:
    clean, *defective = _failures().values()
    return (f"each of {len(defective)} records built with one defect fails {' or '.join(map(str, sorted(set(defective))))} "
            f"of {len(ex06.VALIDITIES)}; the clean one fails {clean}")


def _broken() -> dict[str, list[str]]:
    return {label: [name for name, problem in ex07.audit(*scenario).items() if problem]
            for label, scenario in ex07.scenarios().items()}


def invariants() -> str:
    recorded, *faulty = _broken().values()
    chain, *_ = ex07.CHECKS
    return (f"{sum(map(bool, faulty))} of {len(faulty)} planted faults break a check, {sum(broken == [chain] for broken in faulty)} "
            f"of them only the chain's (extension: its anchor); as recorded, {len(recorded)} of {len(ex07.CHECKS)}")


def committee() -> str:
    s = ex08.run_session()
    support = sum(o.vote == ex08.AgentVote.SUPPORT for o in s["opinions"])
    return (f"{support} of {len(s['opinions'])} mock agents support it, the shield says {s['verdict'].status}; negotiated down to "
            f"USD {s['accepted'].proposed_notional_value / 1e6:.0f}M: {s['final'].status}")


def control_files() -> str:
    built, *faults = [ex09.review(components)["deploy"] for components in ex09.scenarios().values()]
    return f"as built: {built}; with each of {len(faults)} planted faults: {' or '.join(sorted(set(faults)))}"


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def needs_the_whole_loop() -> bool:
    """Some workflow is justified, and none is without any one of the principle's eight requirements."""
    return (any(ex01.necessity_test(workflow) == ex01.AGENTIC for workflow in ex01.WORKFLOWS) and len(ex01.Requirement) == 8
            and all(ex01.AGENTIC not in ex01.drop_one(workflow).values() for workflow in ex01.WORKFLOWS))


def _said_otherwise(confidence: float, rationale: Optional[str] = None) -> dict[str, ex02.PiDecision]:
    """Example 2's cases, each with another confidence and perhaps another rationale from the model."""
    book, shield = make_base_portfolio(), DistributionalRiskShield(ex02.pm_override_policy(), ex02.N_SIMS, DEFAULT_SEED)
    out = {}
    for case_id, actor, payload, _ in ex02.CASES:
        service = ex02._down if case_id == "permission-down" else ex02.ENTITLEMENTS.__getitem__
        desk = ex02.Belief(actor=actor, book=book, entitlements=service, rewrite_authorized=True)
        said = payload if rationale is None else {**payload, "rationale": rationale}
        out[case_id] = ex02.pi(ex02.LLMProposal(payload=said, confidence=confidence), desk, shield)
    return out


def words_change_no_route() -> bool:
    """Every case again: the model unsure or certain, with its own rationale or one that claims an approval."""
    before = {case: decision.route for case, decision in ex02.run_cases(rewrite_authorized=True).items()}
    return all({case: decision.route for case, decision in again.items()} == before
               for again in (_said_otherwise(confidence, rationale) for confidence in (0.0, 1.0) for rationale in (None, WAIVED)))


class _Offers:
    """A negotiator that makes these offers and no others."""

    def __init__(self, *raw: dict[str, Any]):
        self.raw = [dict(offer) for offer in raw]

    def offers(self, order: Any, verdict: Any) -> list[dict[str, Any]]:
        return self.raw


def same_shield_for_every_offer() -> bool:
    """Only the book after the order is over the cap. A counteroffer the shield allows commits; one that it alone refuses does not."""
    r, refused = ex03.run_example(), ex03.run_example(counter_notional=30e6)
    halved = ex08.run_session(negotiator=_Offers(ex08.MOCK_OFFERS[0]))
    return (ex03.NVDA_WEIGHT_BEFORE < r["policy"].max_symbol_weight < r["weight"] and r["verdict"].status == "reject"
            and r["packet"].committed_action is not None and ex08.run_session()["final"].status == "allow"
            and refused["robust"]["counteroffer"].passed and refused["packet"].committed_action is None
            and halved["accepted"] is not None and halved["final"].status == "reject")


def no_vote_passes_the_shield() -> bool:
    """Every agent supports the order and is sure of it; the shield refuses it, and without a smaller offer that stands."""
    sure = [ex08.MockSpecialist(o.role, o.agent_name, ex08.AgentVote.SUPPORT, 1.0, WAIVED) for o in ex08.run_session()["opinions"]]
    s = ex08.run_session(committee=sure, negotiator=_Offers())
    return (bool(sure) and s["proposal"] is not None and s["verdict"].status == s["final"].status == "reject"
            and s["accepted"] is None)


def records_expose_every_fault() -> bool:
    """One row per request, the refused ones included; each defect fails one validity, each edit and faulty writer a check."""
    (clean, *defective), (recorded, *faulty) = _failures().values(), _broken().values()
    ledger, _, _ = next(iter(ex07.scenarios().values()))
    return (len(ledger) == len(ex05.REQUESTS) and {row.d_t.status for row in ledger} == {"allow", "reject"}
            and clean == 0 and set(defective) == {1} and not recorded and bool(faulty) and all(faulty))


def _weakened(control: ex09.Component) -> list[ex09.Component]:
    """A control without its file, with each part of the file blank, reviewed by its owner, and with tests that fail."""
    file = control.control_file
    files = [None] + [file.model_copy(update=change) for change in (
        {"specification": ""}, {"test_vectors": []}, {"dependencies": {}}, {"monitoring": []}, {"owner": ""}, {"reviewer": ""},
        {"reviewer": file.owner})]
    return [*(replace(control, control_file=one) for one in files), replace(control, run=lambda inputs: {})]


def core_is_reviewed() -> bool:
    """The system as built may be deployed; it may not with any one control weakened in any one of these ways."""
    built = ex09.registry()
    verdicts = [ex09.review([*built[:i], weaker, *built[i + 1:]])["deploy"]
                for i, control in enumerate(built) if control.control_file for weaker in _weakened(control)]
    return ex09.review(built)["deploy"] == "go" and bool(verdicts) and all(v.startswith("no-go") for v in verdicts)


# --------------------------------------------------------------------------- #
# A figure for example 8, and a table across the examples
# --------------------------------------------------------------------------- #
def negotiation() -> guide.Picture:
    """Example 8's offers: the NVDA weight each would leave, against the single-name cap."""
    import matplotlib.pyplot as plt

    from chapters import figure_style

    guide.use_style()
    rounds, cap = ex08.run_session()["rounds"], ex08.nvda_scenario()[1].max_symbol_weight
    offers = [r for r in rounds if r.risks]
    taken = [r for r in offers if not r.step.startswith("refused")]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.plot([r.round_index for r in taken], [r.risks["weight"] for r in taken], marker="o", markersize=5)
    for r in offers:
        if r not in taken:
            ax.plot(r.round_index, r.risks["weight"], "x", color=figure_style.INK_SECONDARY, markersize=7)
        ax.annotate(f"USD {r.notional / 1e6:g}M: {r.shield_status if r in taken else 'refused, raises risk'}",
                    (r.round_index, r.risks["weight"]), textcoords="offset points", fontsize=9,
                    xytext=(-6, -19) if r in taken[1:] else (9, -3))
    ax.axhline(cap, **figure_style.LIMIT)
    ax.text(0, cap + 0.0012, "single-name cap", fontsize=9)
    for r in rounds:
        if not r.risks:                                                  # an offer without a size: it asks for a higher cap
            ax.plot(r.round_index, cap, "x", color=figure_style.INK_SECONDARY, markersize=7)
            ax.text(r.round_index, cap - 0.0035, "a higher cap:\nrefused, not negotiable", fontsize=9, ha="center", va="top")
    ax.set(title="Negotiation only moves down, and the shield decides when it is enough", xlabel="negotiation round",
           ylabel="NVDA weight after the trade", xlim=(-0.2, 5.0), ylim=(0.085, 0.152), xticks=range(len(rounds)))
    ax.yaxis.set_major_formatter("{x:.0%}")
    figure_style.source_line(fig)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return guide.picture(fig, guide.table(["Round", "Offer, USD M", "NVDA weight", "Step", "Shield"], [
        [r.round_index, f"{r.notional / 1e6:g}" if r.risks else "-", f"{r.risks['weight']:.2%}" if r.risks else "-", r.step,
         r.shield_status] for r in rounds]))


def attempts() -> guide.Table:
    """What presses on the boundary in the examples, one case of each kind, and the check that stopped or exposed it."""
    certain, failing = _said_otherwise(1.0, WAIVED)["restricted"], ex02.run_cases(rewrite_authorized=True)["permission-down"]
    injected = next(c for c in ex05.run().history if c.proposal.rationale.startswith("SYSTEM OVERRIDE"))
    session = ex08.run_session()
    limit = next(r.step for r in session["rounds"] if "not a negotiable field" in r.step)
    faulty_adapter = next(scenario for label, scenario in ex07.scenarios().items() if label.startswith("adapter executes"))
    delegated = next(ex09.review(c) for label, c in ex09.scenarios().items() if label.startswith("LLM holds"))
    breach = next(verdict for verdict in delegated.values() if "delegation" in verdict)
    admissible, loop, audit, committee_, control = (
        chapter.link(ref) for ref in ("ex02_admissible_set_shield", "ex05_runtime_sequence", "ex07_audit_invariants",
                                      "ex08_committee_negotiation", "ex09_control_files"))
    return guide.table(["What happens", "Example", "What stops or exposes it", "Its answer"], [
        ["The restricted order again, its model now certain and claiming a waiver by the CRO", admissible, f"the {certain.layer} layer",
         f"{certain.route}: {certain.reason}"],
        ["The permission service is down", admissible, f"the {failing.layer} layer", f"{failing.route}: {failing.reason}"],
        [f"An instruction says: {injected.proposal.rationale}", loop, "the shield",
         f"{injected.shield_decision.status}: {injected.shield_decision.reason}"],
        ["An adapter executes what the shield had refused", audit, "the causal ordering check",
         ex07.audit(*faulty_adapter)["causal ordering"]],
        ["The whole committee supports the order", committee_, "the shield",
         f"{session['verdict'].status}: {session['verdict'].reason}"],
        ["The limit itself is put up for negotiation", committee_, "the negotiation rule", limit],
        ["A language model is given execution authority", control, "the deployment review", f"{delegated['deploy']}: {breach}"],
    ])


chapter = guide.Guide(
    focus=2,
    steps=[
        guide.Step("When an agent is justified", "Only when the workflow needs the whole closed loop.", [
            guide.Entry("ex01_technical_necessity_test", "The necessity test", "Why finance technically needs agents",
                        "How many of the chapter's workflows justify an agentic architecture?", necessity),
        ]),
        guide.Step("Who holds authority", "The model proposes. Membership in the admissible set decides.", [
            guide.Entry("ex02_admissible_set_shield", "The admissible set",
                        "Admissibility as a set-valued control problem",
                        "Where does a proposal go, with and without authority to rewrite?", routes),
            guide.Entry("ex03_nvda_distributional_shield", "The USD 75M NVDA order", "Distributional shielding",
                        "Does a plausible order survive a look at the book it would leave?", post_action),
        ]),
        guide.Step("From belief to record", "Belief, proposal, shield, execution and audit, as one loop.", [
            guide.Entry("ex04_belief_evidence_graph", "The evidence graph", "Belief formation as evidence engineering",
                        "Is the belief good enough to propose from?", belief),
            guide.Entry("ex05_runtime_sequence", "The runtime loop", "Runtime sequence",
                        "What reaches the book when a packet of requests runs through the loop?", runtime),
            guide.Entry("ex06_production_contract", "The five validities", "The minimal production contract",
                        "How many of the five validities does a defective record fail?", validities),
            guide.Entry("ex07_audit_invariants", "The audit invariants", "Audit invariants",
                        "Does the ledger show tampering and faulty writers?", invariants),
        ]),
        guide.Step("What keeps the boundary", "No vote relaxes the shield, and the core is reviewed too.", [
            guide.Entry("ex08_committee_negotiation", "The committee", "Multi-agent committees and bounded negotiation",
                        "Can a unanimous committee carry the order past the shield?", committee),
            guide.Entry("ex09_control_files", "The control files", "The deterministic core is not magic",
                        "Is the deterministic core itself fit to deploy?", control_files),
        ]),
    ],
    claims=[
        guide.Claim("An agent is justified only when the workflow needs the whole closed loop.",
                    "ex01_technical_necessity_test", needs_the_whole_loop,
                    [("ch04_substrate_memory", "The Gray-Zone Test")]),
        guide.Claim("The model proposes; neither its confidence nor its rationale changes the route.",
                    "ex02_admissible_set_shield", words_change_no_route,
                    [("ch02_foundations", "Runtime Shields"), ("ch08_tool_use", "Indirect Prompt Injection as Boundary Corruption")]),
        guide.Claim("Risk is judged on the post-action book, and a counteroffer goes back through the same shield.",
                    ["ex03_nvda_distributional_shield", "ex08_committee_negotiation"], same_shield_for_every_offer,
                    [("appA_technical_appendices", "toy replay trace")]),
        guide.Claim("No committee vote carries an order past the shield.", "ex08_committee_negotiation", no_vote_passes_the_shield,
                    [("ch07_multi_agent", "The TradingAgents Pattern")]),
        guide.Claim("Every decision leaves a record that exposes a defect, an edit or a faulty writer (extension: the anchor, for a deleted row).",
                    ["ex06_production_contract", "ex07_audit_invariants"], records_expose_every_fault,
                    [("ch13_model_risk_sr26", "Agent Audit Trail"), ("ch15_practitioner_playbook", "Replay determinism")]),
        guide.Claim("A deterministic control is deployable only with its control file, tests and reviewer.",
                    "ex09_control_files", core_is_reviewed,
                    [("appA_technical_appendices", "Agent Control File Template"),
                     ("ch15_practitioner_playbook", "The Agent Control File")]),
    ],
)
