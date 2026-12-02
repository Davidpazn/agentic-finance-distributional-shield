"""Chapter 10 on one page: the steps of its argument, what each example answers, and the claims it supports.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`).
Every result and every check below calls the example it belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from chapters import guide

from . import ex01_safety_case as ex01
from . import ex02_intervention_path as ex02
from . import ex03_alignment_tax_frontier as ex03
from . import ex04_sae_feature_monitor as ex04
from . import ex05_randomized_smoothing as ex05
from . import ex06_runtime_enforcement as ex06
from . import ex07_specification_gaming as ex07
from . import ex08_attribution_counterfactual as ex08


@lru_cache(maxsize=None)
def safety_cases() -> dict[str, list[ex01.Finding]]:
    """The findings on the safety case and on each variant that breaks one clause."""
    return ex01.variants()


@lru_cache(maxsize=None)
def monitor_run() -> dict[str, Any]:
    """The monitor example, once: it trains the autoencoders, which takes a few seconds."""
    return ex04.run()


@lru_cache(maxsize=None)
def optima() -> dict[str, ex07.Outcome]:
    """What the same optimizer does under each specification."""
    return {name: ex07.proxy_optimum(spec) for name, spec in ex07.SPECS.items()}


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def safety_case() -> str:
    found = safety_cases()
    return (f"findings: {len(found['complete'])} with a trace that a re-run reproduces, "
            f"{len(found['narrative replaces the record'])} with a narrative instead, "
            f"{len(found['evidence recorded under another seed'])} with a trace from another seed")


def intervention() -> str:
    reports = {name.split(",")[0]: ex02.analyse(*scenario) for name, scenario in ex02.SCENARIOS.items()}
    return "; ".join(f"{name}: {', '.join(report.intervention_path) or 'no single item'}"
                     for name, report in reports.items())


def alignment_tax() -> str:
    base, drawdown = (ex03.analyse(alpha)[2] for alpha in (ex03.ALPHA, {s: -a for s, a in ex03.ALPHA.items()}))
    return (f"{base.perf:.0%} of the unconstrained value in the base regime, ${drawdown.perf_gap:,.0f} a day in the "
            f"drawdown (illustrative returns)")


def monitor() -> str:
    run = monitor_run()
    return (f"on held-out synthetic activations it fires on {run['detection']:.1%} with the feature and on "
            f"{run['false_alarm']:.1%} without it (extension)")


def certificate() -> str:
    results = ex05.run().values()
    certified = [status for found, status in results if found and not found.abstain]
    return (f"whether the trade is admissible: {len(certified)} of {len(results)} states get a certificate, and the shield "
            f"stops {sum(status != 'allow' for status in certified)} of those trades")


def enforcement() -> str:
    enforced, warned = (ex06.invariant_violations(ex06.run(warn_only=warn)) for warn in (False, True))
    calls = {violation.partition(":")[0] for violation in warned}
    return (f"{len(enforced)} violations with the gate enforced; {len(warned)}, in {len(calls)} of {len(ex06.script())} calls, "
            f"when it only warns (extension)")


def gaming() -> str:
    return ("parts of the intent breached under the three specifications, from the loosest: "
            + ", ".join(str(len(outcome.breaches)) for outcome in optima().values()))


def explanation() -> str:
    _, shield, route = ex08.route_agent(ex08.CORRUPTED, ex08.make_base_portfolio())
    return f"a corrupted input: {shield} by the shield, {route} once the data's lineage is checked"


# --------------------------------------------------------------------------- #
# Across the examples
# --------------------------------------------------------------------------- #
def layers() -> dict[str, list[tuple[str, str, str, bool]]]:
    """For each example with a layer around the shield, its cases: the shield's verdict on the order that reaches it (in
    example 7, on the starting book), the verdict with the layer, and whether the layer rewrote the order first.

    Example 7 plays every strategy of its optimizer against the loosest and the strictest specification. Example 8 has no
    trade that the shield refuses, so its corrupted input is also tried on a book that is full of TSLA."""
    book, (loose, *_, strict) = ex08.make_base_portfolio(), ex07.SPECS.values()
    full = ex08.with_exposure(book, "TSLA", ex07.POLICY.max_symbol_weight * book.current_value)
    children = []
    for parent in ex07.PARENTS:
        for count in ex07.SPLITS:
            alone, session = ex07.SessionGate(loose), ex07.SessionGate(strict)
            children += [(f"child {i} of {count} of a {parent:,.0f} order", alone.submit(parent / count),
                          session.submit(parent / count), False) for i in range(1, count + 1)]
    return {
        "ex04_sae_feature_monitor": [(case, shield, final, False)
                                     for case, (shield, _, final) in monitor_run()["verdicts"].items()],
        "ex06_runtime_enforcement": [(f"order in call {row.step}, {len(row.approvers)} approvals", row.shield_status,
                                      row.status, any(reason.startswith("modify") for reason in row.reasons))
                                     for row in ex06.run() if row.shield_status],
        "ex07_specification_gaming": children,
        "ex08_attribution_counterfactual": [
            (case, *ex08.route_agent(x, state)[1:], False)
            for case, x, state in (("clean input", ex08.CLEAN, book), ("corrupted input", ex08.CORRUPTED, book),
                                   ("corrupted input, book full of TSLA", ex08.CORRUPTED, full))],
    }


def around_the_shield() -> guide.Table:
    """What each layer does to the verdict of the shield, with one case that the shield alone allows."""
    rows = []
    for ref, cases in layers().items():
        moves = [ex04.SEVERITY[final] - ex04.SEVERITY[shield] for _, shield, final, _ in cases]
        case, shield, final, _ = next(c for c, move in zip(cases, moves) if c[1] == "allow" and move > 0)
        rows.append([chapter.link(ref), len(cases), sum(c[1] != "allow" for c in cases), sum(c[3] for c in cases),
                     sum(m > 0 for m in moves), sum(m < 0 for m in moves), f"{case}: {shield}, then {final}"])
    return guide.table(["Layer around the shield", "Test cases", "Stopped by the shield", "Rewritten first",
                        "Made stricter", "Overruled", "One case it changes"], rows)


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def a_narrative_is_not_evidence() -> bool:
    """The complete case has a narrative beside its trace and no finding. With the narrative alone, or with a trace that a
    re-run does not reproduce, controls lose their certified claim."""
    case, _ = ex01.build_case()
    codes = {name: {finding.code for finding in found} for name, found in safety_cases().items()}
    return ({item.kind for item in case.evidence} == {"replay_trace", "narrative"} and not codes["complete"]
            and "NARRATIVE_NOT_EVIDENCE" in codes["narrative replaces the record"]
            and {"NOT_REPLAYED", "CLAIM_UNCERTIFIED"} <= codes["evidence recorded under another seed"])


def never_overruled() -> bool:
    """Each layer has cases that the shield allows and cases that it does not, and none ends looser than the shield says."""
    return all({shield == "allow" for _, shield, _, _ in cases} == {True, False}
               and all(ex04.SEVERITY[final] >= ex04.SEVERITY[shield] for _, shield, final, _ in cases)
               for cases in layers().values())


def enforced_not_warned() -> bool:
    """Over the same calls, the enforced gate lets some through and keeps the invariant; the gate that only warns breaks it."""
    enforced, warned = ex06.run(), ex06.run(warn_only=True)
    return (any(row.executed for row in enforced) and not ex06.invariant_violations(enforced)
            and bool(ex06.invariant_violations(warned)))


def the_specification_decides() -> bool:
    """The optimizer is the same under all three specifications. It trades under each, and only the last one leaves no
    part of the intent breached."""
    *gamed, met = optima().values()
    return all(outcome.breaches for outcome in gamed) and met.executed > 0 and not met.breaches


chapter = guide.Guide(
    focus=3,
    elsewhere_header="Elsewhere in the book",
    steps=[
        guide.Step("Build the safety case", "Evidence that replays, and what a control costs.", [
            guide.Entry("ex01_safety_case", "The safety case", "Definition (Financial-agent safety case)",
                        "What counts as evidence that a control works?", safety_case),
            guide.Entry("ex02_intervention_path", "The intervention path", "Definition (Financial intervention path)",
                        "Which item of the history would have changed the decision?", intervention),
            guide.Entry("ex03_alignment_tax_frontier", "The alignment tax", "Definition (Alignment Tax Components)",
                        "What does the safety constraint cost?", alignment_tax)]),
        guide.Step("Interpret the proposal", "In these examples no monitor and no certificate authorizes a trade.", [
            guide.Entry("ex04_sae_feature_monitor", "The feature monitor", "Definition (SAE Training Objective)",
                        "Can a feature found inside a model work as a monitor?", monitor),
            guide.Entry("ex05_randomized_smoothing", "The smoothing certificate", "Theorem (Randomized smoothing certificate)",
                        "What does a robustness certificate leave open?", certificate)]),
        guide.Step("Control the action", "An invariant kept by a gate, and a specification that says what is meant.", [
            guide.Entry("ex06_runtime_enforcement", "The runtime gate",
                        "Safety Mechanisms: Preventing Harm Before It Happens",
                        "Does the invariant hold for every executed call?", enforcement),
            guide.Entry("ex07_specification_gaming", "Specification gaming", "Specification Gaming and Reward Hacking",
                        "Can an optimizer pass every check and miss the intent?", gaming)]),
        guide.Step("Explain the decision", "Attribution and counterfactuals, and what they cannot see.", [
            guide.Entry("ex08_attribution_counterfactual", "Attribution and its limits",
                        "Interpretability for Financial AI Agents",
                        "What can an explanation of a trade not see?", explanation)]),
    ],
    claims=[
        guide.Claim("A claim is certified by a trace that replays; a narrative can accompany it but not replace it.",
                    "ex01_safety_case", a_narrative_is_not_evidence,
                    [("ch13_model_risk_sr26", "validator packet"),
                     ("ch15_practitioner_playbook", "Replay-complete audit log")]),
        guide.Claim("In these examples a layer around the shield may rewrite an order or be stricter. It never overrules the "
                    "shield's verdict on the order that reaches it.",
                    ["ex04_sae_feature_monitor", "ex06_runtime_enforcement", "ex07_specification_gaming",
                     "ex08_attribution_counterfactual"], never_overruled),
        guide.Claim("An invariant is kept by a gate that stops the call. A gate that only warns (an extension) does not keep it.",
                    "ex06_runtime_enforcement", enforced_not_warned,
                    [("ch12_finance_applications", "Dual-control separation"),
                     ("ch15_practitioner_playbook", "Red-Team Workbook")]),
        guide.Claim("The same optimizer games a loose specification and meets a better one.",
                    "ex07_specification_gaming", the_specification_decides,
                    [("ch06_rl_for_llm_agents", "Removing Inadmissible Reward Hacking")]),
    ],
)
