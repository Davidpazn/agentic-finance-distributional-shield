"""Chapter 13 on one page: the steps of its argument, the question each example answers, and the claims it supports.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`).
Every result and every check below calls the example it belongs to; no number and no verdict is typed here.
Illustrative, not legal advice.
"""
from __future__ import annotations

from datetime import date, timedelta
from functools import lru_cache

from agentic_spine import core_policy
from chapters import guide

from . import ex01_scope_decomposition as ex01
from . import ex02_materiality_aggregate_risk as ex02
from . import ex03_validator_packet as ex03
from . import ex04_outcomes_monitoring as ex04
from . import ex05_three_file_governance as ex05
from . import ex06_change_management as ex06
from . import ex07_legal_currency_overlay as ex07
from . import ex08_aat_ledger as ex08

run = lru_cache(maxsize=None)(ex03.run_experiment)            # the execution-spine run that Examples 3 and 8 start from


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def models() -> str:
    decisions = [ex01.classify(component) for component in ex01.companion_stack()]
    named = [d.component_id for d in decisions if d.sr26_model]
    rest = [d.control_regime for d in decisions if not d.sr26_model]
    return (f"{' and '.join(named)}; the other {len(rest)} of {len(decisions)} components fall under {len(set(rest))} "
            "other control regimes")


def tiers() -> str:
    inventory = {w.workflow_id: w for w in ex02.synthetic_inventory()}
    shown = "; ".join(f"{w.sophistication}: {ex02.materiality_tier(w)[0].name}"
                      for w in (inventory["wf-shield-gates"], inventory["wf-meeting-notes"]))
    shared = [r.dependency for r in ex02.dependency_view(list(inventory.values())) if r.escalate and not r.material_dependents]
    return f"{shown} (tier rule: an extension); shared service escalated with no material user: {', '.join(shared) or 'none'}"


def packet() -> str:
    made = ex03.assemble_validator_packet(run())
    bench, (k, n) = made.benchmark_recovery, made.replay_reproduced
    return (f"replay {k}/{n}, boundary cases {bench.boundary_agree}/{bench.boundary_cases}, {len(made.audit_rows)} audit rows "
            f"questioned; gaps found: {len(ex03.challenge_gaps(made))}")


def weeks() -> str:
    simulated = ex04.simulate_deployment()
    quiet = [week for week in simulated if not ex04.fired_triggers(week)]
    first = next(week for week in simulated if ex04.fired_triggers(week))
    return (f"target met in {sum(week.kpi_met for week in simulated)} of {len(simulated)} weeks (assumed), no trigger in "
            f"{len(quiet)}; week {first.week}: {ex04.outcomes_verdict(first)}")


def files() -> str:
    package, components = ex05.companion_package(), ex05.companion_stack()
    three, memo = (len(ex05.review(p.model_dump(), components)) for p in (package, ex05.single_model_memo(package)))
    return f"findings against the three files: {three}; against a single model memo: {memo} (placement map: an extension)"


def _level(factor: float) -> ex06.ChangeAssessment:
    """The review a change of the desk risk limit by this factor needs."""
    package, policy = ex06.companion_package(), core_policy()
    changed = policy.model_copy(update={"desk_risk_limit": policy.desk_risk_limit * factor})
    return ex06.classify_change(package, policy, package, changed)


def changes() -> str:
    package, policy = ex06.companion_package(), core_policy()
    updated = ex06.edit(package, "agent_control_file.vendor_model_id", "vendor-llm-a@2026-07")
    status, _ = ex06.may_act(updated, policy, ex06.fingerprint(package, policy))
    return (f"desk limit halved: {_level(0.5).level.name}; doubled: {_level(2.0).level.name} (levels: an extension); "
            f"unreviewed vendor update: {status}")


def _approval(day, reviewed=None) -> str:
    """The gate's verdict on this day for the companion's legal review, or for the same review made on another day."""
    acf = ex07.companion_package().agent_control_file
    return ex07.approval_gate(reviewed or acf.legal_review_date, acf.legal_calendar_assumption, day)[0]


def _last_day(reviewed) -> date:
    """The last day on which a review of this date still carries an approval, asked of the gate day by day."""
    last = reviewed
    while _approval(last + timedelta(days=1), reviewed) == "allow":
        last += timedelta(days=1)
    return last


def currency() -> str:
    """The last day of the companion's review, the milestone that ends it, and how long a review after all milestones lasts."""
    reviewed, after_all = ex07.companion_package().agent_control_file.legal_review_date, max(day for day, _ in ex07.MILESTONES)
    last = _last_day(reviewed)
    milestone = next(name for day, name in ex07.MILESTONES if day == last + timedelta(days=1))
    return (f"the review of {reviewed} lasts to {last}, the day before the {milestone}; without a milestone, "
            f"{(_last_day(after_all) - after_all).days} days (extension)")


def tampering() -> str:
    ledger = ex08.build_ledger(run())
    records, anchor = ledger.records, ledger.head()
    flipped = [r.model_copy(update={"decision": "allow"}) if r.seq == 5 else r for r in records]
    cut = records[:-2]
    alone, anchored = (ex08.verify_chain(cut, reference)[0] for reference in (_own_head(cut), anchor))
    return (f"a flipped decision is found at record {ex08.verify_chain(flipped, anchor)[1]}; a cut tail is "
            f"{'not found' if alone else 'found'} by the chain, {'not found' if anchored else 'found'} by the outside anchor "
            "(extension)")


def _own_head(records: list) -> tuple[int, str]:
    return len(records), records[-1].row_hash


# --------------------------------------------------------------------------- #
# Across the examples: what is said about each component
# --------------------------------------------------------------------------- #
def components() -> guide.Table:
    """For each component of Example 1: is it a model, which regime governs it, and which of Example 5's files documents it."""
    package, rows = ex05.companion_package(), []
    for component in ex01.companion_stack():
        decision = ex01.classify(component)
        found = [name for name in ex05.FILES if component.component_id in getattr(package, name).component_ids]
        rows.append([component.component_id, "yes" if decision.sr26_model else "no", decision.control_regime,
                     ", ".join(found).replace("_", " ") or "NONE"])
    return guide.table(["Component", "A model by the test", "Control regime", "Documented in"], rows, strong=["yes", "NONE"])


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def scope_and_materiality() -> bool:
    """Some components are models and each has a regime, one with an open question too. No tier moves with the technology alone,
    and a low one rises with each thing a decision could do."""
    stack = ex01.companion_stack()
    decisions = [ex01.classify(component) for component in stack]
    gates = next(component for component in stack if component.component_id == "shield-gates")
    unassessed = ex01.classify(gates.model_copy(update={"applies_theory": None}))

    def tier(workflow, **changes):
        return ex02.materiality_tier(workflow.model_copy(update=changes))[0]

    inventory = {workflow.workflow_id: workflow for workflow in ex02.synthetic_inventory()}
    notes = inventory["wf-meeting-notes"]
    impacts = [{"exposure": ex02.Tier.HIGH}, {"purpose": ex02.Tier.HIGH}, {"reversible": False}, {"fast_propagation": True},
               {"independent_fallback": False}]
    return (0 < sum(bool(d.sr26_model) for d in decisions) < len(decisions)
            and all(d.control_regime not in ("", ex01.GOVERNANCE_REVIEW) for d in decisions)
            and unassessed.sr26_model is None and unassessed.control_regime == ex01.GOVERNANCE_REVIEW != ""
            and all(tier(workflow) == tier(workflow, sophistication=other.sophistication)
                    for workflow in inventory.values() for other in inventory.values())
            and all(tier(notes, **impact) > tier(notes) for impact in impacts))


def evidence_not_targets() -> bool:
    """The packet has no gap, and has one as soon as an artifact is missing or does not reproduce. All weeks meet the target;
    the ones with too many overrides or near misses are not called on target."""
    made, weeks = ex03.assemble_validator_packet(run()), ex04.simulate_deployment()
    bench, (_, n), (first, *rows) = made.benchmark_recovery, made.replay_reproduced, made.audit_rows
    weaker = [*({name: None} for name, _ in made), {"replay_reproduced": (n - 1, n)}, {"replay_reproduced": (0, 0)},
              {"benchmark_recovery": bench.model_copy(update={"book_mismatches": ["edited"]})},
              {"benchmark_recovery": bench.model_copy(update={"boundary_agree": bench.boundary_agree - 1})},
              {"audit_rows": [{**first, "committed": not first["committed"]}, *rows]}]
    strained = [week.override_rate > ex04.OVERRIDE_RATE_MAX or week.near_miss_rate > ex04.NEAR_MISS_RATE_MAX for week in weeks]
    return (not ex03.challenge_gaps(made) and all(ex03.challenge_gaps(made.model_copy(update=change)) for change in weaker)
            and all(week.kpi_met for week in weeks) and set(strained) == {True, False}
            and [ex04.outcomes_verdict(week) != "on target" for week in weeks] == strained)


def _bounds() -> list[tuple]:
    """Each bound on the agent in the risk policy and the autonomy budget, as two (package, policy) that differ in it alone: the
    stricter, the wider. New rights and new uses are not here: their rows of the table start at formal reapproval."""
    package, policy = ex05.companion_package(), core_policy()
    budget = package.agent_control_file.autonomy_budget
    rules = [(name, limit, 2 * limit) for name, limit in policy.model_dump().items() if isinstance(limit, float)]
    rules += [("long_only", True, False), ("reject_on_tail_probability", True, False), ("escalate_on_liquidity", False, True),
              ("restricted_list", policy.restricted_list, policy.restricted_list[1:])]
    fields = [("max_steps", budget.max_steps, budget.max_steps + 1), ("max_time_horizon", budget.max_time_horizon, "1w"),
              ("max_notional", budget.max_notional, 2 * budget.max_notional), ("max_notional", budget.max_notional, None),
              ("human_approval_required_for", budget.human_approval_required_for, [])]
    return [*(tuple((package, policy.model_copy(update={name: value})) for value in pair) for name, *pair in rules),
            *(tuple((ex06.edit(package, f"agent_control_file.autonomy_budget.{name}", value), policy) for value in pair)
              for name, *pair in fields)]


def files_and_authority() -> bool:
    """A memo has a finding for each component that is no model. Each change gets at least what its row prints, also when it
    takes rights away. A bound of the policy or the budget gets formal reapproval when it is loosened, not when tightened."""
    package, policy, stack = ex05.companion_package(), core_policy(), ex05.companion_stack()
    memo = ex05.lint(ex05.single_model_memo(package), stack)
    others = [component.component_id for component in stack if not ex01.classify(component).sr26_model]
    formal = ex06.ReviewLevel.FORMAL_REAPPROVAL

    def printed(row: int) -> ex06.ReviewLevel:
        _, revalidation, review, _ = ex06.CHANGE_TABLE[row]
        if "approval" in review or "reassessment" in review:
            return formal
        independent = revalidation.startswith("Usually yes")
        return ex06.ReviewLevel.INDEPENDENT_REVIEW if independent else ex06.ReviewLevel.TARGETED_REGRESSION

    withdrawn = ("withdraw a permission", 2, ex06.edit(package, "systems_control_file.permissions", []), policy)
    levels = [(ex06.classify_change(package, policy, new, rules), row)
              for _, row, new, rules in [*ex06.table_changes(), withdrawn]]
    return (not ex05.lint(package, stack) and bool(others) and all(any(f.startswith(f"{cid}:") for f in memo) for cid in others)
            and all(row in change.table_rows and change.level >= printed(row) for change, row in levels)
            and all(ex06.classify_change(*wider, *stricter).level < ex06.classify_change(*stricter, *wider).level == formal
                    for stricter, wider in _bounds()))


def _edited(records: list, at: int, relink: bool) -> list:
    """The chain with one decision changed. With `relink` the hashes from there on fit again, made without the signing key."""
    chain = list(records)
    chain[at] = chain[at].model_copy(update={"decision": f"{chain[at].decision} (edited)"})
    for i in range(at, len(chain) if relink else at):
        linked = chain[i].model_copy(update={"prev_hash": chain[i - 1].row_hash if i else ex08.GENESIS})
        row_hash = ex08.sha256_hex(linked.model_dump(exclude={"row_hash", "signature"}))
        chain[i] = linked.model_copy(update={"row_hash": row_hash})
    return chain


def dated_and_anchored() -> bool:
    """Approval ends at the milestone and needs a date; every edited record is found without an anchor, relinked or not; a cut
    tail is found only with one."""
    ledger, acf = ex08.build_ledger(run()), ex07.companion_package().agent_control_file
    records, anchor = ledger.records, ledger.head()
    edited = [_edited(records, at, relink) for at in range(len(records)) for relink in (False, True)]
    return ((_approval(ex07.AS_OF_AS_PRINTED[1]), _approval(ex07.AI_ACT_GENERAL_APPLICATION)) == ("allow", "reject")
            and ex07.approval_gate(None, acf.legal_calendar_assumption, ex07.AS_OF_AS_PRINTED[1])[0] == "reject"
            and ex08.verify_chain(records, anchor)[0]
            and not any(ex08.verify_chain(chain, _own_head(chain))[0] for chain in edited)
            and ex08.verify_chain(records[:-2], _own_head(records[:-2]))[0] and not ex08.verify_chain(records[:-2], anchor)[0])


chapter = guide.Guide(
    focus=1,
    steps=[
        guide.Step("Decompose and tier", "Few parts are models, all are governed, and impact decides what matters.", [
            guide.Entry("ex01_scope_decomposition", "The model test", "The new model boundary",
                        "Which parts of the stack are models, and who governs the rest?", models),
            guide.Entry("ex02_materiality_aggregate_risk", "Two materiality views",
                        "Materiality, inherent risk, and aggregate exposure", "Does a more advanced system matter more?", tiers),
        ]),
        guide.Step("Challenge and monitor", "Evidence a validator can question, then triggers for every week.", [
            guide.Entry("ex03_validator_packet", "The validator packet", "Effective challenge for systems that delegate",
                        "Is there enough evidence to challenge the agent?", packet),
            guide.Entry("ex04_outcomes_monitoring", "Four monitored weeks", "Validation and monitoring after SR 26-2",
                        "Is a week on target a good week?", weeks),
        ]),
        guide.Step("Document and control change", "Three files with owners. Review follows effective authority.", [
            guide.Entry("ex05_three_file_governance", "The three files", "A three-file governance architecture",
                        "Can one memo document the whole agent?", files),
            guide.Entry("ex06_change_management", "The change table", "Change management after the 2026 revision",
                        "Which review does a change need, and what stops one without it?", changes),
        ]),
        guide.Step("Date it and prove it", "Approval needs a current legal review. Signed records show tampering.", [
            guide.Entry("ex07_legal_currency_overlay", "The legal-currency gate", "Cross-jurisdiction overlay: the EU AI Act",
                        "How long does a legal review stay current?", currency),
            guide.Entry("ex08_aat_ledger", "The audit ledger", "Immutable audit: Agent Audit Trail",
                        "Which edits to the audit record are found?", tampering),
        ]),
    ],
    claims=[
        guide.Claim("Model scope is narrow and governance scope is total. Materiality follows what a decision can do, not how "
                    "advanced the technology is (tier rule: an extension).",
                    ["ex01_scope_decomposition", "ex02_materiality_aggregate_risk"], scope_and_materiality,
                    [("ch15_practitioner_playbook", "Use-Case Triage")]),
        guide.Claim("Effective challenge needs evidence that reproduces. A target that is met does not replace it (here in "
                    "simulated weeks, with the target assumed met).",
                    ["ex03_validator_packet", "ex04_outcomes_monitoring"], evidence_not_targets,
                    [("ch15_practitioner_playbook", "Red-Team Workbook")]),
        guide.Claim("One memo cannot document the stack. The table row a change touches sets its minimum review, and added "
                    "authority raises it to formal reapproval (placement map and levels: extensions).",
                    ["ex05_three_file_governance", "ex06_change_management"], files_and_authority,
                    [("ch15_practitioner_playbook", "approval bound to a version hash"),
                     ("appA_technical_appendices", "Review cadence")]),
        guide.Claim("An approval rests on a dated legal reading. A signed hash chain shows an edited record, and a missing tail "
                    "only against an anchor kept outside it (the anchor: an extension).",
                    ["ex07_legal_currency_overlay", "ex08_aat_ledger"], dated_and_anchored,
                    [("ch15_practitioner_playbook", "Replay-complete audit log"),
                     ("appA_technical_appendices", "minimal audit row")]),
    ],
)
