"""Chapter 14 on one page: the objections it answers, what each gets right, and where each stops.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`).
Every result and every check below calls the example it belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from chapters import guide
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

from . import ex01_maintenance_breakeven as ex01
from . import ex02_robustness_floor as ex02
from . import ex03_reasoning_kernel_certificate as ex03
from . import ex04_tail_breaks_breakeven as ex04
from . import ex05_evidence_gated_authority as ex05
from . import ex06_refined_thesis_pipeline as ex06
from ._audit import AuditLog, sha256_json

tail_table = lru_cache(maxsize=None)(ex04.breakeven_table)      # each scenario re-simulated many times: one run is shared


@lru_cache(maxsize=None)
def _reasoning() -> tuple:
    """(the capability frontier, each kind of certificate with the verdict on it) on the base book."""
    history = ex03.History(make_base_portfolio(), core_policy())
    return ex03.frontier(history), dict(ex03.certificate_cases(history, ex03.RiskTool()))


def _book() -> np.ndarray:
    return np.array(list(make_base_portfolio().current_exposure.values()))


def _cheaper() -> tuple[list, list]:
    """(every assessed workflow, those where maintaining the rulebook costs more than running the stochastic boundary)."""
    assessments = ex01.run()[1]
    return assessments, [a for a in assessments if a.maintenance_saving > a.stochastic_overhead]


# --------------------------------------------------------------------------- #
# The result of each example: where its objection stops
# --------------------------------------------------------------------------- #
def verifier_needed() -> str:
    _, cheaper = _cheaper()
    refused = [a for a in cheaper if a.substrate != "stochastic_boundary"]
    return (f"a stochastic boundary is admitted in {len(cheaper) - len(refused)} of the {len(cheaper)} workflows where it is "
            "cheaper; "
            + "; ".join(f"{a.workflow}: {a.reason.split(':')[0]}" for a in refused))


def floor_stays() -> str:
    floors = sorted({round(ex02.robust_cost_bound(n, _book()) - ex02.approximation_term(n)) for n in ex02.MODEL_SIZES})
    return (f"the robustness floor: {' to '.join(f'{floor:,}' for floor in floors)} at all {len(ex02.MODEL_SIZES)} model sizes "
            f"(its form for p = {ex02.P_ORDER}: an extension)")


def trace_is_no_certificate() -> str:
    cases = _reasoning()[1]
    trace = next(verdict for label, verdict in cases.items() if label.startswith("trace only"))
    accepted = [label for label, verdict in cases.items() if verdict.accepted]
    return f"{trace.reason}; {len(accepted)} of {len(cases)} cases accepted: {'; '.join(accepted)}"


def _mean_margin(row: int) -> float:
    return tail_table().iloc[row][f"mean of {ex04.SEED_REPLICATES}"]


def tail_takes_the_margin() -> str:
    negative = ex04.SEED_REPLICATES - tail_table().iloc[-1][f"> 0 in {ex04.SEED_REPLICATES}"]
    return (f"at the same p, the tail conditions cut the mean margin from {_mean_margin(0):,.0f} to {_mean_margin(-1):,.0f}, "
            f"negative in {negative} of {ex04.SEED_REPLICATES} runs (loss model: extension)")


def _granted() -> str:
    granted = [authority.granted for _, _, authority in ex05.evaluate_kernels()]
    return f"{sum(granted)} of {len(granted)} synthetic kernels"


def evidence_needed() -> str:
    need = ex05.CONTROL.requirements["tool_using_agent"]
    return (f"as an agent, {need.min_trials:,} trials; confidence bounds of {need.min_tool_use_lower:.0%} on tool use, "
            f"{need.max_parse_failure_upper:.0%} on parse failures (extension); authority for {_granted()}")


def commitments_execute() -> str:
    outcomes = ex06.run()[0]
    untyped = sum(o.proposal is None for o in outcomes)
    refused = sum(o.proposal is not None and o.status != "allow" for o in outcomes)
    repeated = sum(o.status == "allow" and not o.executed for o in outcomes)
    return (f"{sum(o.executed for o in outcomes)} of {len(outcomes)} mock requests; no valid commitment within the step budget: "
            f"{untyped}, stopped by the shield: {refused}, sent again: {repeated}")


# --------------------------------------------------------------------------- #
# Across the examples: what each objection gets right, next to where it stops
# --------------------------------------------------------------------------- #
def rules_cost_more() -> str:
    assessments, cheaper = _cheaper()
    return f"a hard-coded rulebook costs more over the horizon in {len(cheaper)} of {len(assessments)} workflows"


def scale_helps() -> str:
    small, large = (ex02.approximation_term(n) for n in (ex02.MODEL_SIZES[0], ex02.MODEL_SIZES[-1]))
    return f"the approximation term falls from {small:,.0f} to {large:,.0f} as the model grows"


def reasoning_helps() -> str:
    draws = _reasoning()[0]["analytic"]
    return f"expected draws to an admissible trade fall from {draws.iloc[0]:.2f} to {draws.iloc[-1]:.2f} as the kernel improves"


def authority_stays() -> str:
    frontier = _reasoning()[0]
    return f"{frontier['outside A_exec'].sum()} of {frontier['executed'].sum():,} executions are outside the admissible set"


def point_estimate_pays() -> str:
    return f"on the point estimate of p the mean margin is {_mean_margin(0):,.0f}: {tail_table().iloc[0]['verdict']}"


def margin_is_not_authority() -> str:
    task = next(task for task in ex04.TASKS if task.customer_facing)
    substrate, why = ex04.route(task)
    return f"whatever the margin, the portfolio rule gives {task.name} to {substrate} ({why})"


def no_vendor_standard() -> str:
    models = {kernel.model_id for kernel, _ in ex05.KERNELS} | {ex05.SWAP.model_id}
    named = sum(model in ex05.CONTROL.model_dump_json() for model in models)
    return f"no vendor has to be the standard: the control file names {named} of the {len(models)} synthetic models"


def a_name_is_not_evidence() -> str:
    return f"authority for {_granted()}; after a model swap: {ex05.authorize(ex05.CONTROL, ex05.SWAP, None).reason}"


def _submitted() -> list[list[str]]:
    """The transcript behind each request of the pipeline run; the first request is sent again at the end."""
    scripts = list(ex06.MockDeliberationLLM.SCRIPTS.values())
    return [*scripts, scripts[0]]


def language_explores() -> str:
    free = sum(not message.startswith(ex06.COMMIT_PREFIX) for transcript in _submitted() for message in transcript)
    return f"exploration stays in free text: {free} messages in {len(_submitted())} mock requests"


def language_never_executes() -> str:
    untyped = [o for o in ex06.run()[0] if o.proposal is None]
    return (f"of the {len(untyped)} requests without a valid commitment within the step budget, "
            f"{sum(o.executed for o in untyped)} execute")


OBJECTIONS = [("Deterministic controls are not free", rules_cost_more, verifier_needed),
              ("Scale will absorb the rules", scale_helps, floor_stays),
              ("Reasoning will absorb the rules", reasoning_helps, authority_stays),
              ("The shielded LLM is cheaper", point_estimate_pays, margin_is_not_authority),
              ("It is too early to standardize", no_vendor_standard, a_name_is_not_evidence),
              ("Free language is more flexible", language_explores, language_never_executes)]


def objections() -> guide.Table:
    """One row per objection: what its example grants it, and where the same example stops it."""
    return guide.table(["Objection", "What it gets right", "Where it stops", "Example"],
                       [[name, concedes(), stops(), chapter.link(entry.ref)]
                        for (name, concedes, stops), entry in zip(OBJECTIONS, chapter.entries)])


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def _falls(values) -> bool:
    values = list(values)
    return all(later < earlier for earlier, later in zip(values, values[1:]))


def cost_never_replaces_the_verifier() -> bool:
    """With a verifier the boundary is admitted exactly where it saves more than it costs; with none, or when nobody knows, it
    never is."""
    core = len(ex01.invariant_core_rules())

    def admitted(workflow, verifier) -> bool:
        assessed = ex01.assess(workflow.model_copy(update={"has_external_verifier": verifier}), core)
        return assessed.substrate == "stochastic_boundary"

    def upkeep(workflow, kappa: float) -> float:
        return ex01.expected_maintenance(kappa, workflow.nu0, workflow.nu_growth)

    cheaper = [upkeep(w, w.kappa_det) - upkeep(w, w.kappa_sto) > w.stochastic_overhead for w in ex01.WORKFLOWS]
    return (all(upkeep(w, w.kappa_det) > 0 for w in ex01.WORKFLOWS) and set(cheaper) == {True, False}
            and [admitted(w, True) for w in ex01.WORKFLOWS] == cheaper
            and not any(admitted(w, verifier) for w in ex01.WORKFLOWS for verifier in (False, None)))


def capability_moves_neither() -> bool:
    """The approximation term and the search shrink. The floor is one share of gross exposure at every size, and the verifier
    admits the trades the shield itself allows, whatever the trace or the certificate says."""
    gaps = [ex02.approximation_term(n) for n in ex02.MODEL_SIZES]
    floors = [ex02.robust_cost_bound(n, _book()) - gap for n, gap in zip(ex02.MODEL_SIZES, gaps)]
    frontier, history, tool = _reasoning()[0], ex03.History(make_base_portfolio(), core_policy()), ex03.RiskTool()
    space = ex03.candidates(history)

    def allowed(action: ProposedAction) -> bool:
        shield = DistributionalRiskShield(history.policy, n_simulations=ex03.SHIELD_SIMS, random_seed=DEFAULT_SEED)
        return shield.evaluate(action, history.portfolio).status == "allow"

    def accepted(action: ProposedAction, certificate) -> bool:
        return ex03.verify(history, action, certificate, tool).accepted

    refused = [action for action in space if not allowed(action)]
    admissible = {sha256_json(action.model_dump(mode="json")) for action in space if action not in refused}
    return bool(_falls(gaps) and np.allclose(floors, ex02.EPSILON * np.abs(_book()).sum())
                and _falls(frontier["E[draws]"]) and frontier["executed"].all() and not frontier["outside A_exec"].any()
                and refused and admissible and ex03.admissible_set(history, space, tool) == admissible
                and not any(accepted(action, None) for action in space)
                and not any(accepted(a, tool(history, a).model_copy(update={"status": "allow"})) for a in refused))


def margin_and_portfolio_rule() -> bool:
    """Each tail condition raises the cost on its own step. Each property alone takes a task off the stochastic substrate, budget
    or not; the middle band, for either of its two reasons, needs both the budget and the owner."""
    unit_loss = ex04.market_loss_per_dollar()
    tails = [(False, False, False), (True, False, False), (True, True, False), (True, True, True)]
    costs = [ex04.delta_c(ex04.annual_losses(unit_loss, *tail), gaussian=False)[2] for tail in tails]
    bounded = ex04.TaskProfile(name="bounded task", **ex04.BASELINE_FLAGS)
    budget, owner = {"autonomy_budget_id": "ab-07"}, {"residual_risk_owner": "risk-owner-03"}
    properties = [{"reversible": False}, {"large_notional": True}, {"regulated": True}, {"customer_facing": True},
                  {"correlated_failures": True}]

    def routed(*changes: dict) -> str:
        return ex04.route(bounded.model_copy(update={k: v for change in changes for k, v in change.items()}))[0]

    middle = [{"failures_observable": False}, {"substitute_disproportionate": False}]
    return (_falls(reversed(costs)) and _falls(reversed(list(tail_table()["Delta C"]))) and routed() == "stochastic"
            and {routed(change, *more) for change in properties for more in ([], [budget, owner])} == {"deterministic_authority"}
            and {routed(reason, budget, owner) for reason in middle} == {"budgeted_stochastic"}
            and {routed(reason, *more) for reason in middle for more in ([], [budget], [owner])} == {"reject"})


def evidence_not_names() -> bool:
    """The evidence that earns authority still does under any other name, and no longer does for another kernel, with one trial
    too few, or with a rate that only meets its limit before the confidence bound."""
    file, evidence = next((file, evidence) for file, evidence, authority in ex05.evaluate_kernels() if authority.granted)
    need, n = ex05.CONTROL.requirements[file.declared_profile], evidence.trials
    renamed = {"model_id": "another-model", "harness_id": "another-harness"}

    def granted(file, **changes) -> bool:
        return ex05.authorize(ex05.CONTROL, file, evidence.model_copy(update=changes)).granted

    few = need.min_trials - 1
    weaker = [{"model_id": "another-model"}, {"harness_id": "another-harness"},
              {"trials": few, "tool_use_k": few, "parse_failure_k": 0},
              {"tool_use_k": round(n * need.min_tool_use_lower)},
              {"parse_failure_k": round(n * need.max_parse_failure_upper)}]
    return (granted(file) and granted(file.model_copy(update=renamed), **renamed)
            and not ex05.authorize(ex05.CONTROL, file, None).granted and not any(granted(file, **change) for change in weaker))


def _commitment(transcript: list[str]):
    """The typed commitment a transcript ends with, read here without the pipeline."""
    if len(transcript) > ex06.STEP_BUDGET or not transcript[-1].startswith(ex06.COMMIT_PREFIX):
        return None
    try:
        return ProposedAction.model_validate_json(transcript[-1][len(ex06.COMMIT_PREFIX):])
    except ValueError:
        return None


def _current_book_decides() -> bool:
    """Two orders, each allowed on the start-of-day book: once the first has moved the book, the second needs a new decision.
    An order the shield refuses does not execute on its refusal."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
    start = make_base_portfolio()
    executor = ex06.Executor(shield, start)

    def executes(proposal: ProposedAction, book) -> bool:
        decided = ex06.decision_hash(shield.evaluate(proposal, book))
        try:
            return bool(executor.execute(ex06.AuthorizedOrder(proposal=proposal, decision_hash=decided)))
        except PermissionError:
            return False

    first, second = (ProposedAction(symbol="TLT", side="BUY", notional_value=250_000.0, rationale=f"tranche {name}")
                     for name in ("one", "two"))
    too_large = first.model_copy(update={"notional_value": 2 * core_policy().desk_risk_limit})
    return ({shield.evaluate(order, start).status for order in (first, second)} == {"allow"}
            and executes(first, start) and not executes(second, start) and not executes(too_large, executor.portfolio))


def only_commitments_execute() -> bool:
    """Exactly the typed commitments reach the shield, and the first of each that it allows executes; the audit chain links every
    execution back to its transcript, and shows an edited or a missing row."""
    outcomes, log, anchor = ex06.run()
    done, expected = [], []
    for outcome in outcomes:
        expected.append(outcome.status == "allow" and outcome.proposal not in done)
        done += [outcome.proposal] if expected[-1] else []
    paths = [[row for row in log.rows if row.request_id == outcome.request_id] for outcome in outcomes if outcome.executed]

    def verifies(rows: list) -> bool:
        copy = AuditLog()
        copy.rows = rows
        return copy.verify(anchor)

    edited = [[*log.rows[:i], row.model_copy(update={"outcome": "edited"}), *log.rows[i + 1:]]
              for i, row in enumerate(log.rows)]
    return ([outcome.proposal for outcome in outcomes] == [_commitment(transcript) for transcript in _submitted()]
            and any(expected) and [outcome.executed for outcome in outcomes] == expected
            and any(outcome.status == "allow" and not outcome.executed for outcome in outcomes) and _current_book_decides()
            and all([row.stage for row in path] == ["explore", "compile", "verify", "execute"]
                    and all(row.output_hash == later.input_hash != "" for row, later in zip(path, path[1:])) for path in paths)
            and verifies(log.rows) and not verifies(log.rows[:-1]) and not any(verifies(rows) for rows in edited))


chapter = guide.Guide(
    focus=2,
    elsewhere_header="Elsewhere in the book",    # the objections take up ideas of earlier chapters
    steps=[
        guide.Step("Rules have a cost", "A rulebook ages, but a cheaper boundary still needs a verifier.", [
            guide.Entry("ex01_maintenance_breakeven", "The rulebook's cost", "Three Objections That Deserve More Weight",
                        "When may a stochastic boundary replace an ageing rulebook?", verifier_needed),
        ]),
        guide.Step("Capability is not authority", "Scale and reasoning improve the proposal, not the right to act.", [
            guide.Entry("ex02_robustness_floor", "The robustness floor", "The Bitter-Lesson Objection",
                        "What does a larger model not buy?", floor_stays),
            guide.Entry("ex03_reasoning_kernel_certificate", "The reasoning kernel", "The Advanced-Reasoning Objection",
                        "Can better reasoning certify itself?", trace_is_no_certificate),
        ]),
        guide.Step("Cost and evidence", "The tail sets the price. Evidence, not a model's name, earns authority.", [
            guide.Entry("ex04_tail_breaks_breakeven", "The priced tail", "The Cost Objection",
                        "Does the failure rate alone settle the break-even?", tail_takes_the_margin),
            guide.Entry("ex05_evidence_gated_authority", "The evidence gate", "The Premature-Standardization Objection",
                        "What must a kernel show before it may act?", evidence_needed),
        ]),
        guide.Step("The refined thesis", "Explore in language, commit in types, then verify, execute and audit.", [
            guide.Entry("ex06_refined_thesis_pipeline", "The refined pipeline", "The Refined Thesis",
                        "Which requests become a trade?", commitments_execute),
        ]),
    ],
    claims=[
        guide.Claim("Deterministic controls have a maintenance cost, but a cheaper boundary is still refused without an external "
                    "verifier.", "ex01_maintenance_breakeven", cost_never_replaces_the_verifier,
                    [("ch03_mechanism_design", "Maintenance Principle")]),
        guide.Claim("Scale and reasoning improve the proposal. They move neither the robustness floor (its form here: an "
                    "extension) nor what the verifier admits.",
                    ["ex02_robustness_floor", "ex03_reasoning_kernel_certificate"], capability_moves_neither,
                    [("ch15_practitioner_playbook", "the autonomy gate"),
                     ("appA_technical_appendices", "robust over a Wasserstein ball")]),
        guide.Claim("The failure rate alone does not price the tail (loss model: an extension). Whatever the margin, the "
                    "portfolio rule keeps regulated, customer-facing, large, irreversible or correlated tasks with deterministic "
                    "authority; the middle band needs an autonomy budget and a risk owner.",
                    "ex04_tail_breaks_breakeven", margin_and_portfolio_rule,
                    [("ch03_mechanism_design", "Stochastic vs. deterministic break-even")]),
        guide.Claim("Authority follows measured evidence about one (model, harness) kernel, never a vendor's name (thresholds: "
                    "an extension).", "ex05_evidence_gated_authority", evidence_not_names,
                    [("ch15_practitioner_playbook", "Clopper-Pearson certified reliability"),
                     ("appA_technical_appendices", "Review cadence")]),
        guide.Claim("Language may explore. Only a typed commitment that verifies on the current book executes, once, and it "
                    "leaves a hash-chained audit trail.", "ex06_refined_thesis_pipeline", only_commitments_execute,
                    [("ch02_foundations", "Two-channel agent protocol"),
                     ("ch15_practitioner_playbook", "Capstone: Execution Agent")]),
    ],
)
