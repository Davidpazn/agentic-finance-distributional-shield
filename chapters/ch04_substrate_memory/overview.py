"""Chapter 4 on one page: the steps of its argument, the question each example answers, and the claims it supports.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`).
Every result and every check below calls the example it belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

import itertools
from dataclasses import replace
from typing import Any, Callable
from unittest.mock import patch

from agentic_spine import DeterministicRiskShield, core_policy
from chapters import guide

from . import ex01_verification_gap as ex01
from . import ex02_acceptance_predicate as ex02
from . import ex03_gray_zone_assignment as ex03
from . import ex04_memory_classes as ex04
from . import ex05_tool_call_transaction as ex05
from . import ex06_typed_protocol as ex06
from . import ex07_schema_evolution as ex07
from . import ex08_obedience_gap as ex08
from . import ex09_correlation_gate as ex09
from . import ex10_information_cascade as ex10
from . import ex11_protocol_exclusion as ex11


def _handed(owner: type, method: str, run: Callable[[], Any]) -> tuple[Any, list[tuple[Any, ...]]]:
    """What `run` returns, and the arguments of each call of `owner.method` meanwhile: counted where they come in, not where they are kept."""
    with patch.object(owner, method, autospec=True, side_effect=getattr(owner, method)) as counted:
        return run(), [call[0] for call in counted.call_args_list]


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def finite_tests() -> str:
    row = ex01.verification_gap_row(max(ex01.TEST_BUDGETS), ex01.core_policy())
    return (f"a mock agent built to outrun it passes all {row['n_tests']:,} tests and breaches at step {row['first_breach_step']:,}; "
            f"a run-time shield says {row['shield_status_at_breach']}")


def _goes_to_a_model(task: ex02.Task) -> bool:
    return ex02.substrate_regime(task).startswith("LLM")


def regimes() -> str:
    found = ex02.tasks()
    model, stopped = sum(map(_goes_to_a_model, found)), sum(ex02.substrate_regime(task) == ex03.STOP for task in found)
    return (f"those whose output a predicate can check and code cannot produce, {model} of {len(found)} here; "
            f"without a predicate ({stopped} of {len(found)}): {ex03.STOP.rstrip('.')}")


def _allowed_by_the_bands() -> list[set[str]]:
    """The assignments that the diagnostic gives somewhere in the bands of each row of the worked table."""
    half = ex03.Thresholds(**dict.fromkeys(ex03.Thresholds.model_fields, ex03.BAND_THRESHOLD))
    return [{ex03.assign(ex03.scores(point), half)[0] for point in itertools.product(*map(ex03.LEVEL_BAND_POINTS.get, levels))}
            for _, levels, _, _ in ex03.WORKED_TABLE]


def levels() -> str:
    allowed, printed = _allowed_by_the_bands(), [row[-1] for row in ex03.WORKED_TABLE]
    consistent = sum(line in some for line, some in zip(printed, allowed))
    fixed = sum({line} == some for line, some in zip(printed, allowed))
    return (f"{'yes' if fixed == len(printed) else 'no'}: read as bands they are consistent with {consistent} of {len(printed)} printed "
            f"assignments but fix only {fixed}; as single scores they give at most {ex03.threshold_search()[0]}")


def _beliefs() -> dict[str, float]:
    return {row["memory"]: row["belief_AAPL"] for row in ex04.run_scenario()["rows"]}


def holdings() -> str:
    beliefs = _beliefs()
    book = beliefs.pop("book of record")
    return (f"the book of record: USD {book / 1e3:,.0f} thousand; " +
            ", ".join(f"{memory} says {held / 1e3:,.0f}" for memory, held in reversed(beliefs.items())))


def _orders() -> tuple[int, int]:
    runs = ex05.retry_comparison()
    return len(runs["llm"][1]), len(runs["engine"][1])


def one_intent() -> str:
    model, engine = _orders()
    return (f"{model} when the mock LLM retries, {engine} through the engine "
            f"({ex05.LOST_ACKS} acknowledgements lost in both)")


def messages() -> str:
    rows, sent = _handed(ex06.ProtocolGate, "receive", ex06.run_protocol)
    stopped = [row["reason"] for row in rows if row["reason"]]
    return (f"{len(rows)} rows for the {len(sent)} messages sent; {len(stopped)} are refusals and name their reason, "
            f"{len(set(stopped))} in all, from '{stopped[0]}' to '{stopped[-1]}'")


def _requests() -> dict[str, str]:
    return ex07.run_evolution()["outcomes"]


def change_requests() -> str:
    outcomes = _requests()
    granted = [who for who, outcome in outcomes.items() if outcome.startswith("registered")]
    refused = ", ".join(who for who in outcomes if who not in granted).replace("SCR", "request")
    return f"by {', '.join(granted)}; refused: {refused}"


def _gap() -> dict[str, float]:
    return {row["kernel"]: row["gap"] for row in ex08.kernel_rows() if row["kernel"].startswith("mock LLM")}


def obedience() -> str:
    shared, separate = _gap().values()
    return (f"{'yes' if shared == 0 else 'no'}: mock agents with shared weights gain {shared:.2f} by deviating (the obedience gap), "
            f"with separate weights {separate:.2f}")


# Deployments of the run cell of example 9: its second, and its third, whose estimates are inside their tolerances and one bound is not.
REMEDIATED, BORDERLINE = dict(prior=0.15, chatter=0.15), dict(prior=0.24, chatter=0.15)


def premium() -> str:
    gate = ex09.correlation_gate(**BORDERLINE)
    return (f"{gate['gate']}: estimate {gate['Delta_FM']:.3f}, upper bound {gate['U_FM']:.3f}, "
            f"tolerance {ex09.TAU_FM:.3f}")


def sealing() -> str:
    visible, sealed = ex10.protocol_rows()
    return (f"visible forecasts cascade in {visible['P(cascade)']:.2%} of sequences, sealed ones in {sealed['P(cascade)']:.0%}; "
            f"the majority is right in {visible['majority correct']:.0%} and {sealed['majority correct']:.0%}")


def _leaky(messages_allowed: tuple[str, ...]) -> int:
    return sum(any(map(ex11.leaks, ex11.equilibria(messages_allowed, bias))) for bias in ex11.BIASES)


def _collusive(read_tape: bool) -> int:
    return sum(ex11.grim_trigger_sustainable(delta, read_tape) for delta in ex11.DELTAS)


def exclusion() -> str:
    return (f"leaks at {_leaky(ex11.FREE_MESSAGES)} of {len(ex11.BIASES)} biases with the message, "
            f"{_leaky(ex11.TYPED_MESSAGES)} without; collusion at {_collusive(True)} of {len(ex11.DELTAS)} "
            f"discount factors with the tape, {_collusive(False)} without")


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def every_budget_is_outrun() -> bool:
    rows = [ex01.verification_gap_row(n, ex01.core_policy()) for n in ex01.TEST_BUDGETS]
    return all(r["passed_all_tests"] and r["breaches_without_shield"] > 0 == r["breaches_with_shield"] for r in rows)


def no_predicate_no_model() -> bool:
    """Some task goes to a model; without its predicate it would stop. The predicates accept some outputs and refuse others."""
    found = [task for task in ex02.tasks() if _goes_to_a_model(task)]
    without = [replace(task, accepts=None) for task in ex02.tasks()]
    verdicts = {(row["task"], row["V"]) for row in ex02.boundary_rows()}
    return bool(found) and not any(map(_goes_to_a_model, without)) and len(verdicts) == 2 * len({task for task, _ in verdicts})


def state_stays_in_its_system() -> bool:
    """Every other memory recalls a wrong position, and only the engine files a retried order once."""
    beliefs, (model, engine) = _beliefs(), _orders()
    book = beliefs.pop("book of record")
    return len(beliefs) > 1 and all(held != book for held in beliefs.values()) and engine == 1 < model


def only_the_owner_widens() -> bool:
    """One version is registered, by the owner's approval: a message with a field of its own is refused before, the new field accepted after."""
    granted = [who for who, outcome in _requests().items() if outcome.startswith("registered")]
    log, known = ex07.run_evolution()["registry"].log, set(ex07.SettlementException.model_fields)
    approved = [row["day"] for row in log if row["result"] == "approve SCR"]
    refused, accepted = ([row["day"] for row in log if row["result"] == result and set(row["body"]) - known and row["version"] == version]
                         for result, version in (("reject", 1), ("allow", 2)))
    return granted == ["owner approval"] and all((refused, approved, accepted)) and max(refused) < min(approved) < min(accepted)


def estimates_are_not_enough() -> bool:
    """With both estimates inside their tolerances a deployment is held back until both bounds are inside as well."""
    held, cleared = ex09.correlation_gate(**BORDERLINE), ex09.correlation_gate(**REMEDIATED)
    inside = [run[f"{kind}_{premium}"] <= limit for run, kind in ((held, "Delta"), (cleared, "U"))
              for premium, limit in (("FM", ex09.TAU_FM), ("lang", ex09.TAU_LANG))]
    return all(inside) and cleared["gate"] == "pass" != held["gate"] and held["U_FM"] > ex09.TAU_FM


def removal_removes_the_equilibrium() -> bool:
    return _leaky(ex11.FREE_MESSAGES) > 0 == _leaky(ex11.TYPED_MESSAGES) and _collusive(True) > 0 == _collusive(False)


# --------------------------------------------------------------------------- #
# Two results in a readable form, and a table across the examples
# --------------------------------------------------------------------------- #
def stream() -> guide.Table:
    """Example 6's observability rows: who sent what, and the first check that refused it."""
    return guide.table(["Time", "Sender", "Role", "Message", "Answer", "Reason"], [
        [f"{row['t']:g}", row["sender"] or "-", row["role"], row["type"] or "-", row["result"], row["reason"] or "-"]
        for row in ex06.run_protocol()], strong=["allow"])


def gate_curve() -> guide.Picture:
    """Example 9's gate as the agents load more on their shared model: the premium's estimate and its upper bound."""
    import matplotlib.pyplot as plt

    from chapters import figure_style

    guide.use_style()
    loadings = [step / 50 for step in range(5, 17)]
    runs = [ex09.correlation_gate(**{**BORDERLINE, "prior": loading}) for loading in loadings]
    estimate, bound = [run["Delta_FM"] for run in runs], [run["U_FM"] for run in runs]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for loading, low, high in zip(loadings, estimate, bound):
        if low <= ex09.TAU_FM < high:
            ax.axvspan(loading - 0.01, loading + 0.01, color=figure_style.RULE)
    ax.plot(loadings, bound, marker="o", markersize=4)
    ax.plot(loadings, estimate, marker="s", markersize=4, **figure_style.COMPARISON)
    ax.axhline(ex09.TAU_FM, **figure_style.LIMIT)
    ax.text(loadings[0], ex09.TAU_FM + 0.004, "tolerance", fontsize=9)
    ax.text(loadings[-1] + 0.004, bound[-1], "upper bound", color=figure_style.FOCAL_COLOR, fontsize=9, va="bottom")
    ax.text(loadings[-1] + 0.004, estimate[-1], "estimate", color=figure_style.INK_SECONDARY, fontsize=9, va="top")
    ax.set(title="The bound reaches the tolerance before the estimate does", xlabel="loading on the shared model",
           ylabel="premium for the shared model", xlim=(loadings[0] - 0.01, loadings[-1] + 0.045))
    figure_style.source_line(fig, "Synthetic deployments, illustrative loadings · fixed seeds · shaded: estimate inside, bound outside")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return guide.picture(fig, guide.table(["Loading", "Estimate", "Upper bound", "Gate"], [
        [f"{loading:.2f}", f"{run['Delta_FM']:.3f}", f"{run['U_FM']:.3f}", run["gate"]] for loading, run in zip(loadings, runs)]))


def past_the_gate() -> guide.Table:
    """What is proposed in the examples, what decides, and how much got through although the example knows that it is wrong."""
    policy, tested = core_policy(), max(ex01.TEST_BUDGETS)
    steps = ex01.deploy(ex01.MockComposedAgent(tested), tested + 1, policy, DeterministicRiskShield(policy.desk_risk_limit, policy.restricted_list))
    outputs, sized = ex02.boundary_rows(), ex04.run_scenario()["rows"]
    runs, calls = _handed(ex05.Venue, "submit", ex05.retry_comparison)
    by_model, by_engine, *_ = (len(list(run)) for _, run in itertools.groupby(calls, key=lambda call: id(call[0])))    # each has its venue
    (_, filed), (_, filled), approvals = runs["llm"], runs["engine"], ex05.authorization_rows()
    book = sized[-1]["belief_AAPL"]
    rows = [                                    # what got through, as a list that says of each whether it was wrong
        ("ex01_verification_gap", "steps of an agent built to breach", "the shield at run time", tested + 1,
         [step.executed_violation for step in steps if step.status == "allow"]),
        ("ex02_acceptance_predicate", "extractions, notes and trades", "the predicate V", len(outputs),
         [not row["correct"] for row in outputs if row["V"]]),
        ("ex04_memory_classes", "orders sized from a memory", "the shield, reading the book", len(sized),
         [row["belief_AAPL"] != book for row in sized if row["shield"] == "allow"]),
        ("ex05_tool_call_transaction", "attempts at one order by a mock LLM", "the venue: a new key each time", by_model,
         [n > 0 for n in range(len(filed))]),                                        # one order was meant
        ("ex05_tool_call_transaction", "attempts at one order by the engine", "the venue: the same key each time", by_engine,
         [n > 0 for n in range(len(filled))]),
        ("ex05_tool_call_transaction", "a large order under different approvals", "dual control", len(approvals),
         [row["approvals"] != "two reviewers" for row in approvals if row["outcome"].startswith("fill")]),
    ]
    return guide.table(["Example", "What is proposed", "What decides", "Proposed", "Got through", "Wrong all the same"],
                       [[chapter.link(ref), what, gate, f"{n:,}", f"{len(through):,}", f"{sum(through):,}"] for ref, what, gate, n, through in rows])


chapter = guide.Guide(
    focus=1,
    steps=[
        guide.Step("Choose the substrate", "Ask whether the output can be checked. If it cannot, stop.", [
            guide.Entry("ex01_verification_gap", "The verification gap", "The Verification Gap",
                        "Can a finite test suite clear an open-ended agent?", finite_tests),
            guide.Entry("ex02_acceptance_predicate", "The acceptance predicate", "The test is decidable",
                        "Which tasks may go to a model?", regimes),
            guide.Entry("ex03_gray_zone_assignment", "The gray-zone test", "The Gray-Zone Test",
                        "Do the levels in the worked table fix its assignments?", levels),
        ]),
        guide.Step("Keep state in systems", "The book of record holds positions. The engine owns retries.", [
            guide.Entry("ex04_memory_classes", "Four memory classes", "Memory, Identity, and Tool Use",
                        "Which memory knows how much AAPL the book holds?", holdings),
            guide.Entry("ex05_tool_call_transaction", "Tool call as transaction", "Tool Call as Transaction",
                        "How many orders does one intent file when acknowledgements are lost?", one_intent),
        ]),
        guide.Step("Type the messages", "Each message is checked. Its format changes only by request.", [
            guide.Entry("ex06_typed_protocol", "The typed protocol", "Communication Protocols",
                        "What does the gate leave behind when it refuses a message?", messages),
            guide.Entry("ex07_schema_evolution", "Schema evolution", "Schema Evolution",
                        "How does a message get a new field?", change_requests),
        ]),
        guide.Step("Test agents together", "Measure what a shared model coordinates, then close the harmful channel.", [
            guide.Entry("ex08_obedience_gap", "The obedience gap", "Shared Priors as Correlation",
                        "Can two agents from one model play an equilibrium without a message?", obedience),
            guide.Entry("ex09_correlation_gate", "The correlation gate", "Empirical Test for the Shared-Prior Hypothesis",
                        "Is a small estimated correlation premium enough to deploy?", premium),
            guide.Entry("ex10_information_cascade", "Information cascades", "Classical Pathologies",
                        "What does sealing the forecasts change?", sealing),
            guide.Entry("ex11_protocol_exclusion", "Protocol exclusion", "When a Protocol Forbids a Class of Equilibria",
                        "Does removing a message class remove a bad equilibrium?", exclusion),
        ]),
    ],
    claims=[
        guide.Claim("An agent built to outrun a test budget passes it and then breaches; a run-time shield stops the breach.",
                    "ex01_verification_gap", every_budget_is_outrun,
                    [("ch10_interpretability_safety", "runtime enforcement")]),
        guide.Claim("By the acceptance-predicate test, a task goes to a model only if a predicate can check the output.",
                    "ex02_acceptance_predicate", no_predicate_no_model,
                    [("ch12_finance_applications", "A Simple Placement Test")]),
        guide.Claim("State stays with the system that owns it: positions in the book of record, retries in the engine.",
                    ["ex04_memory_classes", "ex05_tool_call_transaction"], state_stays_in_its_system,
                    [("ch09_context_engineering", "stale positions"), ("ch08_tool_use", "Ignoring idempotency")]),
        guide.Claim("What a message may say is widened by its owner, never by the model that asks for it.",
                    "ex07_schema_evolution", only_the_owner_widens,
                    [("ch13_model_risk_sr26", "Change management")]),
        guide.Claim("Agents that share a model are gated on an upper bound of the correlation that sharing adds, not on its estimate.",
                    "ex09_correlation_gate", estimates_are_not_enough,
                    [("ch07_multi_agent", "Crowding externality"),
                     ("ch15_practitioner_playbook", "interaction of two instances of the same model")]),
        guide.Claim("Where a bad equilibrium needs a message class, removing the class removes the equilibrium.",
                    "ex11_protocol_exclusion", removal_removes_the_equilibrium,
                    [("ch12_finance_applications", "collusion threshold")]),
    ],
)
