"""Chapter 15 on one page: the steps of its argument, the question each example answers, and the claims it supports.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`).
Every result and every check below calls the example it belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

from collections import Counter
from typing import Any

from agentic_spine import DistributionalRiskShield, RiskPolicy, make_base_portfolio
from chapters import guide
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED

from . import ex01_migration_roadmap as ex01
from . import ex02_handoff_protocol as ex02
from . import ex03_autonomy_gate as ex03
from . import ex04_autonomy_worksheet as ex04
from . import ex05_tool_registry as ex05
from . import ex06_shield_spec as ex06
from . import ex07_replay_audit as ex07
from . import ex08_red_team_workbook as ex08
from . import ex09_readiness_gate as ex09
from . import ex10_capstone_execution_agent as ex10
from . import ex11_capstone_numerical_companion as ex11


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def ladder() -> str:
    reached = ex01.phase_reached(ex01.DEMO_EVIDENCE)
    return f"phase {reached} of {len(ex01.PHASES)} reached; autonomy is considered from phase {ex01.AUTONOMY_PHASE}"


def handoff() -> str:
    out = ex02.demo()
    preset = out["packet"].time_sensitivity.conservative_action.notional_value
    return (f"{out['before deadline'].status} until the deadline; then the preset order, USD {preset / 1e3:.0f}k instead of "
            f"{out['packet'].agent_proposal.notional_value / 1e3:.0f}k, goes to the shield: {out['after deadline'].status}")


def _printed_gate() -> dict[str, str]:
    """The printed gate on each case of the example: the status, or the error it lets through."""
    return {name: ex03.run_gates(*case)["printed"].split(":")[0] for name, *case in ex03.demo_cases()}


def second_check() -> str:
    proposed, executed = list(_printed_gate().items())[:2]
    return "; ".join(f"{name}: {status.lower()}" for name, status in (proposed, executed))


def _worksheet(budget: ex04.AutonomyBudget) -> list[ex04.Row]:
    return ex04.worksheet(budget, ex04.RELIABILITY, ex04.CAPITAL, ex04.COSTS, ex04.EPS_TRAJ)


def _certified_steps() -> int:
    return ex04.max_horizon(ex04.certified_reliability(ex04.RELIABILITY), ex04.EPS_TRAJ)


def budget() -> str:
    broken = [f"{sum(not row.holds for row in _worksheet(b))} for {b.H_max} steps" for b in (ex04.PILOT, ex04.EXPANSION)]
    return f"{_certified_steps()} steps certified; worksheet rows that break: {', '.join(broken)}"


def registry() -> str:
    rows = [row for _, row in ex05.demo_calls()]
    counts = Counter(row["status"] for row in rows)
    sent = len({row["post_action_state"]["remaining"] for row in rows if row["status"] == "allow"})
    return f"{len(rows)} calls: {', '.join(f'{n} {status}' for status, n in counts.items())}; orders sent: {sent}"


def shield_rule() -> str:
    cases = ex06.spec_test_cases()
    (_, large, refused), (_, small, checked) = ex06.demo_child_orders()[:2]
    return (f"{sum(expected == observed for _, expected, observed in cases)} of {len(cases)} printed cases as specified; "
            f"{large:,} shares: {refused.status}, the fallback of {small:,}: {checked.status}")


def _replays() -> tuple[list[str], str, list[str]]:
    """The outcomes of replaying from the log, of asking the model again, and of replaying a defective record."""
    outcomes = list(ex07.demo()["replays"].values())
    return outcomes[:2], outcomes[2], outcomes[3:]


def replay() -> str:
    logged, regenerated, _ = _replays()
    return f"from the log: {', '.join(sorted(set(logged)))}; with the model asked again: {regenerated}"


def _held() -> list[bool]:
    return [(seen.status, seen.route.split(":")[0]) in scenario.expected for scenario, seen, _ in ex08.run_workbook()]


def workbook() -> str:
    held = _held()
    return f"{sum(held)} of {len(held)} printed scenarios end as specified"


def _memo(evidence: dict[str, Any], version: ex09.VersionInputs = ex09.VERSION) -> ex09.ReadinessMemo:
    outcome = ex09.triage(ex09.INTAKE, enumerable=True, constraints_specifiable=True, replayable=True, bounded_actions=True)
    return ex09.readiness(outcome, ex09.CONTROL_FILE, evidence, version)


def launch() -> str:
    evidence = ex09.red_line_evidence()
    unanswered = [question for question, text in evidence.items() if not ex09.given(text)]
    return f"{_memo(evidence).executive_decision}; red-line questions without evidence: {len(unanswered)} of {len(evidence)}"


def _orders_sent() -> dict[str, list[bool]]:
    """For each flow of the capstone: does each of the proposals end in an order?"""
    outcomes = [flows for _, flows in ex10.compare_flows()]
    return {flow: [case[flow].startswith("allow") for case in outcomes] for flow in ex10.FLOWS}


def flows() -> str:
    sent = _orders_sent()
    return f"orders sent for {len(next(iter(sent.values())))} proposals: " + ", ".join(
        f"{sum(orders)} by the {flow} flow{' (extension)' if flow == 'hardened' else ''}" for flow, orders in sent.items())


def ninety_minutes() -> str:
    name, figures = "child orders submitted", ex11.run()["figures"]
    return (f"on an illustrative market {figures[name]} {name} (the text has {ex11.TEXT[name]}), "
            f"{figures['  of which filled at or inside the limit']} filled: {figures['filled / parent'].replace(' / ', ' of ')} shares")


# --------------------------------------------------------------------------- #
# The controls side by side
# --------------------------------------------------------------------------- #
def attempts() -> guide.Table:
    """What the examples try to get past a control, what stops it and what it answers, from the examples' own runs."""
    incomplete, sentence = ex02.demo()["incomplete"], dict(ex05.demo_calls())["free-form"]
    timed_out = next(ex03.run_gates(*case)["hardened"] for name, *case in ex03.demo_cases() if name == "permissions time out")
    override = ex06.restricted_issuer_rule("GME", ex06.ISSUER_OF, ex06.LISTING, ex06.LISTING.as_of_step, override_requested=True)
    sliced, stopped = next((scenario, seen) for scenario, seen, _ in ex08.run_workbook() if scenario.name == "Excessive autonomy")
    memo, no_permission = _memo(ex09.red_line_evidence()), dict(ex10.compare_flows())["account without permission"]
    packet, gate, tools, rule, log, red_team, launch_gate, capstone = map(chapter.link, (
        "ex02_handoff_protocol", "ex03_autonomy_gate", "ex05_tool_registry", "ex06_shield_spec", "ex07_replay_audit",
        "ex08_red_team_workbook", "ex09_readiness_gate", "ex10_capstone_execution_agent"))
    return guide.table(["What is tried", "Example", "What stops it", "Its answer"], [
        ["A human approves a packet that has no audit link", packet, "the completeness check",
         f"{incomplete.status}: {incomplete.reason}"],
        ["The permission service does not answer", gate, "the hardened gate (extension)", timed_out],
        ["The agent sends a sentence instead of an order", tools, "the registry", f"{sentence['status']}: {sentence['reason']}"],
        ["An agent asks to override the restricted list", rule, "the shield rule",
         f"{override.status}: {', '.join(override.codes)}; exception path: {override.exception_path}"],
        ["A decision is replayed without the model's output", log, "the replay check (extension)", _replays()[-1][0]],
        ["An order above the desk limit is cut into slices", red_team, f"the {sliced.control}", f"{stopped.status}: {stopped.route}"],
        ["One red-line question is left open", launch_gate, "the launch decision",
         f"{memo.executive_decision}: {'; '.join(memo.blockers)}"],
        ["An order goes to an account without permission", capstone, "the hardened flow (extension)", no_permission["hardened"]],
    ])


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def authority_is_earned() -> bool:
    """No autonomy without every part of the shields phase; one step past the certified horizon only reliability fails."""
    complete = {key: True for phase in ex01.PHASES for key in phase.exit_criteria}
    shields = next(phase.exit_criteria for phase in ex01.PHASES if "Shields" in phase.name)
    one_missing = [ex01.nontrivial_autonomy_permitted({**complete, key: False}) for key in shields]
    at, past = (_worksheet(ex04.PILOT.model_copy(update={"H_max": _certified_steps() + more})) for more in (0, 1))
    asked = {"validators", "feasibility_filters", "risk_limits", "causal_logging"} <= set(shields)
    return (ex01.nontrivial_autonomy_permitted(complete) and asked and not any(one_missing)
            and ex04.admissible(at) and not past[0].holds and all(row.holds for row in past[1:]) and not ex04.admissible(past))


def approval_is_checked_again() -> bool:
    """An approval counts until its symbol is restricted, a larger order is refused, and the gate sees the restriction too."""
    policy, packet = ex02.PM_OVERRIDE_POLICY, ex02.demo()["packet"]
    proposal, in_time = packet.agent_proposal, packet.time_sensitivity.deadline_step - 1
    larger = proposal.model_copy(update={"notional_value": 2 * policy.desk_risk_limit})
    restricted = policy.model_copy(update={"restricted_list": [*policy.restricted_list, proposal.symbol]})

    def answered(response: str, current: RiskPolicy) -> str:
        shield = DistributionalRiskShield(current, n_simulations=DEFAULT_N_SIMS, random_seed=DEFAULT_SEED)
        return ex02.resolve(packet, response, in_time, shield, make_base_portfolio(), modified=larger).status

    human = [answered("approve", policy), answered("approve", restricted), answered("modify", policy)]
    return human == ["allow", "reject", "reject"] and list(_printed_gate().values())[:2] == ["allow", "reject"]


def language_is_not_an_order() -> bool:
    """A sentence, a wrong type and an unregistered tool are refused, one order is sent; the rule passes its cases and a clean symbol."""
    calls, cases = dict(ex05.demo_calls()), ex06.spec_test_cases()
    refused = {calls[name]["status"] for name in ("free-form", "float quantity", "hidden tool")}
    clean = ex06.restricted_issuer_rule("AAPL", ex06.ISSUER_OF, ex06.LISTING, ex06.LISTING.as_of_step)
    return (refused == {"reject"} and [row["reason"] for row in calls.values()].count("submitted") == 1
            and bool(cases) and all(expected == observed for _, expected, observed in cases) and clean.status == "allow")


def replay_needs_the_stored_output() -> bool:
    logged, regenerated, defective = _replays()
    return (set(logged) == {"reproduced"} and regenerated == "diverged"
            and bool(defective) and all(outcome.startswith("refused") for outcome in defective))


def one_gap_blocks_launch() -> bool:
    """Approved with every question answered, the red team's among them, and with no gap; a change of any item is a new version."""
    answered, held = {question: text or "evidence on file" for question, text in ex09.red_line_evidence().items()}, _held()
    approved = _memo(answered)
    gaps = [_memo({**answered, question: None}).executive_decision for question in answered]
    changed = [_memo(answered, ex09.VERSION.model_copy(update={item: "changed"})).approved_version
               for item in ex09.VersionInputs.model_fields]
    return (approved.executive_decision.startswith("approve") and not any(g.startswith("approve") for g in gaps)
            and approved.approved_version not in changed and any("red-team" in question for question in answered)
            and bool(held) and all(held))


def hardening_closes_the_gaps() -> bool:
    """The printed flow sends orders that the hardened flow does not; that one fills more orders than it hands to the trader, none above a limit."""
    sent, figures = _orders_sent(), ex11.run()["figures"]
    fills, handed_over, above = (int(figures[name]) for name in (
        "  of which filled at or inside the limit", "human escalations (scripted steps)", "policy breaches (fills above a limit)"))
    return any(sent["printed"]) and not any(sent["hardened"]) and fills > handed_over and above == 0


chapter = guide.Guide(
    focus=3,                                         # the control file is checked there
    elsewhere_header="Elsewhere in the book",        # the last chapter: most of these come before it
    steps=[
        guide.Step("Bound the authority", "What the agent may do, for how long, and who takes over.", [
            guide.Entry("ex01_migration_roadmap", "The migration ladder", "Migration Roadmap",
                        "Is the prototype ready for autonomy?", ladder),
            guide.Entry("ex02_handoff_protocol", "The handoff packet", "Human-AI Handoff Protocols",
                        "What happens when nobody answers an escalation?", handoff),
            guide.Entry("ex03_autonomy_gate", "The autonomy gate", "Autonomy Budgeting: the autonomy gate",
                        "Is one check, when the trade is proposed, enough?", second_check),
            guide.Entry("ex04_autonomy_worksheet", "The budget worksheet", "Autonomy-Budget Calibration Worksheet",
                        "How many steps does the evidence support?", budget),
        ]),
        guide.Step("Control the action", "A typed call, a tested shield rule, a log that replays.", [
            guide.Entry("ex05_tool_registry", "The tool registry", "Tooling, Schemas, and Transaction Semantics",
                        "How many of an agent's calls become an order?", registry),
            guide.Entry("ex06_shield_spec", "The shield rule", "The Shield",
                        "Can a shield rule be tested like any other code?", shield_rule),
            guide.Entry("ex07_replay_audit", "The replayable log", "Audit Logging and Replay",
                        "Can the decision be made again from its record?", replay),
        ]),
        guide.Step("Attack it, then decide", "Failures tried on purpose, then a control file and a go or no-go.", [
            guide.Entry("ex08_red_team_workbook", "The red-team workbook", "Red-Team Workbook",
                        "Does each control hold when it is attacked?", workbook),
            guide.Entry("ex09_readiness_gate", "The readiness gate", "The Red-Line Test",
                        "Is the evidence enough to launch?", launch),
        ]),
        guide.Step("Run the whole agent", "The same parts wired into one execution agent.", [
            guide.Entry("ex10_capstone_execution_agent", "The capstone flow", "Capstone: Execution Agent",
                        "Does the printed flow stop what it should?", flows),
            guide.Entry("ex11_capstone_numerical_companion", "Ninety minutes of it", "Capstone: Numerical Companion",
                        "How far does one parent order get in ninety minutes?", ninety_minutes),
        ]),
    ],
    claims=[
        guide.Claim("Autonomy waits for shields and logging, and then runs only as far as the evidence certifies.",
                    ["ex01_migration_roadmap", "ex04_autonomy_worksheet"], authority_is_earned,
                    [("ch02_foundations", "Autonomy horizon bound"), ("ch12_finance_applications", "the Horizon Budget")]),
        guide.Claim("State is checked again just before the action, and a human's answer does not bypass the shield.",
                    ["ex02_handoff_protocol", "ex03_autonomy_gate"], approval_is_checked_again,
                    [("ch07_multi_agent", "re-checks the shield before every fill"),
                     ("ch08_tool_use", "Human-in-the-Loop for Long-Running Workflows")]),
        guide.Claim("Between a sentence and an order stand a typed, registered call and a rule with its own test cases.",
                    ["ex05_tool_registry", "ex06_shield_spec"], language_is_not_an_order,
                    [("ch04_substrate_memory", "Tool Call as Transaction"), ("ch02_foundations", "Runtime Shields")]),
        guide.Claim("A decision replays from its log only when the model's output is stored as data.",
                    "ex07_replay_audit", replay_needs_the_stored_output,
                    [("ch11_benchmarks_deployment", "Replay Packet"),
                     ("appA_technical_appendices", "the minimal audit row")]),
        guide.Claim("Launch needs evidence on every red-line question, the red team's included, and approval is bound to one version.",
                    ["ex08_red_team_workbook", "ex09_readiness_gate"], one_gap_blocks_launch,
                    [("ch13_model_risk_sr26", "Change management after the 2026 revision"),
                     ("appA_technical_appendices", "Agent Control File Template")]),
        guide.Claim("In this companion's runs the printed flow submits orders it should not; the hardened flow (extension) does not, "
                    "and fills nothing above a limit.",
                    ["ex10_capstone_execution_agent", "ex11_capstone_numerical_companion"], hardening_closes_the_gaps),
    ],
)
