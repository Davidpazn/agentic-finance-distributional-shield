"""Chapter 7 on one page: the steps of its argument, the question each example answers, and the claims it supports.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`),
and the tables inside and across the examples from `two_readings` and `six_questions`. Every result and every check
calls the example it belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable

from agentic_spine import ProposedAction, make_base_portfolio
from chapters import guide

from . import ex01_control_topologies as ex01
from . import ex02_event_sourced_handoffs as ex02
from . import ex03_zero_trust_authorization as ex03
from . import ex04_trading_desk_separation as ex04
from . import ex05_hierarchical_coordination as ex05
from . import ex06_tradingagents_debate as ex06
from . import ex07_mean_field_crowding as ex07
from . import ex08_cascade_stress_test as ex08

DESIGNS = ("disjoint", "overlapping")


def _count(statuses: Iterable[str]) -> str:
    return ", ".join(f"{n} {status}" for status, n in Counter(statuses).items())


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def _topologies(missing: tuple[str, ...] = ()) -> list[dict]:
    """Each design over every order of its agents, beside the cases the shield commits; `missing` agents never answer."""
    agents = {name: agent for name, agent in ex01.make_agents().items() if name not in missing}
    return ex01.summarize(ex01.run_topologies(agents), ex01.shield_committed())


def wiring() -> str:
    rows = _topologies()
    weak = [row for row in rows if row["matching"] < row["orderings"]]
    return (f"{len(rows) - len(weak)} of {len(rows)} designs commit what the shield commits; "
            + "; ".join("{}: in {} of {} orders up to {} cases, not {}".format(
                row["topology"], row["orderings"] - row["matching"], row["orderings"], *reversed(row["committed"]))
                for row in weak)
            + f"; selected (extension): {ex01.select_minimum_autonomy(rows)}")


def event_log() -> str:
    replayed, _, path, _, edited = ex02.checks(ex02.run_desk().log).values()
    return (f"the last fill leads back to {', '.join(path.split(' -> ')[-2::-1])}; risk decisions whose state replays: "
            f"{replayed}; an edited fill is " + ("missed" if edited is None else f"found at row {edited}"))


def authorization() -> str:
    access = {name: decision.status for name, decision in ex03.run_scenarios()}
    return (f"the same order by the same agent: {access['trader buys AAPL']} for a trader, "
            f"{access['agent trades for a read-only user']} for a read-only user, "
            f"{access['token used after revocation']} once the token is revoked")


def _harmful() -> dict[str, list[str]]:
    """For each design, the single faults under which an inadmissible trade is executed."""
    matrix = ex04.fault_matrix()
    return {design: [row["fault"] for row in matrix if row[design]["inadmissible"]] for design in DESIGNS}


def single_faults() -> str:
    faults = [fault for fault in ex04.FAULTS if fault != "none"]
    disjoint, overlapping = (len(found) for found in _harmful().values())
    return (f"of {len(faults)} single faults, those that execute an inadmissible trade: {disjoint} with disjoint guards, "
            f"{overlapping} with overlapping guards, by construction")


def _target() -> tuple[dict[str, float], list[ex05.FillReport]]:
    """The breach of K_t under its two readings, and the shield's answer to each order of the first."""
    inputs = ex05.desk_inputs()
    u = ex05.targets(inputs)
    breach = {name: ex05.violation(inputs["q_prev"] + u[key], inputs) for name, key in (
        ("positions", "u_position_reading"), ("trades", "u_trade_on_position_box"))}
    return breach, ex05.execute(make_base_portfolio().symbols, u["u_position_reading"])


def hierarchy() -> str:
    breach, orders = _target()
    return ("breach of K_t: "
            + ", ".join(f"${dollars:,.0f} projecting {name} onto it" for name, dollars in breach.items())
            + f"; orders through the shield: {_count(order.status for order in orders)}")


def _overruled() -> list[tuple[str, ex06.MultiAgentDecision]]:
    """The committees that agree on a trade which is then not allowed."""
    return [(symbol, d) for symbol, d in ex06.run_committee()[0].items() if d.consensus_status == "allow" != d.final_status]


def analysts() -> str:
    symbol, agreed = _overruled()[0]
    silent = next(d for d in ex06.run_committee()[0].values() if "missing" in d.final_reason)
    return (f"a proposal, not a trade: for {symbol}, the committee's {agreed.consensus_status} becomes {agreed.final_status} "
            f"at the shield; with a channel missing, {silent.final_status} without a proposal")


def crowding() -> str:
    rows = ex07.crowding_table()
    return "reward per agent, by adoption share (extension): " + ", ".join(
        f"{row['profit']:.4f} at {row['psi']:.0%}" for row in (rows[0], rows[len(rows) // 2], rows[-1]))


def cascade() -> str:
    rows = ex08.stress_matrix()
    return (f"one sale through the shield: {ex08.individual_sale_verdict()}; amplification of a price shock by policy "
            "correlation (extension): " + ", ".join(f"{min(row['spread']):.1f} to {max(row['spread']):.1f} at {row['rho']:g}"
                                                    for row in (rows[0], rows[-1])))


# --------------------------------------------------------------------------- #
# A table inside the chapter, and one across it
# --------------------------------------------------------------------------- #
def two_readings() -> guide.Table:
    """The same target projected onto K_t in two ways: the trades, the positions after them and the gross budget."""
    inputs = ex05.desk_inputs()
    u, held, budget = ex05.targets(inputs), inputs["q_prev"], float(inputs["budget"])
    return guide.table(
        ["Projected onto K_t", "Sum of trades", "Sum of positions after", "Gross budget in K_t", "Largest breach of K_t"],
        [[name, *(f"{dollars:,.0f}" for dollars in (u[key].sum(), (held + u[key]).sum(), budget,
                                                    ex05.violation(held + u[key], inputs)))]
         for name, key in (("the positions after the trade", "u_position_reading"),
                           ("the trade itself", "u_trade_on_position_box"))])


def six_questions() -> guide.Table:
    """The chapter's six questions to any framework, each with what the examples answer when they run."""
    weak = next(row for row in _topologies() if row["matching"] < row["orderings"])
    bus = ex02.run_desk()
    replayed, _, path, _, edited = ex02.checks(bus.log).values()
    (first, publisher), *_, (smuggled, _) = ex02.scenario_messages()
    bus.publish(first, publisher)                                   # the first signal, a second time
    untyped, repeated = (row["payload"]["text"].split(": ")[-1] for row in bus.log if row["sender"] == "bus")
    extra, = set(smuggled["payload"]) - set(ProposedAction.model_fields)
    access = dict(ex03.run_scenarios())
    faults = {row["fault"]: row["overlapping"] for row in ex04.fault_matrix()}
    decisions, _ = ex06.run_committee()
    stuck, silent = (next(d for d in decisions.values() if word in d.final_reason) for word in ("rounds", "missing"))
    writers = ex04.StateBus.WRITERS
    rows = [
        ("Control: who decomposes the task and who may override whom?", (1, 4),
         f"fixed stages, a supervisor or a shared board; {weak['topology']}: the executor overrides the shield by not "
         f"waiting, in {weak['orderings'] - weak['matching']} of {weak['orderings']} orders; only {writers['K']} sets K_t, and "
         f"{len(faults['alpha writes K_t']['denied'])} attempts by alpha are refused"),
        ("State: where does durable memory live and who may mutate it?", (2, 4),
         f"in the log: {replayed} risk decisions replay from it; on the desk, one writer per key (extension): "
         + ", ".join(f"{key} by {agent}" for key, agent in writers.items())),
        ("Messages: typed, minimal, rate-limited, replay-safe?", (2, 6),
         f"a proposal with the extra field {extra}: {untyped}; the first signal sent again (extension): {repeated}; "
         f"{stuck.final_reason}: {stuck.final_status}; no example limits a rate"),
        ("Tools: which identity invokes each tool and under what permission?", (3,), "; ".join(
            f"{name}: {access[name].status}, {access[name].reason}" for name in (
                "trader buys AAPL", "agent trades for a read-only user", "analyst reads another book"))),
        ("Audit: can the causal path from observation to action be reconstructed?", (2,),
         f"{path.replace(' -> ', ', ')}; an edited fill shows at row {edited}"),
        ("Fallback: what happens when the model, tool or context fails?", (3, 4, 6),
         f"position service times out: {access['position service times out'].status}; risk agent crashes: "
         f"{len(faults['risk agent crashes']['executed'])} trades; {silent.final_reason}: {silent.final_status}"),
    ]
    return guide.table(["Question", "What the examples answer", "Examples"],
                       [[question, answer, [guide.Link(entry.label, entry.link) for entry in chapter.entries
                                            if int(entry.label) in shown]] for question, shown, answer in rows])


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def silence_is_not_consent() -> bool:
    """With every agent, and with the risk agent missing: only the executor that does not wait goes past the shield."""
    complete, silent = _topologies(), _topologies(missing=("risk",))
    return ([row["topology"] for row in complete if row["matching"] < row["orderings"]] == ["mesh, fail-open"]
            == [row["topology"] for row in silent if row["committed"][1] > 0])


def the_log_is_enough() -> bool:
    """Typed: the field that fits no schema never enters. Bound: three books, three states. Chained: an edit shows."""
    log = ex02.run_desk().log
    replayed, bound, path, intact, edited = ex02.checks(log).values()
    states = [row["payload"]["state_hash"] for row in log if row["topic"] == "risk_decision"]
    smuggled, _ = ex02.scenario_messages()[-1]
    return (path.split(" -> ") == ["observation", "proposal", "risk_decision", "execution"]
            and [row["topic"] for row in log if row["trace_id"] == smuggled["trace_id"]] == ["escalation"]
            and len(set(states)) == len(states) > 1 and intact and edited is not None
            and all(len(set(share.split("/"))) == 1 for share in (replayed, bound)))


def each_call_is_judged() -> bool:
    """One order, and what turns its answer: the user, who holds the token, a revocation, a check that cannot finish."""
    access = {name: decision.status for name, decision in ex03.run_scenarios()}
    refused = ("agent trades for a read-only user", "token presented by another agent", "token used after revocation",
               "position service times out")
    return access["trader buys AAPL"] == "allow" and all(access[name] == "reject" for name in refused)


def overlap_contains_a_fault() -> bool:
    harmful = _harmful()
    crashes, open_ = ([fault for fault in ex04.FAULTS if word in fault] for word in ("crashes", "fails open"))
    return (bool(crashes) and not set(crashes) & set(harmful["disjoint"]) and bool(open_)
            and set(open_) <= set(harmful["disjoint"]) and not harmful["overlapping"])


def agreement_is_a_proposal() -> bool:
    """A target inside K_t with an order that is not filled; a committee that agrees on what the shield does not allow."""
    breach, orders = _target()
    overruled = _overruled()
    return (breach["positions"] < 1.0 and {order.status == "allow" for order in orders} == {True, False}
            and all((order.status == "allow") == (order.u_realized != 0.0) for order in orders)
            and bool(overruled) and all(d.final_status == d.shield_status for _, d in overruled))


def the_population_needs_its_own_test() -> bool:
    """A reward that falls with every step of adoption; a sale that passes, and a feedback that runs away for all seeds."""
    profits = [row["profit"] for row in ex07.crowding_table()]
    dispersed, *_, correlated = ex08.stress_matrix()
    return (all(after < before for before, after in zip(profits, profits[1:]))
            and ex08.individual_sale_verdict() == "allow" and dispersed["gain"] < 1.0 < correlated["gain"]
            and 2 * dispersed["spread"][1] < correlated["spread"][0])


chapter = guide.Guide(
    focus=1,
    steps=[
        guide.Step("Several agents, one verdict", "More agents add messages and identities. They add no authority.", [
            guide.Entry("ex01_control_topologies", "Control topologies", "Table (Control topologies)",
                        "Does the way agents are wired change what is executed?", wiring),
            guide.Entry("ex02_event_sourced_handoffs", "Event-sourced handoffs",
                        "Event-Driven Architectures and Message Streaming",
                        "Can the log alone show why an order was filled?", event_log),
            guide.Entry("ex03_zero_trust_authorization", "Zero-trust authorization",
                        "Security, Authorization, and Access Control",
                        "Who may call what, for whom, right now?", authorization),
        ]),
        guide.Step("A trading desk of agents", "Who sets a limit, who turns a target into orders, who may agree.", [
            guide.Entry("ex04_trading_desk_separation", "Separation of roles", "Principle (Separation of concerns)",
                        "Does separating the roles survive a single fault?", single_faults),
            guide.Entry("ex05_hierarchical_coordination", "From target to orders", "Hierarchical Coordination",
                        "How does a portfolio target become admissible orders?", hierarchy),
            guide.Entry("ex06_tradingagents_debate", "The analysts' debate", "The TradingAgents Pattern",
                        "What may a committee of analysts decide?", analysts),
        ]),
        guide.Step("Many agents in one market", "Each trade passes alone; the risk lies between them.", [
            guide.Entry("ex07_mean_field_crowding", "Crowding", "Proposition (Crowding externality)",
                        "What does an agent earn when others trade the same way?", crowding),
            guide.Entry("ex08_cascade_stress_test", "The cascade", "Principle (Systemic stress testing)",
                        "Can trades that each pass alone fail together?", cascade),
        ]),
    ],
    claims=[
        guide.Claim("A design is safe when its executor waits for every required check; silence is not consent.",
                    "ex01_control_topologies", silence_is_not_consent,
                    [("ch09_context_engineering", "Protocol Rule (Missing hard fields fail closed)")]),
        guide.Claim("An action can be explained later if its messages are typed, chained and bound to the state they "
                    "judged.",
                    "ex02_event_sourced_handoffs", the_log_is_enough, [("ch13_model_risk_sr26", "Agent Audit Trail")]),
        guide.Claim("Permission belongs to a call, not to an agent, and it is checked outside the agent.",
                    "ex03_zero_trust_authorization", each_call_is_judged,
                    [("ch08_tool_use", "Permission Systems and Access Control")]),
        guide.Claim("In this companion's runs, separate roles contain a crash, and a guard that fails open needs a second "
                    "guard on the same limit.",
                    "ex04_trading_desk_separation", overlap_contains_a_fault,
                    [("ch12_finance_applications", "Design Principle (Dual-control separation)")]),
        guide.Claim("A projected target and a committee's agreement are still proposals; each order goes through the "
                    "shield.",
                    ["ex05_hierarchical_coordination", "ex06_tradingagents_debate"], agreement_is_a_proposal,
                    [("ch14_limitations", "only a compiled ProposedAction reaches the shield")]),
        guide.Claim("Agents that trade alike earn less each, and sales that pass alone can cascade, so the population needs "
                    "its own test.",
                    ["ex07_mean_field_crowding", "ex08_cascade_stress_test"], the_population_needs_its_own_test,
                    [("ch11_benchmarks_deployment", "Stress-Test Matrix"),
                     ("ch12_finance_applications", "A Population of LLM Execution Agents")]),
    ],
)
