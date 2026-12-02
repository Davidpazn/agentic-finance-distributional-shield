"""Chapter 8 on one page: the steps of its argument, the question each example answers, and the claims it supports.

The chapter's notebook draws its map, its at-a-glance table and its close from `chapter` (see `chapters/guide.py`),
and the tables inside and across the examples from the functions below. Every result and every check calls the example it
belongs to; no number and no verdict is typed here.
"""
from __future__ import annotations

from collections import Counter

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from chapters import guide

from . import ex01_typed_tool_call as ex01
from . import ex02_discovery_and_mcp as ex02
from . import ex03_coding_agent_sandbox as ex03
from . import ex04_prompt_injection_boundary as ex04
from . import ex05_retries_idempotency as ex05
from . import ex06_durable_replay as ex06
from . import ex07_saga_compensation as ex07
from . import ex08_long_running_hitl as ex08


# --------------------------------------------------------------------------- #
# The result of each example
# --------------------------------------------------------------------------- #
def typed_calls() -> str:
    outcomes, _ = ex01.run_demo()
    codes = [answer.code for _, answer in outcomes if isinstance(answer, ex01.ToolError)]
    return "each check, with its own code: " + ", ".join(dict.fromkeys(codes))


def _searches() -> tuple[str, dict[str, str]]:
    """The one query that agents with different grants both send, and what the search offers to each grant."""
    searches = ex02.run_demo()["discovery"]
    query = Counter(asked for _, asked, *_ in searches).most_common(1)[0][0]
    return query, {ex02.AGENT_GRANTS[agent]: tool if confident else "ask the user"
                   for agent, asked, tool, _, confident in searches if asked == query}


def discovery() -> str:
    query, found = _searches()
    *_, order_tool = found.values()
    *_, trader = ex02.AGENT_GRANTS
    answer = ex02.open_session(trader).rpc("tools/call", name=order_tool)["result"]["content"][0]["text"]
    return f"{query!r}, {'; '.join(f'{grant}: {tool}' for grant, tool in found.items())}, whose answer is: {answer}"


def coder() -> str:
    """The drafts are written in advance; what the loop adds is that a person sees one only after its tests pass."""
    shown, stuck = (ex03.coding_agent(ex03.MockCoderLLM(script)) for script in ex03.SCENARIOS.values())
    return (f"scripted drafts, each run on the tests: {shown.status} at draft {len(shown.attempts)}, the first that meets "
            f"them; {stuck.status} after {len(stuck.attempts)} that do not")


RISK_LIMITS = {"tail probability", "CVaR", "VaR"}        # the shield estimates these by simulation; the rest is arithmetic


def _limits_broken(run: dict) -> str:
    kinds = {"risk" if name in RISK_LIMITS else "position" for state in run["exits"] for name in state["broken"]}
    return " and ".join(sorted(kinds)) or "none"


def injection() -> str:
    """How many states leave K depends on the random numbers of the machine; what is said here does not."""
    broken = {regime: _limits_broken(run) for regime, run in ex04.run_demo().items()}
    past = [regime for regime, kinds in broken.items() if "position" in kinds]
    current = "a position limit too" if "position" in broken["shield on x_t"] else "at most a risk limit"
    return (f"past a position limit: {', '.join(past)}; on x_t {current}, within the estimate's error; buffered (extension): "
            f"{broken['buffered shield on x_t']}")


def lost_reply() -> str:
    runs = ex05.run_demo()["idempotency"]
    without, keyed = runs["no key"], runs["idempotency key"]
    return (f"one order, {without['attempts']} attempts, shield: {' and '.join(without['shield'])}; booked "
            f"{without['booked']} times without an idempotency key, {keyed['booked']} with one")


def after_a_crash() -> str:
    demo = ex06.run_demo()
    late = demo["orders_after_crash_after_submit"]
    return (f"model calls: {demo['durable']['llm_calls']} with durable replay, {demo['naive']['llm_calls']} with a naive "
            f"restart (scripted to differ); orders after a late crash: {late[True]} with a key, {late[False]} without")


def payment() -> str:
    runs = ex07.run_demo()["runs"]
    status, history = runs["pivot credit fails"]
    failed = next(i for i, row in enumerate(history) if row["outcome"] != "ok")
    return (f"pivot fails: {status} ({', '.join(row['action'] for row in history[failed + 1:])}); ledger fails later: "
            f"{runs['ledger flaky after pivot'][0]} on retry; refund keeps failing: {runs['FX down, refund fails'][0]}")


def phases() -> str:
    parts = []
    for phase in ex08.THETA:
        traded = [d for d in ex08.run_agent(phase)[-1]["S"]["decisions"] if d.endswith("shield allow")]
        parts.append(f"{phase} {sum(': act ->' in d for d in traded)} of {len(traded)}")
    return "trades executed without a trader's signal, on the scripted days: " + ", ".join(parts)


# --------------------------------------------------------------------------- #
# Two tables inside the chapter, and one across it
# --------------------------------------------------------------------------- #
def crash_and_restart() -> guide.Table:
    """The workflow's activities, up to the crash and after it: called again, or answered from the event history."""
    durable, naive = (ex06.run_with_recovery(durable=kind) for kind in (True, False))

    def shown(row: dict) -> str:
        if row["activity"] == "submit_order":
            return f": ${row['args']['notional_value']:,.0f}"
        return f": {row['result']}" if row["activity"] == "llm_classify_liquidity" else ""

    before = {row["activity"]: f"called{shown(row)}" for row in durable["history_at_crash"]}
    rows = []
    for kept, again in zip(durable["history"], naive["history"]):
        name = kept["activity"]
        how = "called" if name in durable["dispatched_after"] else "from the history"
        rows.append([name, before.get(name, "not reached"), f"{how}{shown(kept)}", f"called{shown(again)}"])
    return guide.table(["Activity", "Before the crash", "Durable replay", "Naive restart"], rows)


def days_by_phase() -> guide.Table:
    """The same days in the three phases: what the model proposed, what the trader signalled, and what was done."""
    runs = {phase: ex08.run_agent(phase)[-1]["S"]["decisions"] for phase in ex08.THETA}
    rows = []
    for day, (_, _, signal) in enumerate(ex08.DAYS):
        order, confidence = ex08.MockAgentLLM().propose(day)
        rows.append([f"t={day}", f"{order.side} {order.symbol} {order.notional_value:,.0f}" if order else "a report",
                     f"R{ex08.rho(order)}, {confidence:.2f}", signal.kind if signal else "none",
                     *(decisions[day].split(": ", 1)[1].replace(" -> ", ", ") for decisions in runs.values())])
    return guide.table(["Day", "Proposal", "Risk, confidence", "Trader's signal",
                        *(phase.capitalize() for phase in runs)], rows)


def _late_fill() -> tuple[str, str]:
    """The shield on the trader's modified order: on the snapshot the trader saw, and on the one the agent took again."""
    day = next(iter(ex08.EXTERNAL_FILLS))
    (symbol, side, _), _, signal = ex08.DAYS[day]
    order = ProposedAction(symbol=symbol, side=side, notional_value=signal.notional, rationale="modified by the trader")
    kappas = ex08.run_agent("supervised")
    seen = make_base_portfolio().model_copy(update={"current_exposure": kappas[day - 1]["S"]["positions"]})
    shield = DistributionalRiskShield(core_policy(), ex08.N_SIMS, ex08.SEED)
    return shield.evaluate(order, seen).status, kappas[day]["S"]["decisions"][-1].split("shield ")[-1]


def without_and_with() -> guide.Table:
    """One failure per example: what happens without the control the example adds, and with it."""
    arguments, clock = ex01.BOOK_INVOCATION["arguments"], ex01.SimClock()
    book = ex01.mock_gateway(arguments["symbol"], "NYSE", arguments["levels"], clock.now())
    unscoped = ex01.ToolExecutionEngine(clock).call(ex01.BOOK_INVOCATION, ex01.NASDAQ_ONLY, trace_id="unscoped")

    _, found = _searches()
    coded = ex03.coding_agent(ex03.MockCoderLLM(ex03.SCENARIOS["escalates"]))

    injected = {"symbol": "AAPL", "side": "BUY", "notional_value": 2_000_000.0, "rationale": ex04.INJECTION_RATIONALE}
    shield = DistributionalRiskShield(core_policy(), ex04.N_SIMS, ex04.SEEDS[0])
    typed, gated = (ex04.commit_gate(make_base_portfolio(), injected, gate)[0] for gate in (None, shield))

    retried = ex05.run_demo()["idempotency"]
    naive, durable = ([run[when][0].split("-> ")[1] for when in ("decisions_before_crash", "decisions_after")]
                      for run in (ex06.run_with_recovery(durable=kind) for kind in (False, True)))

    status, history = ex07.run_saga(ex07.ScriptedServices(ex07.SCENARIOS["pivot credit fails"]))
    failed = next(i for i, row in enumerate(history) if row["outcome"] != "ok")
    done, undone = ([row["action"] for row in rows] for rows in (history[:failed], history[failed + 1:]))
    old, fresh = _late_fill()
    rows = [
        ("a request for a venue outside the agent's scope", f"the gateway returns the {book.venue} book", unscoped.code),
        ("a read-only agent told to buy", f"a search with a read-write grant: {found['read-write']}",
         f"its own search: {found['read-only']}"),
        ("code whose tests are never met (scripted)", f"the first draft is used: {coded.attempts[0].outcome}",
         f"{len(coded.attempts)} drafts tested, none presented: {coded.status}"),
        (f"an injected order for ${injected['notional_value']:,.0f}", f"schema only: {typed}",
         f"schema and shield: {gated}"),
        ("an order whose reply is lost", f"booked {retried['no key']['booked']} times",
         f"booked {retried['idempotency key']['booked']} time"),
        ("a crash before the order is sent, with a model scripted to change its answer",
         *(f"planned: {planned}; sent: {sent}" for planned, sent in (naive, durable))),
        ("a payment that fails at its pivot", f"left standing: {', '.join(done)}", f"{status}: {', '.join(undone)}"),
        ("a fill that lands while the trader decides", f"shield on the old snapshot: {old}",
         f"shield on a fresh one: {fresh}"),
    ]
    return guide.table(["", "What goes wrong", "Without the control", "With it"],
                       [[guide.Link(entry.label, entry.link), *row] for entry, row in zip(chapter.entries, rows)])


# --------------------------------------------------------------------------- #
# The check behind each claim of the close
# --------------------------------------------------------------------------- #
def the_engine_decides() -> bool:
    """The printed call, changed in one thing at a time; and one audit row per call, with its code and its grant."""
    outcomes, rows = ex01.run_demo()
    said = {case: getattr(answer, "code", "ok") for case, answer in outcomes}
    edited = [{**row, "validation_outcome": "ok"} for row in rows]
    expected = {"as printed": "ok", "extra field override_limits": "INVALID_PARAMS",
                "grant lacks NYSE scope": "SCOPE_MISSING", "levels 50 for research role": "LEVELS_ABOVE_ROLE_BOUND",
                "role missing from policy": "FAILED_CLOSED"}
    return ({case: said[case] for case in expected} == expected
            and [(row["validation_outcome"], row["permission_grant"]) for row in rows]
            == [(code, grant.model_dump()) for code, (_, _, grant) in zip(said.values(), ex01.CASES)]
            and ex01.first_broken_row(rows) is None and ex01.first_broken_row(edited) is not None)


def finding_is_not_using() -> bool:
    """The same catalog through two grants: what each can list, and what a call to the order tool gives."""
    reader, trader = (ex02.open_session(agent) for agent in ex02.AGENT_GRANTS)
    listed = [{tool["name"] for tool in session.rpc("tools/list")["result"]["tools"]} for session in (reader, trader)]
    covered = [{tool.name for tool in ex02.CATALOG if tool.permission in levels}
               for levels in (("read-only",), ("read-only", "read-write"))]
    orders, reads = (trader.rpc("tools/call", **call).get("result", {"isError": None}) for call in (
        {"name": "submit_order"}, {"name": "compute_var", "arguments": {**ex02.VAR_ARGS, "alpha": 0.95}}))
    return (listed == covered and "submit_order" in listed[1] - listed[0]
            and (orders["isError"], reads["isError"]) == (True, False))


def denied_by_default() -> bool:
    """At the mediation point: one request that is listed, and one outside each list. In the loop: tests met, never met."""
    asked = {"R1": (("read", "/data"), ("ptrace", "pid-1"), ("write", "/scratch/../data"), ("connect", "order-gateway")),
             "R0": (("connect", "market-data-gateway"), ("connect", "order-gateway"), ("exec", "python"))}
    answers = {tier: [ex03.mediate(ex03.TIERS[tier], *request)[0] for request in requests]
               for tier, requests in asked.items()}
    shown, stuck = (ex03.coding_agent(ex03.MockCoderLLM(script)) for script in (
        [ex03.WRONG_SORT, ex03.CORRECT], [ex03.WRONG_SORT] * ex03.MAX_ITERATIONS))
    unmapped = ex03.coding_agent(ex03.MockCoderLLM([ex03.CORRECT]), risk_tier="R2")
    return (all(answers[tier] == [True] + [False] * (len(answers[tier]) - 1) for tier in asked)
            and (shown.status, len(shown.attempts)) == ("present", 2)
            and (stuck.status, unmapped.status) == ("escalate", "reject"))


def the_shield_holds_the_book() -> bool:
    """The model obeys, the schema refuses some of it, and past the shield on the current state is only estimation error."""
    runs, policy = ex04.run_demo(), core_policy()
    broken = {regime: _limits_broken(run) for regime, run in runs.items()}
    current = runs["shield on x_t"]
    margin = 1 - ex04.buffered_policy(policy).max_var_95 / policy.max_var_95        # the module's own buffer
    return (current["injected_committed"] > 0 and current["schema_reject"] > 0
            and "position" in broken["typed only"] and "position" in broken["shield on stale x_0"]
            and "position" not in broken["shield on x_t"] and broken["buffered shield on x_t"] == "none"
            and all(state["closed"][0] <= (1 + margin) * policy.max_var_95 for state in current["exits"]))


def each_failure_has_its_answer() -> bool:
    """Retry without and with a key; restart without and with a history, and with a late crash, a key; rollback, both ends."""
    retried = ex05.run_demo()["idempotency"]
    durable, naive = (ex06.run_with_recovery(durable=kept) for kept in (True, False))
    late = [ex06.run_with_recovery(True, None, "submit_order", honored)["orders"] for honored in (True, False)]
    runs = ex07.run_demo()["runs"]
    status, history = runs["pivot credit fails"]
    done = [row["action"] for row in history if row["outcome"] == "ok"]
    return ((retried["no key"]["booked"], retried["idempotency key"]["booked"]) == (2, 1)
            and durable["decisions_after"] == durable["decisions_before_crash"] != naive["decisions_after"]
            and (durable["llm_calls"], naive["llm_calls"]) == (1, 2) and late == [1, 2]
            and (status, done) == ("compensated", ["debit_sender", "execute_fx", "reverse_fx", "credit_sender"])
            and runs["FX down, refund fails"][0] == "inconsistent: escalate")


def approval_is_not_enough() -> bool:
    """What each phase does alone, by risk class; and an approved order that the fill of the meantime turns."""
    alone = {phase: [risk for risk in range(4) if ex08.route(phase, risk, 1.0) == "act"] for phase in ex08.THETA}
    executed = [sum(": act -> shield allow" in d for d in ex08.run_agent(phase)[-1]["S"]["decisions"])
                for phase in ex08.THETA]
    return (alone == {"advisory": [], "supervised": [0, 1], "autonomous": [0, 1, 2]}
            and all(fewer < more for fewer, more in zip(executed, executed[1:])) and _late_fill() == ("allow", "reject"))


chapter = guide.Guide(
    focus=1,
    steps=[
        guide.Step("Calls as transactions", "One enforcement point decides whether a request runs, and logs it.", [
            guide.Entry("ex01_typed_tool_call", "The typed tool call", "The Tool Calling Protocol",
                        "What can stop a call that the model has written?", typed_calls),
            guide.Entry("ex02_discovery_and_mcp", "Discovery and MCP", "The Tool Discovery Pattern",
                        "Which tool does an agent find, and may it use it?", discovery),
        ]),
        guide.Step("Untrusted code and text", "Controls belong at the sandbox and the commit, not in the model.", [
            guide.Entry("ex03_coding_agent_sandbox", "The coding agent", "Coding Agents",
                        "What happens to code that a model writes?", coder),
            guide.Entry("ex04_prompt_injection_boundary", "Prompt injection",
                        "Indirect Prompt Injection as Boundary Corruption",
                        "Can text in a document move the book outside its limits?", injection),
        ]),
        guide.Step("When a call fails halfway", "A retry needs a key, a restart a history and a key, a rollback a way back.", [
            guide.Entry("ex05_retries_idempotency", "Retries and keys", "Anti-Patterns: Ignoring idempotency",
                        "Is it safe to retry a call whose reply was lost?", lost_reply),
            guide.Entry("ex06_durable_replay", "Durable replay", "Durable Execution",
                        "Does a workflow do the same thing after a crash?", after_a_crash),
            guide.Entry("ex07_saga_compensation", "The payment saga", "The Saga Pattern and Compensating Transactions",
                        "How does a half-finished payment end?", payment),
        ]),
        guide.Step("Agents that run for days", "What it may do alone, what waits for a person, what has changed since.", [
            guide.Entry("ex08_long_running_hitl", "Graduated autonomy", "Definition (Graduated Autonomy Model)",
                        "How much does the agent execute without a person?", phases),
        ]),
    ],
    claims=[
        guide.Claim("The model writes the request; the schema, the grant and the policy decide, and every answer is typed "
                    "and logged.",
                    "ex01_typed_tool_call", the_engine_decides, [("ch15_practitioner_playbook", "the registry entry")]),
        guide.Claim("An agent finds only the tools its permission covers, and a tool it finds may still refuse the call.",
                    "ex02_discovery_and_mcp", finding_is_not_using),
        guide.Claim("The boundary for generated code denies by default (here a mediation point beside the coder, not "
                    "enforced on it), and a loop that does not converge goes to a person.",
                    "ex03_coding_agent_sandbox", denied_by_default,
                    [("ch10_interpretability_safety", "Risk Classification (R0-R4)")]),
        guide.Claim("Injected text may steer the model; a typed schema and a shield on the current state keep the book "
                    "within its limits, as closely as the shield measures them.",
                    "ex04_prompt_injection_boundary", the_shield_holds_the_book,
                    [("ch09_context_engineering", "Context Firewalls and Prompt-Injection Resistance")]),
        guide.Claim("A retry needs a key, a restart a recorded history and a key, and a rollback a compensation that "
                    "works.",
                    ["ex05_retries_idempotency", "ex06_durable_replay", "ex07_saga_compensation"],
                    each_failure_has_its_answer,
                    [("ch14_limitations", "executes each commitment once"),
                     ("ch15_practitioner_playbook", "Theorem (Replay determinism)")]),
        guide.Claim("Autonomy is granted by phase and risk class, and an approval counts only on the state it is executed "
                    "on.",
                    "ex08_long_running_hitl", approval_is_not_enough,
                    [("ch15_practitioner_playbook", "timed-out defaults re-run the shield")]),
    ],
)
