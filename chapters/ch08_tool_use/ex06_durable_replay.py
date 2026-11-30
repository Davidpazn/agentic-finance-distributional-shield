"""Chapter 8, Durable Execution: Definition (Workflow-Activity Decomposition), Design Principle (Deterministic
Replay Invariant), Proposition (Audit Completeness); with Design Principle (Tool call determinism) from Financial
Tool Architecture and Proposition (Failure Cost Bound, with explicit cost assumptions) from Long-Running Agents.

The chapter's execution workflow (get_orderbook, an LLM liquidity classification, get_positions, the shield
as Pi_K inside the workflow, submit_order, record_fill) crashes before submit_order, as in the Figure.
Durable replay serves completed activities from the event history H, so the LLM is called once and its
recorded label drives the same branch; a naive restart calls it again and may branch differently. A crash
after submit_order but before H records it is replayed safely only because the order carries an idempotency
key (the anti-pattern Ignoring idempotency). Changed workflow code fails closed on replay, an invalid LLM
label escalates, and H is checked for the four audit-completeness properties.
Run: python -m chapters.ch08_tool_use.ex06_durable_replay
"""
from __future__ import annotations

from typing import Any, Callable, Optional

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio
from chapters.ch08_tool_use._activities import make_live
from chapters.ch08_tool_use._audit import HashChainedLog, SimClock, canonical_hash, first_broken_row
from experiments.execution_spine import policy_version, state_hash

# Illustrative parameters, not from the text.
SEED = 8
N_SIMS = 20_000
SYMBOL, WORKFLOW_ID = "AAPL", "wf-exec-aapl-01"
CHILD_NOTIONAL = {"deep": 60_000.0, "normal": 30_000.0, "thin": 10_000.0}


class SimulatedCrash(Exception):
    """The worker process dies just before, or just after, dispatching the named activity."""


class NonDeterminismError(Exception):
    """Replay asked for a different activity than H records; the runtime stops instead of guessing."""


class MockLiquidityLLM:
    """Mock LLM classifier: its scripted labels differ across calls, as a sampled LLM's may on the same prompt."""

    def __init__(self, labels: tuple[str, ...] = ("normal", "thin")) -> None:
        self.labels, self.calls = labels, 0

    def classify(self, args: dict[str, Any]) -> str:
        """Liquidity regime label for an order-book summary."""
        self.calls += 1
        return self.labels[(self.calls - 1) % len(self.labels)]


class WorkflowContext:
    """One execution of W against a persistent event history H (a hash-chained log that survives crashes)."""

    def __init__(self, history: HashChainedLog, live: dict[str, Callable[[dict[str, Any]], Any]], clock: SimClock,
                 crash_before: Optional[str] = None, recorded: Optional[list[dict[str, Any]]] = None,
                 crash_after: Optional[str] = None) -> None:
        self.history, self.cursor = history, 0
        self.recorded = history.rows if recorded is None else recorded
        self.live, self.clock, self.crash_before, self.crash_after = live, clock, crash_before, crash_after
        self.decisions: list[str] = []
        self.dispatched: list[str] = []

    def activity(self, name: str, args: dict[str, Any]) -> Any:
        """Serve a_i from H while history lasts (replay); then dispatch live and append (a_i, r_i) to H."""
        if self.cursor < len(self.recorded):
            row = self.recorded[self.cursor]
            self.cursor += 1
            if (row["activity"], row["args"]) != (name, args):
                raise NonDeterminismError(f"H step {row['seq']} is {row['activity']}; the code asks for {name}")
            return row["result"]
        if name == self.crash_before:
            raise SimulatedCrash(name)
        started = self.clock.now().isoformat()
        result = self.live[name](args)
        if name == self.crash_after:  # the side effect happened, but H never hears of it
            raise SimulatedCrash(name)
        self.clock.advance(0.25)
        self.history.append({"activity": name, "args": args, "result": result,
                             "started": started, "finished": self.clock.now().isoformat()})
        self.dispatched.append(name)
        return result

    def run(self, workflow: Callable[["WorkflowContext"], str]) -> str:
        """Run W; a replay that ends with recorded activities unread is non-deterministic (fail closed)."""
        outcome = workflow(self)
        if self.cursor < len(self.recorded):
            raise NonDeterminismError(f"W ended with {len(self.recorded) - self.cursor} recorded activities unread")
        return outcome


def execution_workflow(ctx: WorkflowContext) -> str:
    """W: deterministic orchestration; every I/O call is an activity, Pi_K (the shield) is applied in W."""
    book = ctx.activity("get_orderbook", {"symbol": SYMBOL})
    regime = ctx.activity("llm_classify_liquidity", {"spread_bps": book["spread_bps"], "depth": book["depth"]})
    if regime not in CHILD_NOTIONAL:  # malformed LLM output: escalate, never guess a size
        ctx.decisions.append(f"regime={regime!r} invalid")
        ctx.activity("escalate_to_trader", {"reason": f"invalid liquidity label {regime!r}"})
        return "escalate"
    notional = CHILD_NOTIONAL[regime]
    ctx.decisions.append(f"regime={regime} -> child {notional:,.0f}")
    state = make_base_portfolio().model_copy(update={"current_exposure": ctx.activity("get_positions", {})})
    order = ProposedAction(symbol=SYMBOL, side="BUY", notional_value=notional, rationale=f"child order, {regime}")
    decision = DistributionalRiskShield(core_policy(), N_SIMS, SEED).evaluate(order, state)
    ctx.decisions.append(f"shield={decision.status}")
    if decision.status != "allow":
        ctx.activity("escalate_to_trader", {"reason": decision.reason})
        return decision.status
    order = {"symbol": SYMBOL, "side": "BUY", "notional_value": notional,
             "policy_version": policy_version(core_policy()), "state_hash": state_hash(state)}
    key = canonical_hash([WORKFLOW_ID, "submit_order", order])[:16]  # same workflow step, same key
    order_id = ctx.activity("submit_order", {**order, "idempotency_key": key})
    ctx.activity("record_fill", {"order_id": order_id})
    return "executed"


def workflow_v2_reordered(ctx: WorkflowContext) -> str:
    """A code change that reads positions before the order book: incompatible with in-flight histories."""
    ctx.activity("get_positions", {})
    return execution_workflow(ctx)


def run_with_recovery(durable: bool, crash_before: Optional[str] = "submit_order", crash_after: Optional[str] = None,
                      honor_keys: bool = True) -> dict[str, Any]:
    """Run W, crash once, restart: durable keeps H across the restart, naive starts from an empty history."""
    llm, clock, orders, spent = MockLiquidityLLM(), SimClock(), [], []
    live, history = make_live(llm, clock, orders, spent, honor_keys), HashChainedLog()
    first = WorkflowContext(history, live, clock, crash_before, crash_after=crash_after)
    try:
        first.run(execution_workflow)
    except SimulatedCrash:
        pass
    at_crash = history.rows
    second = WorkflowContext(history if durable else HashChainedLog(), live, clock)
    outcome = second.run(execution_workflow)
    return {"outcome": outcome, "llm_calls": llm.calls, "orders": len(orders), "spent": sum(spent),
            "decisions_before_crash": first.decisions, "decisions_after": second.decisions,
            "dispatched_after": second.dispatched, "history_at_crash": at_crash, "history": second.history.rows}


def audit_completeness(history: list[dict[str, Any]]) -> dict[str, bool]:
    """The Proposition's four properties on H; totality is checked per recorded row, so it cannot see an
    invocation that never reached H."""
    try:
        WorkflowContext(HashChainedLog(), {}, SimClock(), recorded=history).run(execution_workflow)
        traceable = True
    except (KeyError, NonDeterminismError):
        traceable = False
    fields = ("args", "result", "started", "finished")
    return {"totality": all(row.get(k) is not None for row in history for k in fields),
            "ordering": all(a["finished"] <= b["started"] and a["seq"] < b["seq"] for a, b in zip(history, history[1:])),
            "decision traceability": traceable,
            "immutability": first_broken_row(history) is None}


def failure_cost_ratio(costs: list[float]) -> float:
    """rho_k = c_{k+1} / sum_{i<=k+1} c_i, where costs = [c_1, ..., c_k, c_{k+1}]."""
    return costs[-1] / sum(costs)


def run_demo() -> dict[str, Any]:
    """Durable versus naive recovery, changed code on an in-flight history, audit completeness, failure cost."""
    durable, naive = run_with_recovery(durable=True), run_with_recovery(durable=False)
    live_calls: list[float] = []
    v2 = WorkflowContext(HashChainedLog(), make_live(MockLiquidityLLM(), SimClock(), [], live_calls), SimClock(),
                         recorded=durable["history_at_crash"])
    try:
        v2.run(workflow_v2_reordered)
        changed_code = "replayed"
    except NonDeterminismError as err:
        changed_code = f"NonDeterminismError: {err}"
    tampered = [dict(row) for row in durable["history"]]
    tampered[1]["result"] = "deep"
    after = {keys: run_with_recovery(True, None, "submit_order", keys)["orders"] for keys in (True, False)}
    return {"durable": durable, "naive": naive, "clean_cost": run_with_recovery(True, crash_before=None)["spent"],
            "orders_after_crash_after_submit": after,
            "changed_code": changed_code, "live_after_change": len(live_calls),
            "completeness": audit_completeness(durable["history"]), "tampered_row": first_broken_row(tampered),
            "rho_text_case": failure_cost_ratio([1.0] * 10), "rho_incomparable": failure_cost_ratio([1.0] * 9 + [10.0])}


def main() -> None:
    demo = run_demo()
    print(f"{'restart after a crash before submit_order':<42} {'LLM calls':>9} {'orders':>7} {'live after':>11}"
          f" {'wasted':>7}  decisions after the restart")
    for name in ("durable", "naive"):
        r, label = demo[name], name + (" replay" if name == "durable" else " restart")
        print(f"  {label:<40} {r['llm_calls']:>9} {r['orders']:>7} {len(r['dispatched_after']):>11}"
              f" {r['spent'] - demo['clean_cost']:>7.1f}  {' | '.join(r['decisions_after'])}")
    print(f"  decisions before the crash, both runs: {' | '.join(demo['durable']['decisions_before_crash'])}")
    after = demo["orders_after_crash_after_submit"]
    print(f"crash after submit_order, before H records it: durable replay sends {after[True]} order with an"
          f" idempotency key the gateway honours, {after[False]} if the gateway ignores it")
    print(f"\nreordered code on an in-flight H -> {demo['changed_code']} (live dispatches: {demo['live_after_change']})")
    print("audit completeness of H: " + ", ".join(f"{k} {v}" for k, v in demo["completeness"].items())
          + f"; after editing the LLM row, first broken row = {demo['tampered_row']}")
    print(f"failure cost, equal costs, k=9: text 10%, computed {demo['rho_text_case']:.1%}; with c_10 = 10 c_i:"
          f" {demo['rho_incomparable']:.1%} > 1/(k+1), so no universal bound, as the text says")


if __name__ == "__main__":
    main()
