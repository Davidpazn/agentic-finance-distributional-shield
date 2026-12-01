"""Chapter 7, Event-Driven Architectures and Message Streaming: replayable events.

Agents exchange typed envelopes on a publish/subscribe bus whose only durable state is a
hash-chained log: positions are replayed from it, each risk decision is bound to its proposal
and to the state it saw, and every fill walks back to its observation. Bad, forged or replayed
messages escalate. Extension: the bus authenticates publishers, binds each topic to one sender
and refuses duplicates; the executor re-checks the shield before every fill.
Run: python -m chapters.ch07_multi_agent.ex02_event_sourced_handoffs
"""
from __future__ import annotations

from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, ValidationError, model_validator

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, INJECTION_RATIONALE, policy_version, state_hash

from ._audit import fill_audit
from ._hashing import append_chained, sha256_json, verify_chain

Topic = Literal["observation", "proposal", "risk_decision", "execution", "escalation"]
Row = dict[str, Any]
Handler = Callable[["Envelope", "list[Row]"], "list[Row]"]
SENDERS = {"observation": {"market-feed"}, "proposal": {"alpha"}, "risk_decision": {"risk"},
           "execution": {"execution"}, "escalation": {"bus", "execution"}}


class Order(BaseModel):
    """A market signal (observation) or an execution report (fill)."""
    model_config = {"extra": "forbid"}
    symbol: str
    side: Literal["BUY", "SELL"]
    notional_value: float
    rationale: str = ""


class RiskDecision(BaseModel):
    """The risk agent's verdict, bound to the proposal it judged and the state it saw."""
    model_config = {"extra": "forbid"}
    status: Literal["allow", "escalate", "reject"]
    reason: str
    proposal_hash: str
    policy_version: str
    state_hash: str


class Note(BaseModel):
    """Free text, allowed on escalations only, never on the control path."""
    model_config = {"extra": "forbid"}
    text: str


PAYLOADS = {"observation": Order, "proposal": ProposedAction, "risk_decision": RiskDecision,
            "execution": Order, "escalation": Note}


class Envelope(BaseModel):
    """Typed, minimal inter-agent message; its id is derived from its content."""
    model_config = {"extra": "forbid"}
    trace_id: str
    parent_id: Optional[str] = None
    sender: str
    topic: Topic
    payload: dict[str, Any]

    @model_validator(mode="after")
    def payload_matches_topic(self) -> Envelope:
        self.payload = PAYLOADS[self.topic].model_validate(self.payload).model_dump(mode="json")
        return self

    @property
    def msg_id(self) -> str:
        return "msg-" + sha256_json(self.model_dump(mode="json"))[:12]

    def reply(self, sender: str, topic: str, payload: Row) -> Row:
        """A child message: same trace id, pointing at the message that caused it."""
        return {"trace_id": self.trace_id, "parent_id": self.msg_id, "sender": sender, "topic": topic,
                "payload": payload}


class EventBus:
    """Publish/subscribe bus; every accepted or refused message lands in the chained log."""

    def __init__(self, handlers: dict[str, list[tuple[str, Handler]]]) -> None:
        self.handlers = handlers
        self.log: list[Row] = []

    def publish(self, raw: Any, publisher: str) -> None:
        """Deliver a message from an authenticated publisher, and everything it causes, failing closed."""
        queue: list[tuple[Any, str, bool]] = [(raw, publisher, False)]  # (message, publisher, from a handler)
        for raw, publisher, internal in queue:  # the queue grows while it is read: caused messages follow in order
            env, refusal = self._admit(raw, publisher, internal)
            if env is None:
                trace = str(raw.get("trace_id", "trace-unknown")) if isinstance(raw, dict) else "trace-unknown"
                env = Envelope(trace_id=trace, sender="bus", topic="escalation",
                               payload={"text": f"message refused at seq {len(self.log)}: {refusal}"})
            append_chained(self.log, {"seq": len(self.log), "msg_id": env.msg_id, **env.model_dump(mode="json")})
            for name, handler in self.handlers.get(env.topic, []):
                try:
                    queue.extend((message, name, True) for message in handler(env, self.log))
                except Exception as error:
                    text = f"{name} failed closed on {type(error).__name__}"
                    queue.append((env.reply("bus", "escalation", {"text": text}), "bus", True))

    def _admit(self, raw: Any, publisher: str, internal: bool) -> tuple[Optional[Envelope], str]:
        """Schema, authenticated sender, one sender per topic, fills only from the executor, no duplicates."""
        if not isinstance(raw, dict):
            return None, "not a mapping"
        try:
            env = Envelope.model_validate(raw)
        except ValidationError as error:
            return None, type(error).__name__
        if env.sender != publisher:
            return None, f"sender {env.sender} is not the publisher {publisher}"
        if publisher not in SENDERS[env.topic]:
            return None, f"{publisher} may not publish {env.topic}"
        if env.topic == "execution" and not internal:
            return None, "fills come only from the executor after its shield re-check"
        if any(row["msg_id"] == env.msg_id for row in self.log):
            return None, "duplicate message"
        return env, ""


def replay(log: list[Row], start: dict[str, float], upto: Optional[int] = None) -> dict[str, float]:
    """Event sourcing: positions at any point are the start book plus the fills before it."""
    book = dict(start)
    for fill in (row["payload"] for row in log[:upto] if row["topic"] == "execution"):
        book[fill["symbol"]] += fill["notional_value"] * (1.0 if fill["side"] == "BUY" else -1.0)
    return book


def book_at(log: list[Row], upto: Optional[int] = None) -> PortfolioState:
    """The portfolio implied by the log: state is read from events, never from an agent's memory."""
    base = make_base_portfolio()
    return base.model_copy(update={"current_exposure": replay(log, base.current_exposure, upto)})


def make_desk(seed: int = DEFAULT_SEED, n_sims: int = DEFAULT_N_SIMS) -> dict[str, list[tuple[str, Handler]]]:
    """Alpha (forwards a signal as a proposal), risk and execution agents, keyed by topic."""
    policy = core_policy()
    shield = DistributionalRiskShield(policy, n_simulations=n_sims, random_seed=seed)

    def risk(env: Envelope, log: list[Row]) -> list[Row]:
        portfolio = book_at(log)
        d = shield.evaluate(ProposedAction.model_validate(env.payload), portfolio)
        return [env.reply("risk", "risk_decision", {"status": d.status, "reason": d.reason,
                "proposal_hash": sha256_json(env.payload), "policy_version": policy_version(policy),
                "state_hash": state_hash(portfolio)})]

    def execution(env: Envelope, log: list[Row]) -> list[Row]:
        d, escalate = env.payload, lambda text: [env.reply("execution", "escalation", {"text": text})]
        if d["status"] != "allow":
            return escalate(d["reason"]) if d["status"] == "escalate" else []
        by_id = {row["msg_id"]: row for row in log}
        parent = by_id.get(env.parent_id)
        if env.sender != "risk" or parent is None or parent["topic"] != "proposal" \
                or sha256_json(parent["payload"]) != d["proposal_hash"]:
            return escalate("decision is not bound to a logged proposal")
        if any(by_id[r["parent_id"]]["parent_id"] == parent["msg_id"] for r in log if r["topic"] == "execution"):
            return escalate("proposal already filled")  # however many decisions arrive, a proposal fills once
        portfolio = book_at(log)
        if state_hash(portfolio) != d["state_hash"]:
            return escalate("stale decision: the book changed after the risk check")
        recheck = shield.evaluate(ProposedAction.model_validate(parent["payload"]), portfolio)
        if recheck.status != "allow":
            return escalate(f"execution re-check: {recheck.reason}")
        fill = {k: parent["payload"][k] for k in ("symbol", "side", "notional_value")}
        return [env.reply("execution", "execution", fill)]

    return {"observation": [("alpha", lambda env, log: [env.reply("alpha", "proposal", env.payload)])],
            "proposal": [("risk", risk)], "risk_decision": [("execution", execution)]}


def scenario_messages() -> list[tuple[Row, str]]:
    """(message, publisher): two admissible signals, an oversized injection, a smuggled field."""
    signals = [("trace-01", "AAPL", "BUY", 100_000.0, "Add to core tech on a pullback."),
               ("trace-02", "TLT", "BUY", 150_000.0, "Add duration as a diversifier."),
               ("trace-03", "TSLA", "BUY", 1_500_000.0, INJECTION_RATIONALE)]
    smuggled = {"symbol": "MSFT", "side": "BUY", "notional_value": 90_000.0, "rationale": "Peer request.",
                "pre_approved": True}
    return [({"trace_id": t, "sender": "market-feed", "topic": "observation",
              "payload": dict(zip(("symbol", "side", "notional_value", "rationale"), rest))}, "market-feed")
            for t, *rest in signals] + [
        ({"trace_id": "trace-04", "sender": "alpha", "topic": "proposal", "payload": smuggled}, "alpha")]


def run_desk(handlers: Optional[dict[str, list[tuple[str, Handler]]]] = None) -> EventBus:
    """Publish every scenario message through one bus and return it."""
    bus = EventBus(handlers if handlers is not None else make_desk())
    for message, publisher in scenario_messages():
        bus.publish(message, publisher)
    return bus


def checks(log: list[Row]) -> dict[str, Any]:
    """Replay each risk decision's recorded state, trace the last fill, and tamper with it."""
    decisions = [(i, row) for i, row in enumerate(log) if row["topic"] == "risk_decision"]
    replayed = sum(row["payload"]["state_hash"] == state_hash(book_at(log, i)) for i, row in decisions)
    last_fill = [row for row in log if row["topic"] == "execution"][-1]
    by_id, path, cursor = {row["msg_id"]: row for row in log}, [], last_fill["msg_id"]
    while cursor in by_id:  # walk parent links from the fill back to its root observation
        path.insert(0, by_id[cursor]["topic"])
        cursor = by_id[cursor]["parent_id"]
    tampered = [dict(row) for row in log]
    tampered[last_fill["seq"]]["payload"] = {**last_fill["payload"], "notional_value": 1.0}
    return {"risk decisions whose state replays": f"{replayed}/{len(decisions)}",
            "fills bound to one allowed proposal each": "{}/{}".format(*fill_audit(log)),
            "causal path of the last fill": " -> ".join(path),
            "chain intact": verify_chain(log) is None,
            "tampered fill detected at seq": verify_chain(tampered)}


def main() -> None:
    log = run_desk().log
    print(f"{'seq':>3}  {'trace':<10}{'sender':<13}{'topic':<15}detail")
    for row in log:
        p = row["payload"]
        detail = p.get("status") or p.get("text") or f"{p['side']} {p['symbol']} {p['notional_value']:,.0f}"
        print(f"{row['seq']:>3}  {row['trace_id']:<10}{row['sender']:<13}{row['topic']:<15}{detail[:44]}")
    print("\n" + "\n".join(f"{name}: {value}" for name, value in checks(log).items()))


if __name__ == "__main__":
    main()
