"""Chapter 8, Retry Policies for Probabilistic Activities: Proposition (Expected Cost of Durable Retry), with the
execution engine's error handling, The Parallel Execution Pattern and the anti-pattern Ignoring idempotency.

Transient failures are retried on the text's 1 s, 2 s, 4 s schedule (simulated time); anything else returns
at once. The parallel pattern reproduces 8.1 s versus 3.1 s, then proceeds with partial results past a
straggler. Notice that an ambiguous timeout on submit_order books the order twice without an idempotency
key, although the spine's shield allows both copies, and once with a key.
Run: python -m chapters.ch08_tool_use.ex05_retries_idempotency
"""
from __future__ import annotations

from typing import Any, Callable, Optional

import numpy as np
from pydantic import BaseModel

from agentic_spine import DistributionalRiskShield, PortfolioState, ProposedAction, core_policy, make_base_portfolio
from chapters.ch08_tool_use._audit import canonical_hash

# From the text.
BACKOFF_S = (1.0, 2.0, 4.0)
TRANSIENT = frozenset({"timeout", "429", "503"})
TEXT_LATENCY_S = {"A SEC statements": 2.3, "B news search": 1.8, "C price history": 0.9, "D social sentiment": 3.1}
MAX_CONCURRENCY = 10
STRAGGLER_DEADLINE_S = 5.0
TEXT_RETRY_CASES = [(0.95, 3, "about 5%", "-"), (0.70, 5, "~40%", ">99.7%")]

# Illustrative parameters, not from the text.
SEED = 8
N_SIMS = 20_000
SUBMIT_LATENCY_S = 0.2
STRAGGLER_LATENCY_S = 6.0


class CallOutcome(BaseModel):
    """Result of one tool call through the engine's retry policy."""
    model_config = {"extra": "forbid"}
    status: str
    attempts: int
    elapsed_s: float


def call_with_retry(attempt: Callable[[], str], latency_s: float, backoff: tuple[float, ...] = BACKOFF_S
                    ) -> CallOutcome:
    """Retry transient errors after each backoff delay; any other error, known or not, returns at once."""
    elapsed, result = 0.0, ""
    for number, delay in enumerate((0.0,) + backoff, start=1):
        elapsed += delay
        try:
            result = attempt()
        except Exception as err:  # an unclassified exception is permanent: retrying could repeat a side effect
            result = type(err).__name__
        elapsed += latency_s
        if result == "ok":
            return CallOutcome(status="ok", attempts=number, elapsed_s=elapsed)
        if result not in TRANSIENT:
            return CallOutcome(status=f"permanent: {result}", attempts=number, elapsed_s=elapsed)
    return CallOutcome(status=f"exhausted: {result}", attempts=1 + len(backoff), elapsed_s=elapsed)


def scripted(*results: str) -> Callable[[], str]:
    """A fake tool that returns the given results in order."""
    queue = list(results)
    return lambda: queue.pop(0)


def schedule(durations: list[float], max_concurrency: int) -> list[float]:
    """Completion times when each call, in dispatch order, takes the first free slot; one slot is sequential."""
    slots, done = [0.0] * max_concurrency, []
    for duration in durations:
        slot = min(range(max_concurrency), key=slots.__getitem__)
        slots[slot] += duration
        done.append(slots[slot])
    return done


def gather(calls: dict[str, CallOutcome], deadline_s: float = STRAGGLER_DEADLINE_S) -> list[tuple[str, str, float]]:
    """Dispatch in parallel; stragglers past the deadline are dropped and results keep dispatch order."""
    finish = schedule([c.elapsed_s for c in calls.values()], MAX_CONCURRENCY)
    return [(name, c.status if t <= deadline_s else "timed out", t) for (name, c), t in zip(calls.items(), finish)]


class MockBroker:
    """Order gateway that books the first order and then loses its response (an ambiguous timeout)."""

    def __init__(self) -> None:
        self.booked: list[dict[str, Any]] = []
        self.by_key: dict[str, str] = {}
        self.lose_next_response = True

    def submit_order(self, order: dict[str, Any], key: Optional[str]) -> str:
        """Book an order, or return the original id for a key already seen."""
        if key is not None and key in self.by_key:
            return self.by_key[key]
        order_id = "ord-" + canonical_hash([order, len(self.booked)])[:8]
        self.booked.append({**order, "order_id": order_id})
        if key is not None:
            self.by_key[key] = order_id
        if self.lose_next_response:
            self.lose_next_response = False
            raise TimeoutError("response lost after booking")
        return order_id


def idempotency_key(workflow_id: str, step: int, order: dict[str, Any]) -> str:
    """Same logical action, same key: derived from the workflow step and the payload, never random."""
    return canonical_hash([workflow_id, step, order])[:16]


def submit_with_retry(proposal: ProposedAction, x: PortfolioState, key: Optional[str],
                      require_key: bool = True) -> dict[str, Any]:
    """The shield, then submit_order with retries; a side-effecting call without a key is refused."""
    broker, shield, verdicts = MockBroker(), DistributionalRiskShield(core_policy(), N_SIMS, SEED), []
    if require_key and key is None:
        return {"status": "reject: no idempotency key", "attempts": 0, "shield": verdicts, "booked": 0}

    def attempt() -> str:
        verdicts.append(shield.evaluate(proposal, x).status)  # each retry is a fresh, valid order to the shield
        if verdicts[-1] != "allow":
            return "shield_reject"
        try:
            broker.submit_order(proposal.model_dump(mode="json"), key)
            return "ok"
        except TimeoutError:
            return "timeout"

    outcome = call_with_retry(attempt, SUBMIT_LATENCY_S)
    return {"status": outcome.status, "attempts": outcome.attempts, "shield": verdicts, "booked": len(broker.booked)}


def expected_cost_as_printed(c: float, p: float, r: int) -> float:
    """The Proposition as printed: E[cost] = c (1 - (1 - p)^R) / p."""
    return c * (1.0 - (1.0 - p) ** r) / p


def simulate_cost(c: float, p: float, max_attempts: int, n: int = 2_000_000, seed: int = SEED) -> tuple[float, float]:
    """Monte Carlo (E[cost], P[success]): the first success is geometric(p), stopped at max_attempts."""
    first_success = np.random.default_rng(seed).geometric(p, size=n)
    return c * float(np.minimum(first_success, max_attempts).mean()), float(np.mean(first_success <= max_attempts))


def run_demo() -> dict[str, Any]:
    """Retry schedule, parallel latencies, partial results, idempotency, and the retry-cost table."""
    retries = {"503, 503, ok": call_with_retry(scripted("503", "503", "ok"), 0.5),
               "timeout x4": call_with_retry(scripted(*["timeout"] * 4), 0.5),
               "401": call_with_retry(scripted("401"), 0.5),
               "unclassified KeyError": call_with_retry(lambda: {}["missing"], 0.5)}
    latencies = list(TEXT_LATENCY_S.values())
    sequential, parallel = max(schedule(latencies, 1)), max(schedule(latencies, MAX_CONCURRENCY))
    calls = {name: CallOutcome(status="ok", attempts=1, elapsed_s=s) for name, s in TEXT_LATENCY_S.items()}
    calls["B news search"] = call_with_retry(scripted("503", "ok"), TEXT_LATENCY_S["B news search"])
    calls["D social sentiment"] = CallOutcome(status="ok", attempts=1, elapsed_s=STRAGGLER_LATENCY_S)
    x = make_base_portfolio()
    order = ProposedAction(symbol="AAPL", side="BUY", notional_value=100_000.0, rationale="rebalance step 3")
    key = idempotency_key("wf-rebalance-01", 3, order.model_dump(mode="json"))
    idempotency = {"no key": submit_with_retry(order, x, None, require_key=False),
                   "idempotency key": submit_with_retry(order, x, key),
                   "key required, none given": submit_with_retry(order, x, None)}
    cost = [(p, r, text, text_success, expected_cost_as_printed(1.0, p, r), expected_cost_as_printed(1.0, p, r + 1),
             *simulate_cost(1.0, p, r)) for p, r, text, text_success in TEXT_RETRY_CASES]
    return {"retries": retries, "sequential": sequential, "parallel": parallel, "partial": gather(calls),
            "idempotency": idempotency, "cost": cost}


def main() -> None:
    demo = run_demo()
    print("retry policy (text: up to 3 retries after 1 s, 2 s, 4 s)")
    for name, out in demo["retries"].items():
        print(f"  {name:<22} {out.status:<22} attempts={out.attempts} elapsed={out.elapsed_s:.1f} s")
    seq, par = demo["sequential"], demo["parallel"]
    print(f"\nparallel pattern     text    computed\n  sequential         8.1 s   {seq:.1f} s\n  parallel           3.1 s"
          f"   {par:.1f} s\n  latency reduction  62%     {1 - par / seq:.1%}")
    print(f"partial results (B: 503 then ok; D straggles; proceed at {STRAGGLER_DEADLINE_S:.0f} s):")
    for name, status, t in demo["partial"]:
        print(f"  {name:<22} {status:<10} finishes at {t:.1f} s")
    print("\nidempotency (submit_order's first response is lost after booking)")
    for name, r in demo["idempotency"].items():
        print(f"  {name:<26} {r['status']:<28} shield={r['shield']} booked={r['booked']}")
    print("\nretry cost   text overhead  as printed (R attempts)  R retries (R+1 attempts)  Monte Carlo  P[success]")
    for p, r, text, text_success, printed, plus_one, mc, success in demo["cost"]:
        print(f"  p={p:.2f} R={r}  {text:<13} {printed - 1:>23.2%} {plus_one - 1:>25.2%} {mc - 1:>12.2%}"
              f"  {success:.3%} (text {text_success})")


if __name__ == "__main__":
    main()
