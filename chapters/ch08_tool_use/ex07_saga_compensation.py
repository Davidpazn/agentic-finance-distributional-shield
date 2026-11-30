"""Chapter 8, The Saga Pattern and Compensating Transactions: Definition (Saga), Definition (Pivot Transaction),
Remark (Saga consistency bound, union-bound estimate).

An orchestrator runs the chapter's cross-border payment saga (debit, FX, pivot credit, retryable ledger
write) on its forward, retry, compensation and post-pivot paths, recording every attempt in one hash-chained
event history; a compensation that never succeeds ends inconsistent and escalates. Then the consistency
bound: the exact probability and Monte Carlo against the bound as printed and its union-bound (sum) form.
Notice that the printed product form falls below the true probability in the n = 3 case.
Run: python -m chapters.ch08_tool_use.ex07_saga_compensation
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np

from chapters.ch08_tool_use._audit import HashChainedLog, first_broken_row

# Illustrative parameters, not from the text.
SEED = 8
MAX_ATTEMPTS = 4          # forward attempts for a compensable or pivot step (1 try + 3 retries)
COMPENSATION_ATTEMPTS = 3  # R, attempts per compensation in the orchestrator scenarios
RETRYABLE_CAP = 50        # "retried until successful", capped so a broken ledger escalates instead of spinning
COUNTEREXAMPLE = {"p": [0.1, 0.1, 0.1], "q": [0.5, 0.5], "R": 1}


@dataclass(frozen=True)
class Step:
    """T_i with its compensation C_i; kind follows Definition (Pivot Transaction)."""
    name: str
    compensation: Optional[str]
    kind: Literal["compensable", "pivot", "retryable"]


# The chapter's financial example; names are payment operations (see the README's notes on the text).
PAYMENT_SAGA = [Step("debit_sender", "credit_sender", "compensable"), Step("execute_fx", "reverse_fx", "compensable"),
                Step("credit_recipient", None, "pivot"), Step("record_ledger", None, "retryable")]


class ScriptedServices:
    """Payment, FX and ledger services whose outcomes per attempt are scripted: 'ok', 'transient', 'permanent'."""

    def __init__(self, script: dict[str, list[str]]) -> None:
        self.script = {name: list(outcomes) for name, outcomes in script.items()}

    def call(self, name: str) -> str:
        """Outcome of the next attempt of ``name``; unscripted attempts succeed."""
        queue = self.script.get(name, [])
        return queue.pop(0) if queue else "ok"


def _attempt(services: ScriptedServices, log: HashChainedLog, name: str, max_attempts: int) -> str:
    """Retry transient failures up to max_attempts; a permanent failure or an exception stops at once.

    An exception counts as a definite failure of the step, so that step's own compensation is not run; a step
    that raised after its side effect (ex05's ambiguous timeout) would need it.
    """
    outcome = "transient"
    for attempt in range(1, max_attempts + 1):
        try:
            outcome = services.call(name)
        except Exception as err:  # never escapes the saga: recorded, then compensated or escalated
            outcome = f"permanent: {type(err).__name__}"
        log.append({"action": name, "attempt": attempt, "outcome": outcome})
        if outcome != "transient":
            break
    return outcome


def run_saga(services: ScriptedServices, steps: list[Step] = PAYMENT_SAGA) -> tuple[str, list[dict]]:
    """Orchestrated saga: committed, compensated, or inconsistent (escalated); returns the status and H."""
    log, done = HashChainedLog(), []
    for step in steps:
        cap = RETRYABLE_CAP if step.kind == "retryable" else MAX_ATTEMPTS
        if _attempt(services, log, step.name, cap) == "ok":
            done.append(step)
            continue
        if step.kind == "retryable":  # past the pivot there is nothing to compensate: a human must finish it
            return "inconsistent: escalate", log.rows
        for completed in reversed(done):  # C_k, ..., C_1 in reverse order
            if completed.compensation and _attempt(services, log, completed.compensation,
                                                    COMPENSATION_ATTEMPTS) != "ok":
                return "inconsistent: escalate", log.rows
        return "compensated", log.rows
    return "committed", log.rows


SCENARIOS: dict[str, dict[str, list[str]]] = {
    "forward path": {},
    "FX transient twice": {"execute_fx": ["transient", "transient"]},
    "FX provider down": {"execute_fx": ["transient"] * MAX_ATTEMPTS},
    "FX limit breach (permanent)": {"execute_fx": ["permanent"]},
    "pivot credit fails": {"credit_recipient": ["permanent"]},
    "ledger flaky after pivot": {"record_ledger": ["transient"] * 3},
    "FX down, refund fails": {"execute_fx": ["transient"] * MAX_ATTEMPTS, "credit_sender": ["transient"] * 3},
}


def inconsistency_exact(p: list[float], q: list[float], r: int) -> float:
    """P[inconsistent] when T_j is the first failure and some C_i, i < j, fails all R attempts."""
    total = 0.0
    for j in range(1, len(p)):  # 0-indexed first failure; j = 0 leaves nothing to compensate
        reach = float(np.prod([1 - pi for pi in p[:j]]))
        total += reach * p[j] * (1 - float(np.prod([1 - qi ** r for qi in q[:j]])))
    return total


def bound_as_printed(p: list[float], q: list[float], r: int) -> float:
    """The Remark as printed: sum_{i=1}^{n-1} (prod_{j=i+1}^{n} p_j) q_i^R."""
    return sum(float(np.prod(p[i + 1:])) * q[i] ** r for i in range(len(p) - 1))


def bound_union(p: list[float], q: list[float], r: int) -> float:
    """The union bound over failure paths: sum_{i=1}^{n-1} (sum_{j=i+1}^{n} p_j) q_i^R."""
    return sum(sum(p[i + 1:]) * q[i] ** r for i in range(len(p) - 1))


def inconsistency_monte_carlo(p: list[float], q: list[float], r: int, n: int = 400_000, seed: int = SEED) -> float:
    """Simulated P[inconsistent] for one forward attempt per T_j and R attempts per C_i."""
    rng = np.random.default_rng(seed)
    fails = rng.random((n, len(p))) < np.array(p)
    first = np.where(fails.any(axis=1), fails.argmax(axis=1), -1)
    comp_fails = np.cumsum(rng.random((n, len(q))) < np.array(q) ** r, axis=1) > 0
    hit = first >= 1
    return float(comp_fails[np.flatnonzero(hit), first[hit] - 1].sum() / n)


def run_demo() -> dict[str, object]:
    """Every orchestrator scenario, then the bound comparison for the counterexample and for growing R."""
    runs = {name: run_saga(ScriptedServices(script)) for name, script in SCENARIOS.items()}
    p, q, r = COUNTEREXAMPLE["p"], COUNTEREXAMPLE["q"], COUNTEREXAMPLE["R"]
    rows = [(n_r, inconsistency_exact(p, q, n_r), inconsistency_monte_carlo(p, q, n_r), bound_as_printed(p, q, n_r),
             bound_union(p, q, n_r)) for n_r in (r, 2, 4, 8)]
    return {"runs": runs, "bounds": rows}


def main() -> None:
    demo = run_demo()
    print(f"{'scenario':<28} {'terminal state':<23} event history H (o ok, t transient, p permanent)")
    for name, (status, history) in demo["runs"].items():
        trail: list[str] = []
        for row in history:
            if trail and trail[-1].startswith(row["action"] + " "):
                trail[-1] += row["outcome"][0]
            else:
                trail.append(f"{row['action']} {row['outcome'][0]}")
        print(f"{name:<28} {status:<23} {' | '.join(trail)}")
    print(f"every event history verifies: {all(first_broken_row(h) is None for _, h in demo['runs'].values())}")
    print(f"\nconsistency bound, n=3, p_j=0.1, q_i=0.5 {'exact':>10} {'Monte Carlo':>12} {'as printed':>11}"
          f" {'sum form':>9}")
    for n_r, exact, mc, printed, union in demo["bounds"]:
        flag = "  printed < exact" if printed < exact else ""
        print(f"  R={n_r:<38} {exact:>8.4f} {mc:>12.4f} {printed:>11.4f} {union:>9.4f}{flag}")


if __name__ == "__main__":
    main()
