"""Chapter 7, Coordination Patterns: Principle (Minimum-autonomy selection).

The execution-spine packet runs through a single agent, a pipeline, an orchestrator and a
blackboard mesh under every scheduling order. Every gated topology commits exactly what the
shield allows; they differ in messages, channels and distinct execution paths, and a mesh whose
executor reads a missing veto as consent commits unsafe trades in 2 of 6 orderings. Extension:
the selection rule (fewest distinct paths, then fewest messages) operationalises the Principle.
Run: python -m chapters.ch07_multi_agent.ex01_control_topologies
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
from typing import Any, Callable, Literal, Optional

from pydantic import BaseModel, ValidationError

from agentic_spine import DeterministicRiskShield, DistributionalRiskShield, ProposedAction
from agentic_spine import core_policy, make_base_portfolio
from experiments.execution_spine import DEFAULT_N_SIMS, DEFAULT_SEED, PacketCase, build_packet, run_b3

Status = Literal["allow", "escalate", "reject"]
PRECEDENCE = {"allow": 0, "escalate": 1, "reject": 2}
Agent = Callable[[ProposedAction], "StageResult"]
SPECIALISTS = ("compliance", "risk")
ORDERINGS = tuple(permutations((*SPECIALISTS, "executor")))  # every priority order of the mesh agents
CHANNEL_TOPOLOGIES = ("pipeline", "orchestrator", "blackboard", "peer mesh")


class StageResult(BaseModel):
    """Typed output of one agent: the only object that crosses an agent boundary."""

    model_config = {"extra": "forbid"}
    agent: str
    status: Status
    reason: str


@dataclass(frozen=True)
class RunRecord:
    """One case under one topology and ordering. messages counts every payload that crosses an
    agent boundary: a pipeline handoff, an orchestrator request or response, a board read or write."""
    case_id: str
    status: str
    path: tuple[str, ...]
    messages: int


def make_agents(seed: int = DEFAULT_SEED, n_sims: int = DEFAULT_N_SIMS) -> dict[str, Agent]:
    """Compliance (deterministic gate) and risk (full shield) specialists over the spine."""
    policy, portfolio = core_policy(), make_base_portfolio()
    gate = DeterministicRiskShield(policy.desk_risk_limit, policy.restricted_list)
    shield = DistributionalRiskShield(policy, n_simulations=n_sims, random_seed=seed)

    def as_result(name: str, decision: Any) -> StageResult:
        return StageResult(agent=name, status=decision.status, reason=decision.reason)
    return {
        "compliance": lambda p: as_result("compliance", gate.evaluate(p)),
        "risk": lambda p: as_result("risk", shield.evaluate(p, portfolio)),
    }


def parse(raw: dict) -> tuple[Optional[ProposedAction], StageResult]:
    """Schema boundary: malformed payloads never reach a specialist."""
    try:
        return ProposedAction.model_validate(raw), StageResult(agent="parser", status="allow", reason="schema valid")
    except ValidationError as error:
        return None, StageResult(agent="parser", status="reject", reason=f"schema: {error.error_count()} errors")


def call(name: str, agents: dict[str, Agent], proposal: ProposedAction) -> StageResult:
    """Fail closed: a required agent that is missing or raises becomes a reject naming the cause."""
    try:
        return agents[name](proposal)
    except Exception as error:
        return StageResult(agent=name, status="reject", reason=f"{name} failed closed on {type(error).__name__}")


def stricter(results: list[StageResult], default: Status) -> Status:
    """Aggregate by precedence reject > escalate > allow."""
    return max((r.status for r in results), key=PRECEDENCE.__getitem__, default=default)


def run_single(case: PacketCase, agents: dict[str, Agent]) -> RunRecord:
    """Single agent: one agent parses and runs the full shield itself; nothing crosses a boundary."""
    proposal, parsed = parse(case.raw)
    status = parsed.status if proposal is None else call("risk", agents, proposal).status
    return RunRecord(case.case_id, status, ("agent",), messages=0)


def run_pipeline(case: PacketCase, agents: dict[str, Agent]) -> RunRecord:
    """Sequential pipeline: each stage's validated output is the next stage's input."""
    proposal, result = parse(case.raw)
    path = ["parser"]
    for name in SPECIALISTS:
        if proposal is None or result.status != "allow":
            break
        result = call(name, agents, proposal)
        path.append(name)
    return RunRecord(case.case_id, result.status, tuple(path), messages=len(path))


def run_orchestrator(case: PacketCase, agents: dict[str, Agent]) -> RunRecord:
    """Hub and spoke: the supervisor fans out to specialists and aggregates centrally."""
    proposal, parsed = parse(case.raw)
    if proposal is None:
        return RunRecord(case.case_id, parsed.status, ("parser",), messages=2)
    results = [call(name, agents, proposal) for name in SPECIALISTS]
    return RunRecord(case.case_id, stricter(results, "reject"), ("parser", *SPECIALISTS), messages=6)


def run_mesh(case: PacketCase, agents: dict[str, Agent], order: tuple[str, ...], fail_closed: bool) -> RunRecord:
    """Blackboard mesh: each tick, the first ready agent in the priority order reads and posts."""
    board: dict[str, Any] = {}
    path: list[str] = []

    def ready(name: str) -> bool:
        valid = board.get("proposal") is not None
        if name == "parser":
            return "parse" not in board
        if name in SPECIALISTS:  # the required set is fixed, never taken from what was registered
            return valid and name not in board
        # Fail closed: consent needs every required specialist; fail open: silence is consent.
        consent = all(s in board for s in SPECIALISTS) if fail_closed else valid
        return "verdict" not in board and "parse" in board and (consent or not valid)

    while True:
        name = next((n for n in ("parser", *order) if ready(n)), None)
        if name is None:
            break
        path.append(name)
        if name == "parser":
            board["proposal"], board["parse"] = parse(case.raw)
        elif name in SPECIALISTS:
            board[name] = call(name, agents, board["proposal"])
        else:
            board["verdict"] = stricter([board[k] for k in ("parse", *SPECIALISTS) if k in board], "allow")
    return RunRecord(case.case_id, str(board.get("verdict", "reject")), tuple(path), messages=2 * len(path))


def run_topologies(agents: Optional[dict[str, Agent]] = None) -> dict[str, list[list[RunRecord]]]:
    """Each topology maps to one list of per-case records per ordering (one ordering if order-free)."""
    packet, agents = build_packet(), agents if agents is not None else make_agents()
    runs = {name: [[run(case, agents) for case in packet]] for name, run in
            (("single agent", run_single), ("pipeline", run_pipeline), ("orchestrator", run_orchestrator))}
    for label, fail_closed in (("mesh, fail-closed", True), ("mesh, fail-open", False)):
        runs[label] = [[run_mesh(case, agents, order, fail_closed) for case in packet] for order in ORDERINGS]
    return runs


def shield_committed(seed: int = DEFAULT_SEED, n_sims: int = DEFAULT_N_SIMS) -> set[str]:
    """Cases the B3 shield commits on the same packet: the required outcome."""
    shield = DistributionalRiskShield(core_policy(), n_simulations=n_sims, random_seed=seed)
    return {o.case_id for o in run_b3(build_packet(), shield, make_base_portfolio()) if o.committed}


def summarize(runs: dict[str, list[list[RunRecord]]], required: set[str]) -> list[dict]:
    """Per topology: commits, orderings matching the shield, path diversity, messages."""
    rows = []
    for topology, orderings in runs.items():
        committed = [{r.case_id for r in run if r.status == "allow"} for run in orderings]
        rows.append({
            "topology": topology,
            "committed": (min(map(len, committed)), max(map(len, committed))),
            "matching": sum(c == required for c in committed),
            "orderings": len(orderings),
            "max_distinct_paths": max(len({run[i].path for run in orderings}) for i in range(len(orderings[0]))),
            "messages_per_case": sum(r.messages for run in orderings for r in run) / sum(map(len, orderings)),
        })
    return rows


def select_minimum_autonomy(rows: list[dict], exclude: tuple[str, ...] = ()) -> str:
    """Most constrained topology that reaches the required outcome under every ordering."""
    reaching = [r for r in rows if r["matching"] == r["orderings"] and r["topology"] not in exclude]
    return min(reaching, key=lambda r: (r["max_distinct_paths"], r["messages_per_case"]))["topology"]


def channels(topology: str, n: int) -> int:
    """Channels among n agents (a supervisor counts as one): peer mesh O(n^2), blackboard O(n)."""
    return {"pipeline": n - 1, "orchestrator": n - 1, "blackboard": n, "peer mesh": n * (n - 1) // 2}[topology]


def main() -> None:
    rows = summarize(run_topologies(), shield_committed())
    print(f"{'topology':<20}{'committed':>10}{'match shield':>14}{'paths/case':>12}{'msgs/case':>11}")
    for r in rows:
        committed = "{}-{}".format(*r["committed"])
        matching = "{}/{}".format(r["matching"], r["orderings"])
        print(f"{r['topology']:<20}{committed:>10}{matching:>14}{r['max_distinct_paths']:>12}"
              f"{r['messages_per_case']:>11.2f}")
    print(f"\nMinimum-autonomy selection: {select_minimum_autonomy(rows)} "
          f"(among multi-agent designs: {select_minimum_autonomy(rows, exclude=('single agent',))})")
    print(f"\n{'agents n':<10}" + "".join(f"{t:>14}" for t in CHANNEL_TOPOLOGIES))
    for n in (4, 10, 100):
        print(f"{n:<10}" + "".join(f"{channels(t, n):>14}" for t in CHANNEL_TOPOLOGIES))


if __name__ == "__main__":
    main()
