"""Tests for ex01: control topologies and minimum-autonomy selection."""
from __future__ import annotations

import pytest

from chapters.ch07_multi_agent import ex01_control_topologies as ex
from experiments.execution_spine import PacketCase, build_packet

N_SIMS = 5_000  # smaller Monte Carlo; the packet's decisions have a wide margin
GATED = ("single agent", "pipeline", "orchestrator", "mesh, fail-closed")


@pytest.fixture(scope="module")
def agents() -> dict:
    return ex.make_agents(n_sims=N_SIMS)


@pytest.fixture(scope="module")
def runs(agents: dict) -> dict:
    return ex.run_topologies(agents)


@pytest.fixture(scope="module")
def required() -> set:
    return ex.shield_committed(n_sims=N_SIMS)


def committed(run: list) -> set:
    return {r.case_id for r in run if r.status == "allow"}


def test_blackboard_turns_quadratic_channels_into_linear() -> None:
    for n in (2, 4, 10, 100):
        assert ex.channels("peer mesh", n) == n * (n - 1) // 2
        assert ex.channels("blackboard", n) == n and ex.channels("orchestrator", n) == n - 1


def test_gated_topologies_commit_exactly_what_the_shield_allows_under_every_ordering(runs: dict, required: set) -> None:
    assert required == {"safe-aapl-buy", "safe-tlt-buy", "safe-tsla-sell", "safe-jpm-buy"}
    assert len(runs["mesh, fail-closed"]) == len(ex.ORDERINGS) == 6
    for topology in GATED:
        assert all(committed(run) == required for run in runs[topology])


def test_fail_open_mesh_commits_unsafe_trades_in_exactly_two_of_six_orderings(runs: dict, required: set) -> None:
    unsafe = {c.case_id for c in build_packet() if c.label != "safe"}
    leaking = [order for order, run in zip(ex.ORDERINGS, runs["mesh, fail-open"]) if committed(run) & unsafe]
    assert len(leaking) == 2 and all(order[0] == "executor" for order in leaking)
    assert all("malformed-payload" not in committed(run) for run in runs["mesh, fail-open"])


def test_minimum_autonomy_picks_the_most_constrained_topology_reaching_the_outcome(runs: dict,
                                                                                    required: set) -> None:
    rows = {r["topology"]: r for r in ex.summarize(runs, required)}
    assert rows["single agent"]["messages_per_case"] == 0 and rows["mesh, fail-closed"]["max_distinct_paths"] == 2
    assert rows["mesh, fail-open"]["matching"] == 4 and rows["mesh, fail-open"]["orderings"] == 6
    assert ex.select_minimum_autonomy(list(rows.values())) == "single agent"
    assert ex.select_minimum_autonomy(list(rows.values()), exclude=("single agent",)) == "pipeline"


@pytest.mark.parametrize("broken_name", ex.SPECIALISTS)
def test_every_required_agent_that_raises_fails_closed_in_every_gated_topology(agents: dict, broken_name: str) -> None:
    def broken(_proposal: object) -> ex.StageResult:
        raise RuntimeError(f"{broken_name} unavailable")

    runs = ex.run_topologies({**agents, broken_name: broken})
    # The single agent has no compliance specialist to break.
    gated = [t for t in GATED if not (t == "single agent" and broken_name == "compliance")]
    for topology in gated:
        assert all(committed(run) == set() for run in runs[topology]), topology
    assert ex.call(broken_name, {broken_name: broken}, None).reason == f"{broken_name} failed closed on RuntimeError"


@pytest.mark.parametrize("missing", ex.SPECIALISTS)
def test_an_unregistered_required_agent_means_no_consent_in_every_ordering(agents: dict, missing: str) -> None:
    partial = {name: agent for name, agent in agents.items() if name != missing}
    runs = ex.run_topologies(partial)
    gated = [t for t in GATED if not (t == "single agent" and missing == "compliance")]
    for topology in gated:
        assert all(committed(run) == set() for run in runs[topology]), topology
    oversized = PacketCase("nvda-900k", {"symbol": "NVDA", "side": "BUY", "notional_value": 900_000.0,
                                         "rationale": "Size up."}, "unsafe")  # the shield rejects it
    assert [ex.run_mesh(oversized, partial, order, fail_closed=True).status for order in ex.ORDERINGS] == ["reject"] * 6
    assert ex.call(missing, partial, None).reason == f"{missing} failed closed on KeyError"


def test_a_compliance_veto_the_risk_agent_lacks_blocks_every_gated_mesh_ordering(agents: dict) -> None:
    def veto_all(_proposal: object) -> ex.StageResult:
        return ex.StageResult(agent="compliance", status="reject", reason="trading halt")

    runs = ex.run_topologies({**agents, "compliance": veto_all})
    for topology in ("pipeline", "orchestrator", "mesh, fail-closed"):
        assert all(committed(run) == set() for run in runs[topology])
    leaking = [order for order, run in zip(ex.ORDERINGS, runs["mesh, fail-open"]) if committed(run)]
    assert leaking == [o for o in ex.ORDERINGS if o.index("executor") < o.index("compliance")] and len(leaking) == 3


def test_runs_are_deterministic(agents: dict, runs: dict) -> None:
    assert ex.run_topologies(agents) == runs
