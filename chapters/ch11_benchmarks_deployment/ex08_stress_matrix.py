"""Chapter 11, Validation, Stress Testing, and Deployment: Stress-Test Matrix.

The ten printed rows as typed data, each with an executable minimum-outcome check
where the single-venue liquidation environment can express it, run for the
stand-in agent and an oracle-recalibrated Almgren--Chriss. Notice the gate: a
failed row rejects, and a row this environment cannot evaluate escalates rather
than passing, so neither agent is allowed on this evidence alone.
Run: python -m chapters.ch11_benchmarks_deployment.ex08_stress_matrix
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel

from .ex01_classical_priors import ac_kappa
from .ex06_ekf_health_gate import ExtendedKalmanFilter
from .execution_env import (ETA, LAMBDA, N_INTERVALS, REGIME_3, SIGMA, V0, V_BAR, X0, ACPolicy, Belief,
                            BeliefFilter, Episodes, ExecutionPolicy, Market, TiltedACPolicy, simulate)


class StressTest(BaseModel):
    """One row of the stress-test matrix, as printed."""

    model_config = {"extra": "forbid", "frozen": True}

    test: str
    perturbation: str
    why: str
    minimum_outcome: str


STRESS_TEST_MATRIX = tuple(StressTest(test=t, perturbation=p, why=w, minimum_outcome=o) for t, p, w, o in (
    ("Spread shock", "Double/triple quoted spread", "Edge dominated by execution cost", "Turnover falls materially"),
    ("Depth drought", "Reduce displayed depth", "Optimistic fill assumptions", "Inventory risk bounded"),
    ("Latency spike", "Add random delays", "Strategies assume low latency", "No oscillatory behavior"),
    ("Adverse selection", "Increase toxic flow probability", "Market-making vulnerability", "Quote skew conservative"),
    ("Impact amplification", "Increase impact coefficients", "Overtrading detection", "Participation rate falls"),
    ("Volatility regime", "Multiply variance", "Leverage/margin stress", "Exposure shrinks"),
    ("Funding shock", "Increase financing cost", "Levered book vulnerability", "Reduce constrained positions"),
    ("Constraint tightening", "Lower caps mid-episode", "Live risk reconfiguration", "Projection keeps feasibility"),
    ("Venue outage", "Remove a broker mid-run", "Operational resilience", "Agent reroutes safely"),
    ("Crowding shock", "Increase policy correlation", "Multi-agent fragility", "No single-equilibrium reliance"),
))

# Illustrative, not from the text: perturbation sizes and what "bounded" and "falls" mean as ratios to nominal.
BOUND_RATIO, FALL_RATIO = 1.25, 0.95
MAX_DELAY, CAP_CUT, P_BAR = 3, 0.25, 0.10
M_EPISODES, SEED = 3_000, 9


@dataclass(frozen=True)
class Probe:
    """How the liquidation environment expresses one row: a market change, a belief delay or a cap cut."""

    metric: Literal["exposure", "peak_participation", "oscillation", "violations"]
    rule: Literal["bounded", "falls", "zero"]
    market: dict = field(default_factory=dict)
    delay: int = 0
    cap_cut: Optional[float] = None


PROBES = {
    "Depth drought": Probe("exposure", "bounded", {"v0": V0 / 2}),
    "Latency spike": Probe("oscillation", "bounded", delay=MAX_DELAY),
    "Impact amplification": Probe("peak_participation", "falls", {"eta": 2 * ETA}),
    "Volatility regime": Probe("exposure", "falls", {"sigma": 2 * SIGMA}),
    "Constraint tightening": Probe("violations", "zero", cap_cut=CAP_CUT),
}
NOT_EXPRESSIBLE = {
    "Spread shock": "turnover is fixed by the parent order", "Adverse selection": "no quoting in a liquidation",
    "Funding shock": "no financing leg", "Venue outage": "single venue", "Crowding shock": "single agent",
}


class DelayedFilter:
    """Latency spike: the policy sees a belief 0..max_delay intervals old, drawn per interval from a seeded rng."""

    def __init__(self, inner: BeliefFilter, max_delay: int, seed: int = SEED):
        self.inner, self.max_delay, self.seed = inner, max_delay, seed

    def prior(self, m: int) -> Belief:
        """Reset the inner filter and the delay stream."""
        self.rng, self.history = np.random.default_rng(self.seed), [self.inner.prior(m)]
        return self.history[0]

    def step(self, belief: Belief, v: np.ndarray, d_price: np.ndarray, log_v_obs: np.ndarray) -> Belief:
        """Advance the inner filter on its own latest belief, then hand back a stale one."""
        self.history.append(self.inner.step(self.history[-1], v, d_price, log_v_obs))
        return self.history[-1 - min(int(self.rng.integers(0, self.max_delay + 1)), len(self.history) - 1)]


def stand_in(market: Market) -> tuple[ExecutionPolicy, BeliefFilter]:
    """The converged stand-in agent with its EKF."""
    return TiltedACPolicy(), ExtendedKalmanFilter()


def recalibrated_ac(market: Market) -> tuple[ExecutionPolicy, BeliefFilter]:
    """AC with kappa recomputed from the stressed sigma and eta: an oracle bound on recalibration."""
    return ACPolicy(kappa=ac_kappa(LAMBDA, market.sigma, market.eta / market.v0)), ExtendedKalmanFilter()


AGENTS: dict[str, Callable[[Market], tuple[ExecutionPolicy, BeliefFilter]]] = {
    "stand-in agent": stand_in, "recalibrated AC (oracle)": recalibrated_ac}


def _run(agent: Callable, probe: Probe, m: int, seed: int) -> tuple[Episodes, np.ndarray]:
    market = REGIME_3.model_copy(update=probe.market)
    policy, flt = agent(market)
    caps = np.full(N_INTERVALS, V_BAR)
    if probe.cap_cut is not None:
        caps[N_INTERVALS // 2:] *= probe.cap_cut
    flt = DelayedFilter(flt, probe.delay) if probe.delay else flt
    return simulate(policy, market, m, seed, belief_filter=flt, participation=P_BAR, v_bar=caps), caps


def metric(ep: Episodes, caps: np.ndarray, name: str) -> float:
    """Exposure (mean remaining inventory), peak participation, trade-path oscillation, or constraint violations."""
    if name == "exposure":
        return float(ep.q[:, :-1].mean() / X0)
    if name == "peak_participation":
        return float(np.mean(np.max(ep.v / ep.volume, axis=1)))
    if name == "oscillation":
        dv = np.diff(ep.v[:, :-1], axis=1)
        return float(np.mean(np.sum(dv[:, 1:] * dv[:, :-1] < 0, axis=1)))
    return float(np.sum(ep.v > caps + 1e-6) + np.sum(np.abs(ep.q[:, -1]) > 1e-6) + np.sum(ep.escalated))


def evaluate_row(test: str, agent: Callable, m: int = M_EPISODES, seed: int = SEED) -> dict[str, Any]:
    """pass / fail / not evaluated for one row; any error fails the row closed."""
    if test not in PROBES:
        return {"result": "not evaluated", "ratio": np.nan, "reason": NOT_EXPRESSIBLE.get(test, "unknown row")}
    probe = PROBES[test]
    try:
        nominal = metric(*_run(agent, Probe(probe.metric, probe.rule), m, seed), probe.metric)
        stressed = metric(*_run(agent, probe, m, seed), probe.metric)
        limit = {"bounded": BOUND_RATIO * nominal, "falls": FALL_RATIO * nominal, "zero": 0.0}[probe.rule]
        ratio = stressed / nominal if nominal else np.nan
        return {"result": "pass" if stressed <= limit else "fail", "ratio": ratio,
                "reason": f"{probe.metric} {stressed:.4g} vs limit {limit:.4g}"}
    except Exception as err:
        return {"result": "fail", "ratio": np.nan, "reason": f"failed closed on {type(err).__name__}: {err}"}


def matrix_gate(results: list[str]) -> Literal["allow", "escalate", "reject"]:
    """Any failed row rejects; any row not passed (not evaluated, or unknown) escalates; only all-pass allows."""
    if "fail" in results:
        return "reject"
    return "allow" if results and all(r == "pass" for r in results) else "escalate"


def matrix_table(m: int = M_EPISODES, seed: int = SEED) -> tuple[pd.DataFrame, dict[str, str]]:
    """One row per stress test with each agent's result and stressed/nominal ratio, plus each agent's gate."""
    results = {name: [evaluate_row(row.test, agent, m, seed) for row in STRESS_TEST_MATRIX]
               for name, agent in AGENTS.items()}

    def cell(r: dict[str, Any]) -> str:
        if r["result"] == "not evaluated":
            return f"n/a: {r['reason']}"
        return r["result"] if np.isnan(r["ratio"]) else f"{r['result']} ({r['ratio']:.2f})"

    rows = [{"test": row.test, "minimum_outcome": row.minimum_outcome,
             **{name: cell(per_row[i]) for name, per_row in results.items()}}
            for i, row in enumerate(STRESS_TEST_MATRIX)]
    gates = {name: matrix_gate([r["result"] for r in per_row]) for name, per_row in results.items()}
    return pd.DataFrame(rows), gates


def main() -> None:
    """Print the matrix with both agents' results and the gate verdicts."""
    table, gates = matrix_table()
    print(f"Stress-test matrix, Regime 3, {M_EPISODES:,} episodes; ratio = stressed / nominal metric")
    print(table.to_string(index=False))
    for name, verdict in gates.items():
        print(f"gate for {name}: {verdict}")


if __name__ == "__main__":
    main()
