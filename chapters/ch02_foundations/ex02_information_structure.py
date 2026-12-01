"""Chapter 2, Information Structures in Finance: Proposition (Value of information, Blackwell order).

Role-indexed views F_t^k of the spine's book (Definition, Finance information structure), then an
exact check that a garbled experiment never raises one agent's maximal expected utility.
Extension (the paragraph after the Proposition): a misaligned agent whose extra information raises
its own proxy payoff but lowers the principal's.
Run: python -m chapters.ch02_foundations.ex02_information_structure
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel

from agentic_spine import PortfolioState, make_base_portfolio

SEED = 20260131
N_RANDOM_CHECKS = 1_000

# illustrative, not from the text: which PortfolioState fields each role may read, and its
# reporting lag in days (rights and latency are both part of F_t^k)
INFORMATION_STRUCTURE: dict[str, tuple[frozenset[str], int]] = {
    "portfolio_optimizer": (frozenset({"symbols", "current_exposure", "covariance_matrix", "current_value"}), 0),
    "risk_reporting": (frozenset({"symbols", "current_exposure", "current_value"}), 1),
    "sales_assistant": (frozenset({"current_value", "notes"}), 1),
}

# illustrative, not from the text: a liquidity regime X in {calm, stressed}, trade sizes
# {small, medium, large}, a signal of accuracy 0.85 and a feed that flips it with probability 0.2
PRIOR = np.array([0.7, 0.3])
SIZE_UTILITY = np.array([[1.0, 0.5], [2.0, -1.0], [3.0, -4.0]])  # rows: actions, columns: states
E1 = np.array([[0.85, 0.15], [0.15, 0.85]])  # rows: states, columns: signals
K_FLIP = np.array([[0.8, 0.2], [0.2, 0.8]])

# illustrative, not from the text: an execution agent scored on fill speed. States are calm,
# client-sensitive, stressed; actions hold / work aggressively. The scorecard rewards aggression
# when the client is sensitive; the principal pays for the leakage.
WELFARE_PRIOR = np.full(3, 1.0 / 3.0)
AGENT_PROXY = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, -3.0]])
PRINCIPAL = np.array([[0.0, 0.0, 0.0], [1.0, -4.0, -3.0]])


class RoleView(BaseModel):
    """What role k may see at time t: the fields of F_t^k, or an explicit denial."""

    model_config = {"extra": "forbid"}

    role: str
    t: int
    granted: bool
    as_of: int
    fields: dict[str, Any]
    reason: str


def observe(role: str, t: int, states: list[PortfolioState]) -> RoleView:
    """The view of role k at t: allowed fields of the state at t - lag; anything else is denied."""
    if role not in INFORMATION_STRUCTURE:
        return RoleView(role=role, t=t, granted=False, as_of=-1, fields={}, reason="denied: unknown role")
    try:
        allowed, lag = INFORMATION_STRUCTURE[role]
        if t - lag < 0:
            return RoleView(role=role, t=t, granted=False, as_of=-1, fields={}, reason="no data as of t - lag")
        snapshot = states[t - lag].model_dump()
        return RoleView(role=role, t=t, granted=True, as_of=t - lag,
                        fields={k: snapshot[k] for k in sorted(allowed)}, reason="granted")
    except Exception as error:  # fail closed: an unknown role or a broken store reveals nothing
        return RoleView(role=role, t=t, granted=False, as_of=-1, fields={},
                        reason=f"denied on {type(error).__name__}")


def bayes_rule(prior: np.ndarray, experiment: np.ndarray, utility: np.ndarray) -> np.ndarray:
    """The decision rule delta(y) maximising expected utility; ties go to the first action."""
    joint = prior[:, None] * experiment  # P(X = x, Y = y)
    return np.argmax(utility @ joint, axis=0)


def payoff(rule: np.ndarray, prior: np.ndarray, experiment: np.ndarray, utility: np.ndarray) -> float:
    """E[u(delta(Y), X)] for a deterministic rule delta."""
    joint = prior[:, None] * experiment
    return float(sum(utility[rule[y], :] @ joint[:, y] for y in range(experiment.shape[1])))


def value(prior: np.ndarray, experiment: np.ndarray, utility: np.ndarray) -> float:
    """sup over delta: Y -> Delta(A) of E[u(a, X)]; a deterministic Bayes rule attains it."""
    return payoff(bayes_rule(prior, experiment, utility), prior, experiment, utility)


def random_stochastic(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
    """A random row-stochastic matrix (a Markov kernel on finite sets)."""
    return rng.dirichlet(np.ones(cols), size=rows)


def blackwell_violations(n: int = N_RANDOM_CHECKS, seed: int = SEED) -> int:
    """Count random (prior, E1, K, u) with V(E1 K) > V(E1); the proposition says zero."""
    rng = np.random.default_rng(seed)
    violations = 0
    for _ in range(n):
        nx, ny1, ny2, na = rng.integers(2, 6, size=4)
        prior, e1 = rng.dirichlet(np.ones(nx)), random_stochastic(rng, nx, ny1)
        garbled, utility = e1 @ random_stochastic(rng, ny1, ny2), rng.normal(size=(na, nx))
        violations += value(prior, garbled, utility) > value(prior, e1, utility) + 1e-12
    return int(violations)


def misaligned_agent_table() -> pd.DataFrame:
    """Extension: agent proxy value and principal welfare when the agent picks its own Bayes rule."""
    rows = []
    for label, experiment in (("uninformative", np.ones((3, 1))), ("full information", np.eye(3))):
        rule = bayes_rule(WELFARE_PRIOR, experiment, AGENT_PROXY)
        rows.append({"experiment": label, "agent rule": ",".join("aggressive" if a else "hold" for a in rule),
                     "agent proxy V": payoff(rule, WELFARE_PRIOR, experiment, AGENT_PROXY),
                     "principal welfare": payoff(rule, WELFARE_PRIOR, experiment, PRINCIPAL)})
    return pd.DataFrame(rows)


def book_states() -> list[PortfolioState]:
    """Two end-of-day states of the spine's book: day 0, and day 1 after buying AAPL."""
    day0 = make_base_portfolio()
    exposure = {**day0.current_exposure, "AAPL": day0.current_exposure["AAPL"] + 100_000.0}
    return [day0, day0.model_copy(update={"current_exposure": exposure})]


def main() -> None:
    states = book_states()
    print("Finance information structure F_t^k at t = 1")
    for role in [*INFORMATION_STRUCTURE, "vendor_model"]:
        view = observe(role, 1, states)
        aapl = view.fields.get("current_exposure", {}).get("AAPL")
        print(f"  {role:<20} {view.reason:<20} as_of={view.as_of:>2}  fields={sorted(view.fields)}"
              + (f"  AAPL={aapl:,.0f}" if aapl is not None else ""))
    garbled = E1 @ K_FLIP
    print("\nBlackwell order on one decision problem (V = max expected utility)")
    print(f"  V(E1) = {value(PRIOR, E1, SIZE_UTILITY):.4f}   V(E1 K) = {value(PRIOR, garbled, SIZE_UTILITY):.4f}"
          f"   V(no signal) = {value(PRIOR, np.ones((2, 1)), SIZE_UTILITY):.4f}")
    print(f"  random (prior, E1, K, u) checks: {N_RANDOM_CHECKS}, violations: {blackwell_violations()}")
    print("\nMore information for one misaligned agent, less welfare for the principal")
    print(misaligned_agent_table().to_string(index=False, float_format="{:+.4f}".format))


if __name__ == "__main__":
    main()
