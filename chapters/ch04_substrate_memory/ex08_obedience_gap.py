"""Chapter 4, Shared Priors as Correlation: Proposition (LLM recommendation kernels and conditional
correlated equilibrium), Theorem (Existence of conditional correlated equilibria in finite agent games),
Definition (Obedience gap), and Example: two execution agents from the same model.

The fast/slow stag hunt of the example, with illustrative payoffs. A recommendation kernel is an equilibrium
object only when its obedience gap is zero: two mock agents sharing weights z coordinate and pass; agents with
separate weights and the same marginals fail. Linear programming finds a welfare-maximal and a
welfare-minimal point of the correlated-equilibrium polytope.
Run: python -m chapters.ch04_substrate_memory.ex08_obedience_gap
"""
from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import linprog

ACTIONS = ("fast", "slow")

# illustrative, not from the text: payoffs ordered r_S > r_F > 0 > r_LS as the example requires,
# the mock model's prior probability of patience, and the tolerance for an epsilon-equilibrium
R_S, R_F, R_LS = 4.0, 2.0, -3.0
PATIENCE_PRIOR = 0.6
NEAR_MIXED_P = 0.71  # an independent kernel close to the mixed Nash equilibrium (P(slow) = 5/7)
N_EPISODES = 20_000
SHARED_Z, SEPARATE_Z = 11, (12, 13)
EPSILON = 0.05


def stage_game(r_s: float, r_f: float, r_ls: float) -> tuple[np.ndarray, np.ndarray]:
    """u_1[a_1, a_2] and u_2[a_1, a_2]: u(slow, slow) = r_S, u(fast, .) = r_F, u(slow, fast) = r_LS."""
    u1 = np.array([[r_f, r_f], [r_ls, r_s]])  # rows: own action (fast, slow); columns: the other's
    return u1, u1.T


def pure_nash(u1: np.ndarray, u2: np.ndarray) -> list[tuple[str, str]]:
    """Pure-strategy Nash equilibria of the stage game."""
    return [(ACTIONS[a], ACTIONS[b]) for a, b in itertools.product(range(2), repeat=2)
            if u1[a, b] >= u1[:, b].max() and u2[a, b] >= u2[a, :].max()]


def risk_dominance_threshold(r_f: float, r_ls: float) -> float:
    """The r_S above which (slow, slow) risk-dominates (Harsanyi-Selten): r_S - r_F > r_F - r_LS."""
    return 2.0 * r_f - r_ls


def deviation_gains(q: np.ndarray, u1: np.ndarray, u2: np.ndarray) -> list[float]:
    """Each agent's sup over deviation rules delta_i: the best deviation per recommended action, summed."""
    if q.shape != u1.shape or np.any(q < 0) or not np.isclose(q.sum(), 1.0):
        raise ValueError("Q_s must be a probability distribution over joint actions")
    gains = []
    for u, joint in ((u1, q), (u2.T, q.T)):  # each agent seen as the row player
        gains.append(sum(max(joint[a] @ u[b] - joint[a] @ u[a] for b in range(len(u))) for a in range(len(u))))
    return [float(g) for g in gains]


def obedience_gap(q: np.ndarray, u1: np.ndarray, u2: np.ndarray) -> float:
    """Definition (Obedience gap): the maximum over agents of their deviation gains."""
    return max(deviation_gains(q, u1, u2))


def certify(q: np.ndarray, u1: np.ndarray, u2: np.ndarray) -> tuple[str, float]:
    """Label a kernel: CE, epsilon-CE, or not an equilibrium; a kernel that cannot be checked is not one."""
    try:
        gap = obedience_gap(q, u1, u2)
    except Exception as error:  # fail closed: no equilibrium label without a verified gap
        return f"not certified ({type(error).__name__})", float("nan")
    return ("CE" if gap <= 1e-12 else f"{EPSILON}-CE" if gap <= EPSILON else "not an equilibrium"), gap


def correlated_equilibrium(u1: np.ndarray, u2: np.ndarray, maximize_welfare: bool = True) -> np.ndarray:
    """Theorem (existence): the CE set is a nonempty polytope; return a welfare-extreme point by LP."""
    n = u1.shape[0]
    obedience = []
    for u, transposed in ((u1, False), (u2.T, True)):
        for a, b in itertools.permutations(range(n), 2):
            gain = np.zeros((n, n))
            gain[a] = u[b] - u[a]  # gain from playing b when recommended a
            obedience.append((gain.T if transposed else gain).ravel())
    welfare = (u1 + u2).ravel()
    result = linprog(-welfare if maximize_welfare else welfare, A_ub=obedience, b_ub=np.zeros(len(obedience)),
                     A_eq=[np.ones(n * n)], b_eq=[1.0], bounds=[(0.0, 1.0)] * (n * n), method="highs")
    if result.status != 0:
        raise RuntimeError(f"LP failed: {result.message}")
    return np.round(result.x, 12).reshape(n, n) + 0.0


class MockFoundationModel:
    """Mock LLM execution policy: weights z fix its draws; it plays slow when a draw is below its prior."""

    def __init__(self, z: int) -> None:
        self.z = z

    def actions(self, n: int) -> np.ndarray:
        """Action index (0 fast, 1 slow) in each of n episodes with the same public state s."""
        return (np.random.default_rng(self.z).random(n) < PATIENCE_PRIOR).astype(int)


def empirical_kernel(a1: np.ndarray, a2: np.ndarray) -> np.ndarray:
    """Joint action frequencies of two agents over the episodes."""
    q = np.zeros((2, 2))
    np.add.at(q, (a1, a2), 1.0)
    return q / len(a1)


def kernel_rows() -> list[dict[str, Any]]:
    """Each kernel's joint law, welfare, obedience gap and label."""
    u1, u2 = stage_game(R_S, R_F, R_LS)
    p, p_mixed = PATIENCE_PRIOR, (R_F - R_LS) / (R_S - R_LS)
    shared = MockFoundationModel(SHARED_Z).actions(N_EPISODES)
    first, second = (MockFoundationModel(z).actions(N_EPISODES) for z in SEPARATE_Z)
    kernels = {"correlated, P(slow) = p": np.diag([1 - p, p]),
               "independent, P(slow) = p": np.outer([1 - p, p], [1 - p, p]),
               "independent, mixed Nash": np.outer([1 - p_mixed, p_mixed], [1 - p_mixed, p_mixed]),
               f"independent, P(slow) = {NEAR_MIXED_P}": np.outer([1 - NEAR_MIXED_P, NEAR_MIXED_P],
                                                                  [1 - NEAR_MIXED_P, NEAR_MIXED_P]),
               "mock LLM, shared weights z": empirical_kernel(shared, shared),
               "mock LLM, separate weights": empirical_kernel(first, second),
               "LP, welfare-maximal CE": correlated_equilibrium(u1, u2, True),
               "LP, welfare-minimal CE": correlated_equilibrium(u1, u2, False)}
    rows = []
    for name, q in kernels.items():
        label, gap = certify(q, u1, u2)
        rows.append({"kernel": name, "P(slow,slow)": round(q[1, 1], 4), "P(fast,fast)": round(q[0, 0], 4),
                     "P(miscoordinate)": round(q[0, 1] + q[1, 0], 4),
                     "welfare": round(float((q * (u1 + u2)).sum()), 4), "gap": round(gap, 4), "label": label})
    return rows


def main() -> None:
    """Print the stage game's equilibria and the kernel table."""
    u1, u2 = stage_game(R_S, R_F, R_LS)
    print(f"Stage game (r_S, r_F, r_LS) = ({R_S}, {R_F}, {R_LS}); pure Nash: {pure_nash(u1, u2)}")
    print(f"(slow, slow) risk-dominates only if r_S > {risk_dominance_threshold(R_F, R_LS)}; here r_S = {R_S}")
    print(f"\nRecommendation kernels, p = {PATIENCE_PRIOR}, {N_EPISODES:,} mock episodes")
    print(pd.DataFrame(kernel_rows()).to_string(index=False))


if __name__ == "__main__":
    main()
