"""Chapter 4, Classical Pathologies, Quantified for LLMs: Information cascades; and the Example: excluding
information cascades (sealed submissions).

Sequential Bayesian analysts in the Bikhchandani-Hirshleifer-Welch model (coin flip on a tie), simulated
exactly. The probability that a cascade has formed after k observations matches 1 - (p(1-p))^floor(k/2),
not the expression printed in the text. Sealed submissions remove consensus visibility and every cascade:
in the terms of Proposition (Removal-based protocol exclusion), herding needs that message class (i), and
removing it leaves independent forecasts an equilibrium (ii).
Run: python -m chapters.ch04_substrate_memory.ex10_information_cascade
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# illustrative, not from the text
ACCURACIES = (0.6, 0.7, 0.9)
OBSERVATIONS = (1, 2, 3, 4, 6, 10)
N_ANALYSTS, N_SEQUENCES, SEED = 11, 40_000, 2026
PROTOCOL_ACCURACY = 0.7
TIE_TOL = 1e-9


def cascade_bound_as_printed(p: float, k: int) -> float:
    """The text's lower bound on the cascade probability by observation k: 1 - (1 - p(1-p))^k."""
    return 1.0 - (1.0 - p * (1.0 - p)) ** k


def cascade_probability_bhw(p: float, k: int) -> float:
    """Bikhchandani-Hirshleifer-Welch: a cascade has formed after k actions w.p. 1 - (p(1-p))^floor(k/2)."""
    return 1.0 - (p * (1.0 - p)) ** (k // 2)


def _adopt_prob(log_odds: np.ndarray) -> np.ndarray:
    """Adopt when the posterior favours it, reject when it does not, flip a coin on a tie."""
    return np.where(log_odds > TIE_TOL, 1.0, np.where(log_odds < -TIE_TOL, 0.0, 0.5))


def simulate(p: float, visible: bool, n_analysts: int = N_ANALYSTS, n_seq: int = N_SEQUENCES,
             seed: int = SEED) -> dict[str, Any]:
    """Run n_seq sequences of analysts; with `visible`, each sees every earlier action."""
    if not 0.5 < p < 1.0:
        raise ValueError(f"signal accuracy p = {p} must lie in (0.5, 1) for the signal to be informative")
    rng = np.random.default_rng(seed)
    truth = rng.random(n_seq) < 0.5  # True: adopting is correct
    signal = np.where(rng.random((n_seq, n_analysts)) < p, truth[:, None], ~truth[:, None])
    coin = rng.random((n_seq, n_analysts)) < 0.5
    unit = np.log(p / (1.0 - p))  # log-likelihood ratio of one private signal
    public = np.zeros(n_seq)  # public log-odds that adopting is correct, from the visible actions
    actions = np.zeros((n_seq, n_analysts), dtype=bool)
    formed_after, herd = np.full(n_seq, np.inf), np.full(n_seq, -1.0)
    for t in range(n_analysts):
        posterior = (public if visible else 0.0) + np.where(signal[:, t], unit, -unit)
        actions[:, t] = np.where(np.abs(posterior) <= TIE_TOL, coin[:, t], posterior > 0)
        if not visible:
            continue
        up, down = _adopt_prob(public + unit), _adopt_prob(public - unit)
        adopt_if_right, adopt_if_wrong = p * up + (1 - p) * down, (1 - p) * up + p * down
        like_right = np.where(actions[:, t], adopt_if_right, 1 - adopt_if_right)
        like_wrong = np.where(actions[:, t], adopt_if_wrong, 1 - adopt_if_wrong)
        public = public + np.log(like_right / like_wrong)  # Bayes; zero once a cascade has formed
        nxt_up, nxt_down = _adopt_prob(public + unit), _adopt_prob(public - unit)
        newly = (nxt_up == nxt_down) & np.isinf(formed_after)  # the next action ignores its own signal
        formed_after[newly], herd[newly] = t + 1, nxt_up[newly]
    majority = actions.sum(axis=1) > n_analysts / 2
    wrong = (herd >= 0) & ((herd == 1) != truth)
    return {"formed_after": formed_after, "wrong_cascade": float(np.mean(wrong)),
            "ignored_own_signal": float(np.mean(actions != signal)),
            "majority_correct": float(np.mean(majority == truth))}


def bound_rows() -> list[dict[str, Any]]:
    """Simulated cascade probability against the BHW formula and the printed expression."""
    rows = []
    for p in ACCURACIES:
        formed = simulate(p, visible=True)["formed_after"]
        for k in OBSERVATIONS:
            rows.append({"p": p, "k": k, "simulated": round(float(np.mean(formed <= k)), 4),
                         "BHW": round(cascade_probability_bhw(p, k), 4),
                         "text_as_printed": round(cascade_bound_as_printed(p, k), 4)})
    return rows


def protocol_rows(p: float = PROTOCOL_ACCURACY) -> list[dict[str, Any]]:
    """Consensus visible against sealed submissions: the cascade, its errors, and the aggregate forecast."""
    rows = []
    for name, visible in (("consensus visible", True), ("sealed submissions", False)):
        run = simulate(p, visible)
        cascade = float(np.mean(np.isfinite(run["formed_after"])))
        rows.append({"protocol": name, "P(cascade)": round(cascade, 4),
                     "P(wrong cascade)": round(run["wrong_cascade"], 4),
                     "ignored own signal": round(run["ignored_own_signal"], 4),
                     "majority correct": round(run["majority_correct"], 4)})
    return rows


def main() -> None:
    """Print the bound comparison and the protocol comparison."""
    print(f"P(cascade formed after k observations), {N_SEQUENCES:,} simulated sequences per p")
    print(pd.DataFrame(bound_rows()).to_string(index=False))
    print(f"\n{N_ANALYSTS} analysts, signal accuracy p = {PROTOCOL_ACCURACY}")
    print(pd.DataFrame(protocol_rows()).to_string(index=False))


if __name__ == "__main__":
    main()
