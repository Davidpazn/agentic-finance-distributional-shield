"""Chapter 2, Conformal Calibration and the Deterministic Boundary: Proposition (Adaptive conformal calibration is statistical, not juridical) (prop:adaptive-conformal-layer).

A size forecaster built from client history gives a conformal set over size buckets, recalibrated
online with the printed adaptive update; a mock LLM reads the size from the ticket text. The
commitment rule executes the reading only if it lies in A(H_t), the spine's shield, and in the
independent forecaster's conformal set (Final note, Deployment rule): the conformal layer can only
tighten the shield, never make an action admissible. The update restores long-run coverage after
regime shifts that break a static calibration, not conditional coverage: coverage dips just after
each switch into stress, and conditioning on client type and size, large orders from new clients
stay under-covered.
Run: python -m chapters.ch02_foundations.ex10_adaptive_conformal
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import numpy as np
import pandas as pd

from agentic_spine import DistributionalRiskShield, ProposedAction, core_policy, make_base_portfolio

SEED, N_TICKETS, N_SIMS = 20260131, 6_000, 2_000

# illustrative, not from the text: the target miscoverage alpha and the step eta of the adaptive
# update; the calibration window; regimes alternating every BLOCK tickets, with the first ONSET tickets
# of each stressed block reported apart; the client base, the share
# of new clients and how often a client keeps to its usual size (calm, stressed); the forecaster's
# confidence and base rates; the mock LLM's reading accuracy (calm, stressed); bucket notionals and
# the symbols tickets name (GME is on the spine's restricted list)
ALPHA, ETA_STEP, WINDOW, BLOCK, ONSET = 0.10, 0.01, 300, 1_000, 50
N_CLIENTS, P_NEW, KEEP_HABIT = 60, 0.25, (0.88, 0.60)
HABIT_PROB, BASE_RATES = 0.88, np.array([0.50, 0.35, 0.15])
READ_ACCURACY = (0.92, 0.80)
BUCKETS = {"small": 100_000.0, "medium": 400_000.0, "large": 1_200_000.0}
SYMBOLS, SYMBOL_WEIGHTS = ("AAPL", "MSFT", "TSLA", "GME"), (0.40, 0.30, 0.25, 0.05)


def tickets(n: int = N_TICKETS, seed: int = SEED) -> pd.DataFrame:
    """Synthetic tickets: client (opaque id), whether it is new, the regime, the size meant, the symbol,
    and the size forecaster's probabilities from the client's history (base rates for new clients)."""
    rng = np.random.default_rng(seed)
    habit = rng.integers(0, len(BUCKETS), N_CLIENTS)
    stressed, new = (np.arange(n) // BLOCK) % 2 == 1, rng.random(n) < P_NEW
    client, size, forecast = rng.integers(0, N_CLIENTS, n), np.empty(n, dtype=int), np.empty((n, len(BUCKETS)))
    for t in range(n):
        h = habit[client[t]]
        if new[t]:
            size[t], forecast[t] = rng.choice(len(BUCKETS), p=BASE_RATES), BASE_RATES
            continue
        keep = KEEP_HABIT[int(stressed[t])]
        size[t] = h if rng.random() < keep else int(rng.choice([b for b in range(len(BUCKETS)) if b != h]))
        forecast[t] = np.full(len(BUCKETS), (1.0 - HABIT_PROB) / (len(BUCKETS) - 1))
        forecast[t, h] = HABIT_PROB
    return pd.DataFrame({"client": [f"client-{c:04x}" for c in client], "new": new, "stressed": stressed,
                         "size": size, "symbol": rng.choice(SYMBOLS, n, p=SYMBOL_WEIGHTS), "forecast": list(forecast)})


class MockLLMSizeReader:
    """Mock LLM that reads the size bucket from a ticket's text, less reliably in stressed markets."""

    def __init__(self, seed: int = SEED + 1) -> None:
        self._rng = np.random.default_rng(seed)

    def read(self, true_size: int, stressed: bool) -> int:
        """The bucket the mock LLM proposes."""
        if self._rng.random() < READ_ACCURACY[int(stressed)]:
            return true_size
        return int(self._rng.choice([b for b in range(len(BUCKETS)) if b != true_size]))


def conformal_set(probs: np.ndarray, past_scores: np.ndarray, alpha: float) -> np.ndarray:
    """C_t(alpha): buckets whose score 1 - p is at most the ceil((n + 1)(1 - alpha))-th smallest past score
    (every bucket when that rank exceeds n). alpha >= 1 gives none, and so do no past scores (fail closed)."""
    if len(past_scores) == 0 or alpha >= 1.0:
        return np.zeros(len(probs), dtype=bool)
    n, rank = len(past_scores), math.ceil((len(past_scores) + 1) * (1.0 - alpha))
    if alpha <= 0.0 or rank > n:
        return np.ones(len(probs), dtype=bool)
    return (1.0 - probs) <= np.sort(past_scores)[rank - 1]


def next_alpha(alpha_t: float, missed: bool, target: float = ALPHA, step: float = ETA_STEP) -> float:
    """alpha_{t+1} = Pi_[0,1](alpha_t + eta (alpha - 1{S_t not in C_t(alpha_t)})), as printed."""
    return min(1.0, max(0.0, alpha_t + step * (target - float(missed))))


@lru_cache(maxsize=None)
def shield_allows(symbol: str, bucket: int) -> bool:
    """a in A(H_t): the spine's shield on the base book (each ticket is judged on its own)."""
    proposal = ProposedAction(symbol=symbol, side="BUY", notional_value=list(BUCKETS.values())[bucket],
                              rationale="mock LLM size reading")
    shield = DistributionalRiskShield(core_policy(), n_simulations=N_SIMS, random_seed=SEED)
    return shield.evaluate(proposal, make_base_portfolio()).status == "allow"


def run(adaptive: bool = True, rolling: Optional[bool] = None) -> pd.DataFrame:
    """One row per ticket after the warm-up window: coverage, set size and the commitment decision.
    adaptive applies the printed update; rolling recalibrates on the last WINDOW scores instead of the
    first (calm) WINDOW, and defaults to adaptive."""
    rolling = adaptive if rolling is None else rolling
    book, reader = tickets(), MockLLMSizeReader()
    forecast = np.stack(book.forecast.to_numpy())
    scores = 1.0 - forecast[np.arange(len(book)), book["size"]]
    alpha, rows = ALPHA, []
    for t in range(WINDOW, len(book)):
        past, errors = scores[t - WINDOW:t] if rolling else scores[:WINDOW], []
        try:
            in_set = conformal_set(forecast[t], past, alpha)
        except Exception as error:  # fail closed: a broken calibration layer admits nothing
            in_set, errors = np.zeros(len(BUCKETS), dtype=bool), [f"calibration: {type(error).__name__}"]
        size, reading = int(book["size"][t]), reader.read(int(book["size"][t]), bool(book.stressed[t]))
        try:
            allowed = shield_allows(book.symbol[t], reading)
        except Exception as error:  # fail closed: a shield check that cannot run denies
            allowed, errors = False, errors + [f"shield: {type(error).__name__}"]
        covered = bool(in_set[size])
        rows.append({"t": t, "alpha_t": alpha, "stressed": book.stressed[t], "new": book.new[t], "size": size, "covered": covered,
                     "set_size": int(in_set.sum()), "reading_in_set": bool(in_set[reading]), "shield_allows": allowed,
                     "executed": allowed and bool(in_set[reading]), "reading_correct": reading == size,
                     "error": "; ".join(errors)})
        alpha = next_alpha(alpha, not covered) if adaptive else alpha
    return pd.DataFrame(rows)


LAYERS = {"static split conformal": (False, False), "printed update, calm window": (True, False),
          "rolling window, fixed alpha": (False, True), "printed update, rolling window": (True, True)}


def coverage_table(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Marginal coverage; by regime, at stress onset and by client type; large orders from new clients; set size."""
    def summary(frame: pd.DataFrame) -> dict[str, float]:
        c, large_new = frame.covered, frame.new & (frame["size"] == len(BUCKETS) - 1)
        onset = frame.stressed & (frame.t % BLOCK < ONSET)
        return {"marginal": c.mean(), "calm": c[~frame.stressed].mean(), "stressed": c[frame.stressed].mean(),
                "stress onset": c[onset].mean(), "established": c[~frame.new].mean(), "new": c[frame.new].mean(),
                "large, new": c[large_new].mean(), "set size": frame.set_size.mean()}
    return pd.DataFrame([{"layer": label, **summary(frame)} for label, frame in frames.items()])


def commitment_counts(frame: pd.DataFrame) -> dict[str, int]:
    """What the commitment rule (a in A(H_t) and in C_t) does with each mock LLM reading."""
    return {"readings": len(frame), "shield allows": int(frame.shield_allows.sum()),
            "in conformal set": int(frame.reading_in_set.sum()), "executed": int(frame.executed.sum()),
            "in set, refused by the shield": int((frame.reading_in_set & ~frame.shield_allows).sum()),
            "wrong size, shield alone": int((frame.shield_allows & ~frame.reading_correct).sum()),
            "wrong size, shield and set": int((frame.executed & ~frame.reading_correct).sum()),
            "right size, held back by the set": int((frame.shield_allows & frame.reading_correct & ~frame.reading_in_set).sum())}


def main() -> None:
    frames = {label: run(adaptive, rolling) for label, (adaptive, rolling) in LAYERS.items()}
    adaptive = frames["printed update, rolling window"]
    print(f"Coverage of the size meant, target {1 - ALPHA:.2f}, {len(adaptive):,} tickets after a {WINDOW}-ticket warm-up")
    with pd.option_context("display.width", 200):
        print(coverage_table(frames).to_string(index=False, float_format="{:.3f}".format))
    print("\nCommitment rule: execute a mock LLM reading only if it is in A(H_t) and in the adaptive conformal set")
    for name, count in commitment_counts(adaptive).items():
        print(f"  {name:<34} {count:>5,}")


if __name__ == "__main__":
    main()
