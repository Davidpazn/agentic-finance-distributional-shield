"""Chapter 9, The Context Packet: Not a Prompt: Definition (Approximate context sufficiency), applied to Order Book State Compression.

The full history H_t (a 50-level book and its tape) is compressed by chi into the six features
of Phi_book. A mock LLM router's law over four routes is computed exactly under H_t and under
chi(H_t); their total-variation distance is the definition's epsilon_t. Sufficiency also needs
the hard fields exact: a bucketed Phi_book stays as close in law yet fails that second condition.
Run: python -m chapters.ch09_context_engineering.ex02_context_sufficiency
"""
from __future__ import annotations

import math
from typing import Callable, NamedTuple, Optional

import numpy as np
from pydantic import BaseModel

from experiments.execution_spine import DEFAULT_SEED

from .contracts import estimated_tokens

TEXT_NUMBERS, TEXT_REDUCTION = 100, 0.94  # as printed: ~100 numbers per snapshot to 6 features, ~94%

# Illustrative, not from the text: book shape, parent order, the hard rule on displayed depth,
# the router's weights (columns: spread_bps, imbalance, impact_bps, toxicity, intercept),
# the priors a context without depth must assume, and the tolerance epsilon*.
N_LEVELS, N_TRADES, N_SNAPSHOTS, TICK = 50, 100, 400, 0.01
PARENT_QTY, MAX_DEPTH_FRACTION, DEPTH_BUCKET, EPSILON_STAR = 6_000.0, 0.15, 5_000.0, 0.05
WEIGHTS = np.array([[0.9, -2.5, 0.0, -4.0, 0.0], [-0.5, 1.5, -0.35, 0.0, 1.5],
                    [0.0, 0.0, 0.25, 0.0, -1.0], [0.0, 0.0, 0.0, 5.0, -2.5]])  # passive, marketable, split, defer
PRIOR_IMPACT_BPS, PRIOR_TOXICITY = 6.0, 0.3


class History(NamedTuple):
    """H_t: the full ladder (prices and sizes, both sides) and the recent signed tape."""

    bid_px: np.ndarray
    bid_sz: np.ndarray
    ask_px: np.ndarray
    ask_sz: np.ndarray
    signed_volume: np.ndarray
    price_change: np.ndarray


class PhiBook(BaseModel):
    """Phi_book(t) = (mid, spread, imbalance, depth_5, depth_20, toxicity)."""

    model_config = {"extra": "forbid"}
    mid: float
    spread: float
    imbalance: float
    depth_5: float
    depth_20: float
    toxicity: float


class View(BaseModel):
    """What the router reasons with; depth_20 is None when the context does not carry it."""

    model_config = {"extra": "forbid"}
    spread_bps: float
    imbalance: float
    impact_bps: float
    toxicity: float
    depth_20: Optional[float]


def synthetic_history(rng: np.random.Generator, n_levels: int = N_LEVELS) -> History:
    """One synthetic snapshot: an asymmetric ladder and a tape with a hidden Kyle's lambda."""
    best_bid = round(100.0 + rng.normal(0.0, 1.0), 2)
    best_ask = best_bid + int(rng.integers(1, 5)) * TICK
    k = np.arange(n_levels)
    bid_scale, ask_scale = rng.uniform(0.4, 1.6, size=2)
    sizes = [np.round(800.0 * (1.0 + 0.05 * k) * s * rng.lognormal(0.0, 0.35, n_levels)) for s in (bid_scale, ask_scale)]
    signed_volume = rng.choice([-1.0, 1.0], N_TRADES) * rng.uniform(100.0, 1_000.0, N_TRADES)
    price_change = rng.lognormal(math.log(2e-6), 0.6) * signed_volume + rng.normal(0.0, 0.002, N_TRADES)
    return History(best_bid - k * TICK, sizes[0], best_ask + k * TICK, sizes[1], signed_volume, price_change)


def phi_book(h: History) -> PhiBook:
    """The six features; depth_k counts the first k levels of both sides (one level per tick)."""
    mid = (h.bid_px[0] + h.ask_px[0]) / 2.0
    v_bid, v_ask = float(h.bid_sz[0]), float(h.ask_sz[0])
    kyle_lambda = float(h.signed_volume @ h.price_change / (h.signed_volume @ h.signed_volume))
    return PhiBook(mid=mid, spread=h.ask_px[0] - h.bid_px[0], imbalance=(v_bid - v_ask) / (v_bid + v_ask),
                   depth_5=float(h.bid_sz[:5].sum() + h.ask_sz[:5].sum()),
                   depth_20=float(h.bid_sz[:20].sum() + h.ask_sz[:20].sum()),
                   toxicity=kyle_lambda * 1_000.0 / mid * 1e4)  # bps per 1,000 shares


def impact_bps(ask_px: np.ndarray, ask_sz: np.ndarray, mid: float) -> float:
    """Average fill of a marketable buy of PARENT_QTY against an ask ladder, in bps from mid."""
    if ask_sz.sum() < PARENT_QTY:
        raise ValueError("ladder too thin for the parent order")
    filled = np.clip(PARENT_QTY - np.concatenate(([0.0], np.cumsum(ask_sz)[:-1])), 0.0, ask_sz)
    return float((filled @ ask_px / PARENT_QTY - mid) / mid * 1e4)


def view_from_history(h: History) -> View:
    """The router's inputs computed from H_t itself: impact walks the true ask ladder."""
    phi = phi_book(h)
    return View(spread_bps=phi.spread / phi.mid * 1e4, imbalance=phi.imbalance,
                impact_bps=impact_bps(h.ask_px, h.ask_sz, phi.mid), toxicity=phi.toxicity, depth_20=phi.depth_20)


def view_from_phi(phi: PhiBook) -> View:
    """The router's inputs from Phi_book: an ask ladder rebuilt from depth_5, depth_20 and imbalance."""
    ask_share = (1.0 - phi.imbalance) / 2.0
    near, far = phi.depth_5 * ask_share / 5.0, (phi.depth_20 - phi.depth_5) * ask_share / 15.0
    n_far = math.ceil(max(PARENT_QTY - 5 * near, 0.0) / far)  # far-level density extrapolated past level 20
    sizes = np.array([near] * 5 + [far] * n_far)
    prices = phi.mid + phi.spread / 2.0 + np.arange(len(sizes)) * TICK
    return View(spread_bps=phi.spread / phi.mid * 1e4, imbalance=phi.imbalance,
                impact_bps=impact_bps(prices, sizes, phi.mid), toxicity=phi.toxicity, depth_20=phi.depth_20)


def bucketed(phi: PhiBook) -> PhiBook:
    """A lossy summary that rounds the depth fields to DEPTH_BUCKET shares."""
    return phi.model_copy(update={name: round(getattr(phi, name) / DEPTH_BUCKET) * DEPTH_BUCKET
                                  for name in ("depth_5", "depth_20")})


def view_from_top(phi: PhiBook) -> View:
    """Mid and spread only: the router falls back on priors for everything else."""
    return View(spread_bps=phi.spread / phi.mid * 1e4, imbalance=0.0, impact_bps=PRIOR_IMPACT_BPS,
                toxicity=PRIOR_TOXICITY, depth_20=None)


class Chi(NamedTuple):
    """A compression map and the hard fields its specification carries losslessly."""

    view: Callable[[History], View]
    lossless: frozenset


HARD_FIELDS = frozenset({"depth_20"})  # what the illustrative hard rule in K_t reads
CHI: dict[str, Chi] = {
    "H_t (full book and tape)": Chi(view_from_history, HARD_FIELDS),
    "Phi_book (6 features)": Chi(lambda h: view_from_phi(phi_book(h)), HARD_FIELDS),
    "Phi_book, depth bucketed": Chi(lambda h: view_from_phi(bucketed(phi_book(h))), frozenset()),
    "mid and spread only": Chi(lambda h: view_from_top(phi_book(h)), frozenset()),
}


class MockLLMRouter:
    """Deterministic mock LLM: a softmax law over the four routes for a parent buy order."""

    def law(self, view: View) -> np.ndarray:
        """P(A_t = route | view) for the four routes, in the row order of WEIGHTS."""
        logits = WEIGHTS @ np.array([view.spread_bps, view.imbalance, view.impact_bps, view.toxicity, 1.0])
        weights = np.exp(logits - logits.max())
        return weights / weights.sum()


def tv_distance(p: np.ndarray, q: np.ndarray) -> float:
    """sup over events B of |P(B) - Q(B)| on a finite action set: half the L1 distance."""
    return 0.5 * float(np.abs(p - q).sum())


def hard_rule_allows(depth_20: Optional[float]) -> bool:
    """Illustrative hard rule in K_t: the parent order may take at most MAX_DEPTH_FRACTION of depth_20."""
    return depth_20 is not None and PARENT_QTY <= MAX_DEPTH_FRACTION * depth_20


def check_snapshot(chi: Chi, h: History) -> tuple[float, bool, bool]:
    """(epsilon_t, hard fields exact, K_t verdict flipped); any exception fails closed as (nan, False, False).

    Exactness is a property of the map (its specification covers the hard fields), confirmed on
    the snapshot, so a rounding map is never exact even where a value happens to survive."""
    try:
        exact, compressed, router = view_from_history(h), chi.view(h), MockLLMRouter()
        preserved = HARD_FIELDS <= chi.lossless and all(getattr(compressed, f) == getattr(exact, f) for f in HARD_FIELDS)
        flipped = hard_rule_allows(exact.depth_20) != hard_rule_allows(compressed.depth_20)
        return tv_distance(router.law(exact), router.law(compressed)), preserved, flipped
    except Exception:
        return math.nan, False, False


def summarize(chi: Chi, histories: list[History]) -> dict[str, float]:
    """Epsilon statistics and the share of snapshots where both halves of the definition hold."""
    eps, exact, flipped = np.array([check_snapshot(chi, h) for h in histories], dtype=float).T
    finite = eps[np.isfinite(eps)] if np.isfinite(eps).any() else np.array([math.nan])
    return {"mean_eps": float(finite.mean()), "p95_eps": float(np.quantile(finite, 0.95)),
            "max_eps": float(finite.max()), "hard_exact": float(exact.mean()), "k_flips": float(flipped.sum()),
            "failed": float(np.isnan(eps).sum()),
            "sufficient": float(np.mean((eps <= EPSILON_STAR) & (exact == 1.0)))}


def run(n_snapshots: int = N_SNAPSHOTS, seed: int = DEFAULT_SEED) -> dict[str, dict[str, float]]:
    """Summaries for each chi over the same synthetic snapshots."""
    rng = np.random.default_rng(seed)
    histories = [synthetic_history(rng) for _ in range(n_snapshots)]
    return {name: summarize(chi, histories) for name, chi in CHI.items()}


def main() -> None:
    """Print the compression arithmetic, then both halves of the definition per chi."""
    h = synthetic_history(np.random.default_rng(DEFAULT_SEED))
    ladder = "\n".join(f"B {bp:.2f} {bs:.0f} | A {ap:.2f} {az:.0f}" for bp, bs, ap, az in zip(*h[:4]))
    book, phi = estimated_tokens(ladder), estimated_tokens(phi_book(h).model_dump_json())
    print(f"numbers  text: ~{TEXT_NUMBERS} -> 6 = {TEXT_REDUCTION:.0%}   computed: {2 * N_LEVELS} sizes -> 6 = "
          f"{1 - 6 / (2 * N_LEVELS):.0%}; with prices {4 * N_LEVELS} -> 6 = {1 - 6 / (4 * N_LEVELS):.0%}")
    print(f"tokens (estimate, 4 chars/token)  full book {book}, Phi_book {phi}, reduction {1 - phi / book:.0%}")
    print(f"\nepsilon_t over {N_SNAPSHOTS} snapshots (router: mock LLM; epsilon* = {EPSILON_STAR})")
    print(f"{'chi':<26} {'mean':>6} {'p95':>6} {'max':>6} {'depth_20 exact':>15} {'K_t flips':>10} {'sufficient':>11}")
    for name, s in run().items():
        print(f"{name:<26} {s['mean_eps']:>6.3f} {s['p95_eps']:>6.3f} {s['max_eps']:>6.3f} {s['hard_exact']:>15.0%} "
              f"{s['k_flips']:>10.0f} {s['sufficient']:>11.0%}")


if __name__ == "__main__":
    main()
