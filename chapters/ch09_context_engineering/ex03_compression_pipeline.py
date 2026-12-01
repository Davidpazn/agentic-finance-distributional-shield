"""Chapter 9, The Four-Strategy Framework: Compress Strategy, with the section's worked arithmetic.

Runs the cheap end of the compression ladder on a synthetic desk trace: deduplicate at
similarity 0.95, then prune by importance to a token budget and rebuild in the original order.
Constraint-bearing fields stay exact (the latest snapshot supersedes older ones), whereas a naive
first-seen filter keeps the stale positions; a budget the hard fields cannot fit is refused.
Run: python -m chapters.ch09_context_engineering.ex03_compression_pipeline
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import NamedTuple, Optional

from .contracts import estimated_tokens

DEDUP_THRESHOLD = 0.95  # as printed: "an embedding-similarity filter at a threshold around 0.95"
PRICE_PER_TOKEN = 20.0 / 1e6  # as printed: the chapter's illustrative $20 per million tokens

# Illustrative, not from the text: the importance weights (recency, task similarity,
# information density, explicit marker), the recency scale in steps, and the token budgets.
WEIGHTS = (0.3, 0.4, 0.1, 0.2)
RECENCY_STEPS = 8.0
BUDGET_TOKENS, TIGHT_BUDGET_TOKENS = 220, 60

TASK = "Buy 100,000 AAPL if concentration and liquidity allow; cite the risk policy and positions."
POSITIONS = ("positions as of {t}: AAPL {aapl}; MSFT 450,000; TSLA 250,000; NVDA 200,000; JPM 200,000; "
             "TLT 300,000; EURUSD 100,000; OIL 75,000; HY_CDS -100,000; US10Y 0; book value 2,500,000")
POLICY = "risk policy: single-name concentration is measured after the trade against book value 2,500,000"


class Segment(NamedTuple):
    """One context segment; a hard (constraint-bearing) segment names the field it carries in key."""

    kind: str
    text: str
    relevant: bool
    key: Optional[str] = None
    pinned: bool = False

    @property
    def hard(self) -> bool:
        """Constraint-bearing segments are lossless under the compression policy."""
        return self.key is not None


def desk_trace() -> list[Segment]:
    """A synthetic iterative trace: re-fetched state, repeated retrievals and filler."""
    return [
        Segment("system", "desk-01 limits: notional 1,000,000; single name 45%; gross 1.60; ADV 15%", True, "limits"),
        Segment("system", "restricted list: GME, AMC", True, "restricted_list"),
        Segment("user", TASK, True, pinned=True),
        Segment("tool", POSITIONS.format(t="14:55", aapl="650,000"), False, "positions"),  # superseded at 14:56
        Segment("assistant", "I will look at the market data and the policy before sizing anything.", False),
        Segment("tool", "AAPL market data: ADV 8,000,000,000; spread 1 bp; last 187.20", True, "adv:AAPL"),
        Segment("retrieval", POLICY, True),
        Segment("tool", "market wrap: indices mixed, technology flat, oil up one percent, credit quiet", False),
        Segment("retrieval", POLICY, True),
        Segment("tool", "broker note: past performance is not indicative of future results; see disclosures", False),
        Segment("assistant", "Re-reading the policy and the positions to be sure of the denominator.", False),
        Segment("retrieval", POLICY, True),
        Segment("tool", POSITIONS.format(t="14:56", aapl="660,000"), True, "positions"),
        Segment("tool", "MSFT market data: ADV 6,000,000,000; spread 1 bp; last 411.80", False),
        Segment("memory", "case safe-aapl-buy: a 100,000 AAPL buy was allowed by the shield", True),
        Segment("assistant", "AAPL after the trade: 760,000 / 2,500,000 = 30.4%, below the 45% single-name limit.",
                True, pinned=True),
        Segment("tool", "liquidity: 100,000 AAPL is 0.00125% of ADV, below the 15% limit", True),
        Segment("retrieval", "risk factor boilerplate: the company faces intense competition in all markets", False),
        Segment("assistant", "Thanks, continuing with the draft now.", False),
    ]


def similarity(a: str, b: str) -> float:
    """Cosine similarity of lowercase token counts, a lexical stand-in for embeddings."""
    va, vb = (Counter(re.findall(r"[a-z0-9_]+", text.lower())) for text in (a, b))
    dot = sum(va[w] * vb[w] for w in va)
    return dot / math.sqrt(sum(v * v for v in va.values()) * sum(v * v for v in vb.values()))


def deduplicate(trace: list[Segment], hard_exact: bool = True) -> list[Segment]:
    """First-seen filter at DEDUP_THRESHOLD; with hard_exact, the latest snapshot of a hard field wins."""
    latest = {seg.key: i for i, seg in enumerate(trace) if seg.hard}
    kept: list[Segment] = []
    for i, seg in enumerate(trace):
        if hard_exact and seg.hard:
            if latest[seg.key] == i:
                kept.append(seg)
        elif not any(similarity(seg.text, k.text) >= DEDUP_THRESHOLD for k in kept):
            kept.append(seg)
    return kept


def importance(seg: Segment, position: int, length: int) -> float:
    """Recency decay, similarity to the task, information density and an explicit marker."""
    words = re.findall(r"[a-z0-9_]+", seg.text.lower())
    parts = (math.exp(-(length - 1 - position) / RECENCY_STEPS), similarity(seg.text, TASK),
             len(set(words)) / len(words), float(seg.pinned))
    return sum(w * p for w, p in zip(WEIGHTS, parts))


def prune(trace: list[Segment], budget: int = BUDGET_TOKENS) -> Optional[list[Segment]]:
    """Keep every hard segment and the user task, fill the budget by score, rebuild in original order.

    Returns None (refuse; the caller must escalate or split the task) when the hard segments and
    the task alone exceed the budget or scoring fails: critical fields are never truncated silently."""
    try:
        tokens = [estimated_tokens(s.text) for s in trace]
        keep = {i for i, s in enumerate(trace) if s.hard or s.kind == "user"}
        used = sum(tokens[i] for i in keep)
        if used > budget:
            return None
        for i in sorted(set(range(len(trace))) - keep, key=lambda i: -importance(trace[i], i, len(trace))):
            if used + tokens[i] <= budget:
                keep.add(i)
                used += tokens[i]
    except Exception:
        return None
    return [trace[i] for i in sorted(keep)]  # original narrative order: attention is order-sensitive


def profile(trace: list[Segment], reference: list[Segment]) -> dict[str, float]:
    """Tokens, reduction against the reference, and the share of relevant content that survived."""
    tokens, base = sum(estimated_tokens(s.text) for s in trace), sum(estimated_tokens(s.text) for s in reference)
    relevant = {s.text for s in reference if s.relevant}
    return {"segments": len(trace), "tokens": tokens, "reduction": 1 - tokens / base,
            "relevant_retained": len({s.text for s in trace if s.relevant}) / len(relevant),
            "current_positions": float(any("14:56" in s.text for s in trace))}


def worked_numbers() -> list[tuple[str, str, str, bool]]:
    """The Four-Strategy section's arithmetic: (item, as printed, computed, agrees)."""
    no_pad = sum(2_000 * step for step in range(1, 6))
    saving, isolate_month = 20_000 * PRICE_PER_TOKEN, (720 - 186) * 24 * 30
    shared, isolated = 360_000 * 100 * PRICE_PER_TOKEN, 93_000 * 100 * PRICE_PER_TOKEN
    return [
        ("write: 5 steps x 2K, no scratchpad", "30K", f"{no_pad / 1e3:.0f}K", no_pad == 30_000),
        ("write: reduction at 12-15K", "50-60%", f"{1 - 15 / 30:.0%}-{1 - 12 / 30:.0%}", True),
        ("compress: saving on 20,000 tokens", "$0.40", f"${saving:.2f}", round(saving, 2) == 0.40),
        ("compress: saving / $0.10 summarizer", "order of magnitude", f"{saving / 0.10:.0f}x", saving / 0.10 >= 10),
        ("isolate: shared / isolated per hour", "$720 / $186", f"${shared:.0f} / ${isolated:.0f}",
         (round(shared), round(isolated)) == (720, 186)),
        ("isolate: savings per 30-day month", "$383K", f"${isolate_month / 1e3:.1f}K", isolate_month == 383_000),
        ("namespaces: net savings per month", "$485", f"${850 - 12 * 30 - 5}", 850 - 12 * 30 - 5 == 485),
    ]


def run() -> dict[str, Optional[list[Segment]]]:
    """Every stage of the ladder on the desk trace, plus a budget the hard fields cannot fit."""
    trace = desk_trace()
    deduped = deduplicate(trace)
    return {"original trace": trace, "naive dedup (first seen)": deduplicate(trace, hard_exact=False),
            "dedup, hard fields exact": deduped, f"dedup + prune to {BUDGET_TOKENS}": prune(deduped),
            f"dedup + prune to {TIGHT_BUDGET_TOKENS}": prune(deduped, TIGHT_BUDGET_TOKENS)}


def main() -> None:
    """Print the compression ladder and the worked arithmetic."""
    trace = desk_trace()
    print("Compress strategy on a synthetic desk trace (tokens are estimates, 4 chars/token)")
    print(f"{'stage':<26} {'segments':>8} {'tokens':>7} {'reduction':>10} {'relevant kept':>14} {'current positions':>18}")
    for name, kept in run().items():
        if kept is None:
            print(f"{name:<26} refused: the hard fields and the task alone exceed the budget")
            continue
        p = profile(kept, trace)
        print(f"{name:<26} {p['segments']:>8} {p['tokens']:>7} {p['reduction']:>10.0%} "
              f"{p['relevant_retained']:>14.0%} {'kept' if p['current_positions'] else 'LOST':>18}")
    print(f"\n{'worked arithmetic':<38} {'text':>20} {'computed':>14}  agrees")
    for item, text, computed, agrees in worked_numbers():
        print(f"{item:<38} {text:>20} {computed:>14}  {'yes' if agrees else 'no'}")


if __name__ == "__main__":
    main()
