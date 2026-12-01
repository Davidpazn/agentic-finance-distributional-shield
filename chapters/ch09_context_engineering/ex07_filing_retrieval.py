"""Chapter 9, Financial Document Retrieval: the FinRAG pattern, table linearization and entitlements at the retrieval boundary.

Two fictional issuers in the same sector file near-identical prose, so flat BM25 answers a
question about one with the other's paragraphs. Bounding retrieval by metadata (ticker,
reporting period, filing type) before scoring removes that, a filing-year filter shows why
filing date is not reporting period, and an entitlement filter before scoring (and before the
term statistics) keeps a restricted memo out. Metrics carry retriever, snapshot and date.
Run: python -m chapters.ch09_context_engineering.ex07_filing_retrieval
"""
from __future__ import annotations

import math
import re
from collections import Counter
from pathlib import Path
from typing import NamedTuple, Optional

import pandas as pd

from .contracts import content_hash

COMPANION_LOG = Path(__file__).resolve().parents[2] / "data" / "agentic_rag_retrieval_log.csv"
EVALUATION_DATE = "2026-01-30"  # simulated clock, as in ex01

# Illustrative, not from the text: BM25 parameters, top-k, the issuers'
# figures (USD millions) and the filings (form, reporting period, filing date).
K1, B, TOP_K = 1.5, 0.75, 3
MODES = ("flat", "filing year", "metadata-bounded")
ISSUERS = {"SEMI-A": {"FY2023": (3_880, 1_862), "FY2024": (4_210, 2_105), "Q2-2025": (1_190, 601), "guidance": 51},
           "SEMI-B": {"FY2023": (2_950, 1_298), "FY2024": (3_460, 1_592), "Q2-2025": (1_020, 469), "guidance": 46}}
FILINGS = (("10-K", "FY2023", "2024-02-21"), ("10-K", "FY2024", "2025-02-19"), ("10-Q", "Q2-2025", "2025-08-06"))
QUERIES = {  # question -> relevant chunk ids for a desk-01 caller (public entitlement only)
    "What was SEMI-B revenue in fiscal 2024?": {"SEMI-B-FY2024-mdna", "SEMI-B-FY2024-revenue"},
    "What was SEMI-A revenue in fiscal 2024?": {"SEMI-A-FY2024-mdna", "SEMI-A-FY2024-revenue"},
    "SEMI-A gross margin guidance in the Q2 2025 10-Q": {"SEMI-A-Q2-2025-guidance"},
    "SEMI-B gross profit for fiscal 2023": {"SEMI-B-FY2023-gross_profit"},
    "SEMI-B revenue in Q2 2025": {"SEMI-B-Q2-2025-mdna", "SEMI-B-Q2-2025-revenue"},
    "SEMI-B preliminary Q3 2025 revenue": set(),
}


class Chunk(NamedTuple):
    """A retrievable fragment; issuer and period live in metadata, as in a real filing body."""

    doc_id: str
    ticker: str
    form: str
    period: str
    filed: str
    entitlement: str
    boilerplate: bool
    text: str


def linearize_row(form: str, period: str, line_item: str, value: int) -> str:
    """One table row with its column header repeated, so the fragment stands alone."""
    return f"Income statement | {form} {period} | {line_item} | {value:,} USD millions"


def build_corpus() -> list[Chunk]:
    """Prose, linearized table rows and boilerplate for each filing, plus one restricted memo."""
    chunks = []
    for ticker, figures in ISSUERS.items():
        for form, period, filed in FILINGS:
            revenue, gross = figures[period]
            label = period.replace("FY", "fiscal ").replace("Q2-", "the second quarter of ")
            body = {
                "fls": (True, "This report contains forward-looking statements about revenue, gross margin and "
                              "demand that involve risks; actual results may differ materially."),
                "risk": (True, "We face intense competition in semiconductors; data-center demand may fluctuate "
                               "and supply constraints could affect revenue."),
                "mdna": (False, f"Revenue for {label} was {revenue:,} million, driven by data-center demand; "
                                f"gross margin was {gross / revenue:.0%}."),
                "revenue": (False, linearize_row(form, period, "Revenue", revenue)),
                "gross_profit": (False, linearize_row(form, period, "Gross profit", gross)),
            }
            if form == "10-Q":
                body["guidance"] = (False, f"Outlook: we expect gross margin of approximately {figures['guidance']}% "
                                           "for the next quarter and revenue growth in the high single digits.")
            chunks += [Chunk(f"{ticker}-{period}-{kind}", ticker, form, period, filed, "public", bp, text)
                       for kind, (bp, text) in body.items()]
    chunks.append(Chunk("SEMI-B-Q3-2025-memo", "SEMI-B", "memo", "Q3-2025", "2025-10-20", "deal-team", False,
                        "Draft earnings memo: preliminary revenue for the third quarter of 2025 was 1,140 million."))
    return chunks


def tokens(text: str) -> list[str]:
    """Lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


def bm25_scores(query: str, chunks: list[Chunk], corpus: list[Chunk]) -> list[float]:
    """Okapi BM25 of the query against each chunk, with term statistics from the given corpus."""
    docs = [tokens(c.text) for c in corpus]
    df, avgdl = Counter(w for d in docs for w in set(d)), sum(map(len, docs)) / len(docs)
    idf = {w: math.log((len(docs) - n + 0.5) / (n + 0.5) + 1.0) for w, n in df.items()}
    scores = []
    for chunk in chunks:
        tf, dl = Counter(tokens(chunk.text)), len(tokens(chunk.text))
        scores.append(sum(idf.get(w, 0.0) * tf[w] * (K1 + 1) / (tf[w] + K1 * (1 - B + B * dl / avgdl))
                          for w in tokens(query)))
    return scores


def query_metadata(query: str) -> dict[str, str]:
    """Ticker, reporting period and form named in the question."""
    meta = {}
    if m := re.search(r"SEMI-[AB]", query):
        meta["ticker"] = m.group(0)
    if m := re.search(r"fiscal (\d{4})", query):
        meta["period"] = f"FY{m.group(1)}"
    if m := re.search(r"Q([1-4]) (\d{4})", query):
        meta["period"] = f"Q{m.group(1)}-{m.group(2)}"
    if m := re.search(r"10-[KQ]", query):
        meta["form"] = m.group(0)
    return meta


def ranked(query: str, corpus: list[Chunk], mode: str, entitlements: Optional[frozenset[str]]) -> list[tuple[Chunk, float]]:
    """Every candidate with its score, best first; filters, entitlements included, run before scoring."""
    pool = corpus
    if mode != "flat":
        if entitlements is None:
            raise PermissionError("caller entitlements unknown")
        pool = [c for c in pool if c.entitlement in entitlements]
    visible = pool  # term statistics come only from what the caller may see
    meta = query_metadata(query)
    if mode == "filing year":  # the temporal mistake: "fiscal 2024" read as "filed in 2024"
        year = re.findall(r"\d{4}", meta.get("period", ""))
        pool = [c for c in pool if c.ticker == meta.get("ticker", c.ticker) and (not year or c.filed[:4] == year[0])]
    if mode == "metadata-bounded":
        pool = [c for c in pool if all(getattr(c, k) == v for k, v in meta.items())]
    return sorted(zip(pool, bm25_scores(query, pool, visible)), key=lambda pair: (-pair[1], pair[0].doc_id))


def retrieve(query: str, corpus: list[Chunk], mode: str, entitlements: Optional[frozenset[str]]) -> list[Chunk]:
    """Top-k chunks with a positive score. Unknown entitlements or any error return nothing."""
    try:
        return [chunk for chunk, score in ranked(query, corpus, mode, entitlements)[:TOP_K] if score > 0]
    except Exception:
        return []


def evaluate(mode: str, entitlements: Optional[frozenset[str]] = frozenset({"public"})) -> dict[str, float]:
    """Mean P@k, R@k and NDCG@k over answerable queries; contamination and leaks over all queries."""
    corpus, rows = build_corpus(), []
    for query, relevant in QUERIES.items():
        hits = retrieve(query, corpus, mode, entitlements)
        meta = query_metadata(query)
        gains = [1.0 if c.doc_id in relevant else 0.0 for c in hits]
        ideal = sum(1 / math.log2(i + 2) for i in range(min(TOP_K, len(relevant))))
        rows.append({"answerable": bool(relevant), "p": sum(gains) / TOP_K,
                     "r": sum(gains) / len(relevant) if relevant else 0.0,
                     "ndcg": sum(g / math.log2(i + 2) for i, g in enumerate(gains)) / ideal if ideal else 0.0,
                     "other_issuer": sum(c.ticker != meta["ticker"] for c in hits),
                     "wrong_period": sum("period" in meta and c.period != meta["period"] for c in hits),
                     "leaks": sum(c.entitlement not in (entitlements or frozenset()) for c in hits), "n": len(hits)})
    frame = pd.DataFrame(rows)
    answerable = frame[frame["answerable"]]
    return {"precision": answerable["p"].mean(), "recall": answerable["r"].mean(), "ndcg": answerable["ndcg"].mean(),
            "other_issuer": frame["other_issuer"].sum() / max(frame["n"].sum(), 1),
            "wrong_period": frame["wrong_period"].sum() / max(frame["n"].sum(), 1), "leaks": int(frame["leaks"].sum())}


def companion_log_symbols(query_id: str = "Q001") -> list[str]:
    """Symbols of the unfiltered top-k rows in the companion's committed agentic-RAG retrieval log."""
    log = pd.read_csv(COMPANION_LOG)
    return log.loc[log["query_id"] == query_id].sort_values("rank")["symbol"].fillna("-").tolist()


def main() -> None:
    """Print the record line, the retriever comparison, a linearized row and the companion evidence."""
    corpus = build_corpus()
    print(f"retriever BM25(k1={K1}, b={B}), top {TOP_K} | corpus snapshot {content_hash(corpus)[:12]} "
          f"({len(corpus)} chunks) | evaluation date {EVALUATION_DATE} (simulated)")
    print(f"{'retriever':<31} {'P@3':>5} {'R@3':>5} {'NDCG@3':>7} {'other issuer':>13} {'wrong period':>13} {'leaks':>6}")
    for mode in MODES:
        m = evaluate(mode)
        print(f"{mode:<31} {m['precision']:>5.2f} {m['recall']:>5.2f} {m['ndcg']:>7.2f} {m['other_issuer']:>13.0%} "
              f"{m['wrong_period']:>13.0%} {m['leaks']:>6}")
    print(f"\nlinearized table row: \"{linearize_row('10-K', 'FY2024', 'Revenue', 4_210)}\"")
    symbols = companion_log_symbols()
    print(f"companion RAG log, Q001 (800k TSLA buy), unfiltered top-{len(symbols)}: "
          f"{symbols.count('TSLA')} TSLA rows ({', '.join(symbols)})")


if __name__ == "__main__":
    main()
