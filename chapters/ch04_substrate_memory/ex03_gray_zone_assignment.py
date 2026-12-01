"""Chapter 4, The Gray-Zone Test: Diagnostic (Substrate assignment in the gray zone) and its worked table.

The diagnostic as a total, fail-closed function of the scores D, V, U, R: rule 1 wins where lines
overlap, and a workflow no line matches resolves to "Stop. Redesign.". Reading each table level as a
band of scores, with the thresholds inside the Medium band, is consistent with all six rows; reading each
level as a single score matches at most four, so the levels alone do not fix the assignments. Notice too
that lines 2 to 4 never read V. The autonomy cap is an extension.
Run: python -m chapters.ch04_substrate_memory.ex03_gray_zone_assignment
"""
from __future__ import annotations

import itertools
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

DETERMINISTIC = "deterministic substrate"
BOUNDARY = "LLM boundary role"
DRAFT = "LLM draft or classify only"
STOP = "Stop. Redesign."
SCORE_FIELDS = ("deterministic_coverage", "verifiability", "ambiguity", "irreversibility")

# The worked table as printed: task, (D, V, U, R), printed assignment, and the diagnostic line it paraphrases.
WORKED_TABLE = [
    ("Compute exposure against limits", ("High", "High", "Low", "High"), "deterministic core", DETERMINISTIC),
    ("Extract covenants from a loan agreement", ("Medium", "Medium", "High", "Medium"),
     "LLM boundary extraction plus citation validator", BOUNDARY),
    ("Draft client explanation from approved numbers", ("Medium", "High", "High", "Medium"),
     "LLM draft, controlled template, human sign-off", DRAFT),
    ("Close settlement exception", ("Medium", "Medium", "Medium", "High"),
     "LLM triage only; workflow engine closes", DRAFT),
    ("Rebalance portfolio from market narrative", ("Low", "Low", "High", "High"),
     "research input only; optimizer decides", DRAFT),
    ('"Act like a senior analyst"', ("Low", "Low", "Medium", "Medium"), "Stop. Redesign.", STOP),
]

# illustrative, not from the text. Band reading (the default): Low < 1/3 <= Medium < 2/3 <= High, every
# threshold at 0.5; then only a Medium score's side of 0.5 can change a line, so these points stand for
# each band. Single-score reading (the comparison): one score per level, and four cuts that between them
# cover every threshold in (0, 1) for three ordered levels.
LEVEL_BAND_POINTS = {"Low": (0.2,), "Medium": (0.35, 0.65), "High": (0.8,)}
BAND_THRESHOLD = 0.5
SCORE_GRID = (0.2, 0.35, 0.65, 0.8)
LEVEL_SCORE = {"Low": 0.2, "Medium": 0.5, "High": 0.8}
THRESHOLD_CUTS = (0.1, 0.35, 0.65, 0.95)

# extension, not from the text: the highest level (Definition, Autonomy levels) each assignment permits
AUTONOMY_LEVELS = ("L0", "L1", "L2", "L3", "L4", "L5", "L6+")
MAX_AUTONOMY = {DETERMINISTIC: "L0", BOUNDARY: "L3", DRAFT: "L2", STOP: "L0"}


class GrayZoneScores(BaseModel):
    """The four normalized scores of a workflow w."""
    model_config = {"extra": "forbid"}

    deterministic_coverage: float = Field(ge=0.0, le=1.0)  # D(w)
    verifiability: float = Field(ge=0.0, le=1.0)  # V(w), the graded acceptance predicate
    ambiguity: float = Field(ge=0.0, le=1.0)  # U(w)
    irreversibility: float = Field(ge=0.0, le=1.0)  # R(w)


class Thresholds(BaseModel):
    """The thresholds d0, v0, u0, r0, each in the open interval (0, 1)."""
    model_config = {"extra": "forbid"}

    d0: float = Field(gt=0.0, lt=1.0)
    v0: float = Field(gt=0.0, lt=1.0)
    u0: float = Field(gt=0.0, lt=1.0)
    r0: float = Field(gt=0.0, lt=1.0)


def rules_matched(s: GrayZoneScores, t: Thresholds) -> list[str]:
    """Every line of the diagnostic whose condition holds, in printed order: none, one or several."""
    lines = [(s.deterministic_coverage >= t.d0 and s.verifiability >= t.v0, DETERMINISTIC),
             (s.ambiguity >= t.u0 and s.irreversibility < t.r0, BOUNDARY),
             (s.ambiguity >= t.u0 and s.irreversibility >= t.r0, DRAFT),
             (s.deterministic_coverage < t.d0 and s.ambiguity < t.u0, STOP)]
    return [assignment for holds, assignment in lines if holds]


def assign(raw_scores: dict[str, Any], t: Thresholds) -> tuple[str, str]:
    """The total assignment: the first matching line, else Stop. Redesign.; invalid scores fail closed."""
    try:
        matched = rules_matched(GrayZoneScores(**raw_scores), t)
    except Exception as error:  # fail closed: a workflow that cannot be scored is not automated
        return STOP, type(error).__name__
    return (matched[0] if matched else STOP), ""


def scores(values: tuple[float, ...]) -> dict[str, float]:
    """Name a (D, V, U, R) tuple."""
    return dict(zip(SCORE_FIELDS, values))


def level_scores(levels: tuple[str, ...]) -> dict[str, float]:
    """Single-score reading: one number per Low / Medium / High level."""
    return scores(tuple(LEVEL_SCORE[level] for level in levels))


def band_reading_rows(t: Thresholds) -> list[dict[str, Any]]:
    """For each worked-table row, in-band scores that give the printed line, if any exist."""
    rows = []
    for task, levels, printed, expected in WORKED_TABLE:
        candidates = itertools.product(*(LEVEL_BAND_POINTS[level] for level in levels))
        witness = next((c for c in candidates if assign(scores(c), t)[0] == expected), None)
        rows.append({"task": task, "DVUR": "/".join(level[0] for level in levels), "text": printed,
                     "line": expected, "witness": witness, "reproduced": witness is not None})
    return rows


def worked_table_rows(t: Thresholds) -> list[dict[str, Any]]:
    """Single-score reading: the worked table beside the diagnostic's assignment of the same scores."""
    rows = []
    for task, levels, printed, expected in WORKED_TABLE:
        computed, _ = assign(level_scores(levels), t)
        rows.append({"task": task, "DVUR": "/".join(level[0] for level in levels), "text": printed,
                     "computed": computed, "reproduced": computed == expected})
    return rows


def threshold_search() -> tuple[int, list[tuple[str, ...]]]:
    """Single-score reading over every threshold cut: the most rows reproduced and what each best misses."""
    best, misses = 0, []
    for cuts in itertools.product(THRESHOLD_CUTS, repeat=4):
        rows = worked_table_rows(Thresholds(**dict(zip(("d0", "v0", "u0", "r0"), cuts))))
        hit = sum(r["reproduced"] for r in rows)
        missed = tuple(r["task"] for r in rows if not r["reproduced"])
        if hit > best:
            best, misses = hit, [missed]
        elif hit == best:
            misses.append(missed)
    return best, misses


def coverage(t: Thresholds) -> dict[str, int]:
    """Over every profile on the score grid: how many match no line, and how many match two."""
    profiles = [rules_matched(GrayZoneScores(**scores(p)), t) for p in itertools.product(SCORE_GRID, repeat=4)]
    return {"profiles": len(profiles), "match_no_line": sum(len(m) == 0 for m in profiles),
            "match_two_lines": sum(len(m) > 1 for m in profiles)}


def autonomy_permitted(assignment: str, requested: str) -> bool:
    """Grant a requested autonomy level only up to the assignment's cap; unknown levels are refused."""
    if requested not in AUTONOMY_LEVELS or assignment not in MAX_AUTONOMY:
        return False
    return AUTONOMY_LEVELS.index(requested) <= AUTONOMY_LEVELS.index(MAX_AUTONOMY[assignment])


def main() -> None:
    """Print both readings of the worked table, coverage, the V(w) = 0 case and the autonomy caps."""
    default = Thresholds(**dict.fromkeys(("d0", "v0", "u0", "r0"), BAND_THRESHOLD))
    print(f"Worked table, band reading (Low < 1/3 <= Medium < 2/3 <= High), all thresholds = {BAND_THRESHOLD}")
    print(pd.DataFrame(band_reading_rows(default)).drop(columns=["text"]).to_string(index=False))
    best, misses = threshold_search()
    print(f"\nSingle-score reading {LEVEL_SCORE}: best over all {len(THRESHOLD_CUTS) ** 4} threshold "
          f"choices is {best} of {len(WORKED_TABLE)} rows")
    for missed in sorted(set(misses)):
        print(f"  {misses.count(missed):>3} choices miss: {'; '.join(missed)}")
    print(f"\nCoverage on the grid {SCORE_GRID} at thresholds {BAND_THRESHOLD}: {coverage(default)}")
    no_v = assign(scores((0.2, 0.0, 0.8, 0.2)), default)[0]
    print(f"(D, V, U, R) = (0.2, 0.0, 0.8, 0.2), no verifiability at all: {no_v}")
    caps = [{"assignment": a, "max_level": MAX_AUTONOMY[a], "L2": autonomy_permitted(a, "L2"),
             "L5": autonomy_permitted(a, "L5")} for a in MAX_AUTONOMY]
    print("\nAutonomy caps (extension)")
    print(pd.DataFrame(caps).to_string(index=False))


if __name__ == "__main__":
    main()
