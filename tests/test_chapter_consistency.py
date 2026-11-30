"""Cross-chapter checks: pieces that several chapters restate must stay identical.

Each chapter package is self-contained on purpose, so a reader can open one
folder and follow it. Where two chapters carry the same object, these tests
keep the copies from drifting apart.
"""
from __future__ import annotations

import ast
import importlib
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = ROOT / "chapters"

AC_SCHEDULES = [
    "chapters.ch05_stochastic_control.ex08_receding_horizon_shield",
    "chapters.ch06_rl_for_llm_agents.ex04_benchmark_recovery_gate",
    "chapters.ch12_finance_applications.ex01_mfg_execution",
]


def test_nvda_scenario_is_the_same_in_chapter_1_and_appendix_a():
    """The book-scale NVDA book and mandate: Chapter 1 owns it, Appendix A mirrors it."""
    ch01 = importlib.import_module("chapters.ch01_agentic_finance_framework.scenario")
    app_a = importlib.import_module("chapters.appA_technical_appendices.nvda_scenario")
    assert ch01.nvda_scenario() == app_a.nvda_scenario()
    for name in ("NAV", "NVDA_WEIGHT_BEFORE", "NVDA_WEIGHT_AFTER_TEXT", "ORDER_NOTIONAL",
                 "COUNTEROFFER_NOTIONAL", "SINGLE_NAME_CAP", "VAR_BUDGET", "OTHER_WEIGHTS"):
        assert getattr(ch01, name) == getattr(app_a, name), name


@pytest.mark.parametrize("module", AC_SCHEDULES)
def test_almgren_chriss_schedule_is_the_same_closed_form_everywhere(module: str):
    """x*(t) = X0 sinh(kappa (T - t)) / sinh(kappa T), with x*(0) = X0 and x*(T) = 0."""
    ac_schedule = importlib.import_module(module).ac_schedule
    x0, kappa, horizon = 250_000.0, 1.7, 1.5
    for t in (0.0, 0.4, 1.1, horizon):
        expected = x0 * np.sinh(kappa * (horizon - t)) / np.sinh(kappa * horizon)
        assert float(np.asarray(ac_schedule(x0, kappa, horizon, np.asarray(t)))) == pytest.approx(expected, rel=1e-12)


def test_no_chapter_imports_another_chapter():
    """A chapter may import the shield and the experiment, never a sibling chapter."""
    offenders = []
    for path in sorted(CHAPTERS.glob("*/**/*.py")):
        package = path.relative_to(CHAPTERS).parts[0]
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else (
                [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            for name in names:
                parts = name.split(".")
                if parts[0] == "chapters" and len(parts) > 1 and parts[1] != package:
                    offenders.append(f"{path.relative_to(ROOT)} imports {name}")
    assert offenders == []


def test_every_example_is_listed_in_the_readers_index():
    """chapters/README.md is the reader's index: every example file appears in it."""
    index = (CHAPTERS / "README.md").read_text(encoding="utf-8")
    missing = [str(path.relative_to(CHAPTERS)) for path in sorted(CHAPTERS.glob("*/ex[0-9][0-9]_*.py"))
               if f"{path.parent.name}/{path.name}" not in index]
    assert missing == []
