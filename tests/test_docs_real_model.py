"""docs/README_REAL_MODEL.md says what the code does: its example prints the lines it quotes, and the seams it names exist.

The example needs no network: a stand-in plays the model. It runs here in a process of its own, from the repository
root, as the page tells a reader to run it.
"""
from __future__ import annotations

import importlib
import inspect
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
PAGE = (REPO / "docs" / "README_REAL_MODEL.md").read_text(encoding="utf-8")
# The other places the page names: the module, the interface, its method, and the function the model is passed to.
SEAMS = [
    ("chapters.ch01_agentic_finance_framework._mock_llm", "Proposer", "propose", None),
    ("chapters.ch01_agentic_finance_framework.ex05_runtime_sequence", None, None, "run"),
    ("chapters.ch07_multi_agent.ex06_tradingagents_debate", "LanguageModel", "complete", "committee"),
    ("chapters.ch08_tool_use.ex03_coding_agent_sandbox", "Coder", "propose", "coding_agent"),
    ("chapters.ch09_context_engineering.ex01_context_packet", "Proposer", "propose", "decide"),
    ("chapters.ch13_model_risk_sr26.ex04_outcomes_monitoring", "ProposalSurface", "propose", "run_week"),
    ("chapters.ch15_practitioner_playbook.capstone_core", None, None, "wire"),
]


def blocks(language: str) -> list[str]:
    return re.findall(rf"```{language}\n(.*?)```", PAGE, re.S)


def test_the_example_prints_the_lines_the_page_quotes():
    (code,), (quoted,) = blocks("python"), blocks("text")
    done = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout == quoted
    # One request passes and four are stopped, each for the reason the table gives.
    statuses = [line.split()[1] for line in quoted.splitlines()]
    assert statuses == ["allow", "reject", "reject", "reject", "reject"]


@pytest.mark.parametrize("module, interface, method, function", SEAMS)
def test_every_seam_the_page_names_is_in_the_code(module, interface, method, function):
    loaded = importlib.import_module(module)
    stem = module.rsplit(".", 1)[1]
    assert f"`{stem}.py`" in PAGE or f"/{stem}.py`" in PAGE, f"the page does not name {stem}.py"
    if interface:
        assert f"{interface}" in PAGE and callable(getattr(getattr(loaded, interface), method))
    if function:
        assert f"{function}(" in PAGE
        parameters = inspect.signature(getattr(loaded, function)).parameters
        assert {"proposer", "llm", "coder"} & set(parameters), f"{function} takes no model"


def test_the_page_names_only_files_that_exist():
    for path in re.findall(r"`((?:chapters|tests|docs|agentic_spine)/[\w./]+)`", PAGE):
        assert (REPO / path).exists(), path
    for name in re.findall(r"`(ex\d\d_\w+\.py|capstone_core\.py)`", PAGE):
        assert list((REPO / "chapters").glob(f"*/{name}")), name
    assert (REPO / "chapters" / "ch08_tool_use" / "ex05_retries_idempotency.py").exists()
    assert (REPO / "chapters" / "ch08_tool_use" / "ex06_durable_replay.py").exists()
    # The page quotes the constant that names the mock as the model, and the version that validates again.
    from chapters.ch01_agentic_finance_framework import ex05_runtime_sequence
    assert f"`{ex05_runtime_sequence.MODEL_VERSION}`" in PAGE and "`MODEL_VERSION`" in PAGE
