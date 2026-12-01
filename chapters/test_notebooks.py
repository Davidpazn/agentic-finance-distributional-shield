"""The chapter notebooks: one per chapter folder, every example run in the book's order, and stored
outputs that are what the code prints today.

Every notebook is executed and must run without an error. Its outputs are then compared as text
(printed output and the plain-text form of results) when this environment is the one that produced
them, recorded in the notebook's metadata (Python, numpy, platform): on another one a solver's
residual or a hash of floating-point rows can differ in its last digits, and the chapter tests are
what check the numbers there. Figures are never compared, warnings are ignored, and a cell tagged
`varies` is run but not compared (Appendix A's reproducibility verdict, for one, depends on the
state of the checkout). After an intended change to an example, re-execute its notebook:

    jupyter nbconvert --to notebook --execute --inplace chapters/<folder>/<folder>.ipynb

Skipped where Jupyter's notebook runner is not installed.
"""
from __future__ import annotations

import copy
import platform
import re
import sys
from pathlib import Path

import numpy
import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

CHAPTERS = sorted(path for path in Path(__file__).resolve().parent.iterdir()
                  if path.is_dir() and (path / "README.md").exists())
RUN_CELL = re.compile(r"from chapters\.(\w+) import (ex\d\d_\w+) as (ex\d\d)\n\n\3\.main\(\)")


def output_environment() -> str:
    """The environment whose outputs a notebook stores; the builder records the same string."""
    return (f"Python {sys.version_info.major}.{sys.version_info.minor}, numpy {numpy.__version__}, "
            f"{platform.system()} {platform.machine()}")


def read_notebook(chapter: Path):
    return nbformat.read(chapter / f"{chapter.name}.ipynb", as_version=4)


def text_outputs(cell) -> list[str]:
    """The cell's text outputs in order; printed text is joined, since Jupyter may split it into chunks."""
    texts, printing = [], False
    for output in cell.get("outputs", []):
        if output["output_type"] == "stream":
            if output["name"] == "stdout":                 # stderr (warnings) is skipped, not a break
                if printing:
                    texts[-1] += output["text"]
                else:
                    texts.append(output["text"])
                printing = True
            continue
        printing = False
        if output["output_type"] in ("execute_result", "display_data"):
            texts.append(output["data"].get("text/plain", ""))
        elif output["output_type"] == "error":
            texts.append(f"error: {output['ename']}")
    return texts


def test_every_chapter_folder_has_a_notebook():
    assert len(CHAPTERS) == 16
    assert all((chapter / f"{chapter.name}.ipynb").exists() for chapter in CHAPTERS)


@pytest.mark.parametrize("chapter", CHAPTERS, ids=lambda path: path.name)
def test_the_notebook_runs_every_example_in_book_order(chapter):
    runs = [RUN_CELL.fullmatch(cell.source) for cell in read_notebook(chapter).cells if cell.cell_type == "code"]
    runs = [match for match in runs if match]
    assert {match.group(1) for match in runs} == {chapter.name}
    assert [match.group(2) for match in runs] == sorted(path.stem for path in chapter.glob("ex[0-9][0-9]_*.py"))


@pytest.mark.parametrize("chapter", CHAPTERS, ids=lambda path: path.name)
def test_the_notebook_runs_and_prints_its_stored_outputs(chapter):
    stored = read_notebook(chapter)
    fresh = copy.deepcopy(stored)
    nbclient.NotebookClient(fresh, timeout=600, kernel_name="python3",
                            resources={"metadata": {"path": str(chapter)}}).execute()  # raises on any error
    recorded = stored.metadata.get("companion", {}).get("outputs_environment")
    assert recorded, "the notebook does not record the environment its outputs come from"
    for before, after in zip(stored.cells, fresh.cells):
        if before.cell_type != "code":
            continue
        assert not any(output["output_type"] == "error" for output in before.outputs), before.source[:80]
        if recorded == output_environment() and "varies" not in before.metadata.get("tags", []):
            assert text_outputs(after) == text_outputs(before), before.source[:80]
