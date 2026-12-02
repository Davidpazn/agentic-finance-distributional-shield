r"""The chapter notebooks: one per chapter folder, every example run in the order of its number, and
stored outputs that are what the code prints today.

Every notebook is executed and must run without an error. Its outputs are then compared as text
(printed output and the plain-text form of results) when this environment is the one that produced
them, recorded in the notebook's metadata (Python, numpy, platform): on another one a solver's
residual or a hash of floating-point rows can differ in its last digits, and the chapter tests are
what check the numbers there. Figures are never compared, warnings are ignored, and a cell tagged
`varies` is run but not compared (Appendix A's reproducibility verdict, for one, depends on the
state of the checkout). After an intended change to an example, run its notebook again, with Python 3.12
and the packages of `requirements.lock`, where the stored outputs come from:

    .venv/bin/jupyter nbconvert --to notebook --execute --inplace \
      --ExecutePreprocessor.record_timing=False chapters/<folder>/<folder>.ipynb

and, if the lines shown above its run cell changed, copy them from the module into that cell.

A notebook whose metadata says `companion.guide: 1` is also a guide to its chapter: it opens with the
map and the at-a-glance table of the chapter's `overview.py` (`chapters/guide.py`), its parts are the
steps of that map, every example shows the lines of its module that decide, and it ends with the claims
the chapter supports. For those notebooks the structure is checked too, against `overview.py`, the
README and the modules, so none of the committed text can fall behind the code, and so are the dollar
signs around the formulas in their text.

Skipped where Jupyter's notebook runner is not installed.
"""
from __future__ import annotations

import ast
import copy
import html
import importlib
import platform
import re
import sys
from pathlib import Path
from typing import Optional

import numpy
import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

CHAPTERS = sorted(path for path in Path(__file__).resolve().parent.iterdir()
                  if path.is_dir() and (path / "README.md").exists())
BOOK_ORDER = sorted(CHAPTERS, key=lambda path: (path.name.startswith("app"), path.name))       # the appendix closes the book
RUN_CELL = re.compile(r"from chapters\.(\w+) import (ex\d\d_\w+) as (ex\d\d)\n\n\3\.main\(\)")


def output_environment() -> str:
    """This environment, in the words of a notebook's metadata, `companion.outputs_environment`.

    Where the two are equal, the stored outputs are compared with a fresh run. Anyone who stores outputs of another
    environment writes this string there by hand: executing a notebook does not update it.
    """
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
def test_the_notebook_runs_every_example_in_the_order_of_its_number(chapter):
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


# --------------------------------------------------------------------------- #
# Notebooks that are a guide to their chapter
# --------------------------------------------------------------------------- #
GUIDES = [chapter for chapter in CHAPTERS if read_notebook(chapter).metadata.get("companion", {}).get("guide") == 1]
EXCERPT = re.compile(r"^```python\n(.*?)^```$", flags=re.MULTILINE | re.DOTALL)
IN_FUNCTION = re.compile(r"# in ([\w.]+)\(\)")
CODE = re.compile(r"(?ms)^```.*?^```$|`[^`\n]*`")
FORMULA = re.compile(r"(?s)\$\$(.+?)\$\$|\$([^$]+)\$")                                      # display, inline
UPRIGHT = re.compile(r"\\(?:text|textit|textbf|texttt|mathrm|mathsf|mathbf|mathtt|operatorname\*?|begin|end)"
                     r"\s*\{[^{}]*\}|\\[A-Za-z]+")
# Sentences that every guide has; the second one where the map has a tinted step.
README_LINE = "The [README](README.md) maps every example to its section and notes where the code and the printed text differ."
TINTED_LINE = "In the map, the tinted step is the one the {subject} turns on."


def functions(source: str) -> dict[str, ast.AST]:
    """Every module-level function, class and method of a module by name: "pi", "OrderAdapter", "OrderAdapter.submit"."""
    callables, found = (ast.FunctionDef, ast.AsyncFunctionDef), {}
    for node in ast.parse(source).body:
        if isinstance(node, (*callables, ast.ClassDef)):
            found[node.name] = node
        for inner in node.body if isinstance(node, ast.ClassDef) else ():
            if isinstance(inner, callables):
                found[f"{node.name}.{inner.name}"] = inner
    return found


def beside(module: Path) -> dict[str, str]:
    """The source of the other modules of its folder that an example imports, by name."""
    names = set()
    for node in ast.walk(ast.parse(module.read_text(encoding="utf-8"))):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= set((getattr(node, "module", None) or "").split(".")) | {alias.name.split(".")[-1] for alias in node.names}
    return {path.stem: path.read_text(encoding="utf-8") for path in sorted(module.parent.glob("*.py"))
            if path.stem in names and path != module}


def runs_from_main(source: str, others: Optional[dict[str, str]] = None) -> set[str]:
    """What main() can reach by the names it uses: functions, classes with their methods, constants; "scenario.price" for
    what is in another module of the folder."""
    nodes = {}
    for prefix, text in [("", source), *((f"{name}.", text) for name, text in (others or {}).items())]:
        nodes.update({prefix + name: node for name, node in functions(text).items()})
        for statement in ast.parse(text).body:                   # a constant such as CHECKS = {...} names functions too
            if isinstance(statement, (ast.Assign, ast.AnnAssign)):
                targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
                nodes.update({prefix + n.id: statement for target in targets for n in ast.walk(target)
                              if isinstance(n, ast.Name)})
    reached, queue = {"main"}, ["main"]
    while queue:
        current = queue.pop()
        used = {getattr(n, "id", getattr(n, "attr", None)) for n in ast.walk(nodes[current])
                if isinstance(n, (ast.Name, ast.Attribute))}
        for name in nodes:
            if name not in reached and (name.split(".")[-1] in used or name.startswith(f"{current}.")):
                reached.add(name)
                queue.append(name)
    return reached


def is_run_of(lines: list[str], source: list[str]) -> bool:
    """The lines, all moved right by the same amount, follow each other in the source."""
    for start in range(len(source) - len(lines) + 1):
        indent = source[start][:len(source[start]) - len(source[start].lstrip())]
        if all(there == (indent + here if here else "") for here, there in zip(lines, source[start:])):
            return True
    return False


def excerpt_runs(excerpt: str) -> list[tuple[str, list[str]]]:
    """The runs of consecutive lines in an excerpt, each with the function it is from ("" for the module itself).

    A run is announced by `# in name()`, by `# at module level`, or by `# ...` when it is further down in the function of
    the run before; one that opens with the function's own `def` or `class` needs no announcement.
    """
    runs: list[tuple[str, list[str]]] = []
    for before, line in zip(["", *excerpt.splitlines()], excerpt.splitlines()):
        named, opened = IN_FUNCTION.fullmatch(line), re.match(r"(?:async def|def|class) (\w+)", line)
        if named or line == "# at module level":
            runs.append((named.group(1) if named else "", []))
        elif line == "# ..." and runs:
            runs.append((runs[-1][0], []))
        elif opened and not before:
            runs.append((opened.group(1), [line]))
        elif runs:
            runs[-1][1].append(line)
        else:
            raise ValueError(f"nothing says which function this line is from: {line}")
    for _, lines in runs:
        while lines and not lines[-1]:
            lines.pop()
    return runs


def excerpt_problems(excerpt: str, source: str, others: Optional[dict[str, str]] = None) -> list[str]:
    """What is wrong with the lines a notebook shows for an example, read against its module as it is today.

    `others` are the modules of the folder that the example imports; a run from one of them says `# in scenario.price()`.
    """
    reached, problems = runs_from_main(source, others), []
    nodes, texts = functions(source), {}
    for module, text in (others or {}).items():
        nodes.update({f"{module}.{name}": node for name, node in functions(text).items()})
        texts.update({f"{module}.{name}": text for name in functions(text)})
    runs = excerpt_runs(excerpt)
    for owner, lines in runs:
        body = texts.get(owner, source).splitlines()
        if owner and owner not in nodes:
            problems.append(f"the module has no {owner}()")
            continue
        if owner and owner not in reached:
            problems.append(f"main() does not run {owner}()")
        if owner:
            body = body[nodes[owner].lineno - 1:nodes[owner].end_lineno]
        if not lines or not is_run_of(lines, body):
            problems.append(f"not consecutive lines of {owner or 'the module'}: {lines[0].strip()[:60] if lines else 'nothing'}")
    return problems if runs else ["empty"]


def overview(chapter: Path):
    return importlib.import_module(f"chapters.{chapter.name}.overview").chapter


def links(text: str) -> list[str]:
    """The targets of the links in a markdown cell. Code is left out, `gates["identity"](*content)` is a call, and so are
    formulas."""
    return re.findall(r"\]\(([^)\s]+)\)", FORMULA.sub("", CODE.sub("", text)))


def ordinary_words(formula: str) -> list[str]:
    """Words that are no part of a formula: they are there because a dollar sign before them opened one by accident."""
    return re.findall(r"[A-Za-z]{4,}|[A-Za-z]{2,} +[A-Za-z]{2,}", UPRIGHT.sub(" ; ", formula))


def tex_problems(text: str) -> list[str]:
    """What would keep the formulas of a markdown cell from being typeset, or typeset something that is no formula.

    Formulas are written $...$, or $$...$$ on lines of their own. Amounts of money are written with USD: markdown takes the
    backslash off an escaped dollar sign before MathJax looks for pairs of them.
    """
    prose = CODE.sub("", text)
    problems = [f"Jupyter and GitHub show {sign} as it is; write $...$"
                for sign in sorted(set(re.findall(r"(?<!\\)\\[()\[\]]", prose)))]
    if r"\$" in prose:
        problems.append(r"\$ is a dollar sign again when the formulas are looked for; write USD")
    if prose.count("$") % 2:
        return [*problems, "an odd number of dollar signs; write an amount with USD"]
    for display, inline in FORMULA.findall(prose):
        words = ordinary_words(display or inline)
        if words:
            problems.append(f"{words[0]!r} between dollar signs would be set as a product of letters; "
                            r"if it belongs there, write \mathrm{...} or \text{...}")
        if inline and (inline != inline.strip() or re.search(r"\n\s*\n", inline)):
            problems.append(f"no space inside the dollar signs of a formula: ${inline[:40]}$")
    return problems


def linked_files(cells) -> list[str]:
    """Every relative link of a notebook, in its markdown and in its HTML tables."""
    found = []
    for cell in cells:
        found += links(cell.source) if cell.cell_type == "markdown" else []
        for output in cell.get("outputs", []):
            found += re.findall(r'href="([^"]+)"', output.get("data", {}).get("text/html", ""))
    return [target for target in found if not target.startswith("http")]


def test_a_call_in_an_excerpt_is_not_a_link():
    text = ("See [`ex06_bus.py`](ex06_bus.py) and `table[key](**options)`.\n\n```python\n# in Bus.send()\n"
            "handler = self.schemas[(env.msg_type, env.schema_version)](**env.body)\n```\n\n[All chapters](../README.md)")
    assert links(text) == ["ex06_bus.py", "../README.md"]


def test_dollar_signs_that_break_the_typesetting_are_caught():
    display = "$$\n\\Pi_t(\\tilde a_t) = \\arg\\min_{a} D_t(a, \\tilde a_t)\n$$"
    for good in ("no formula, and USD 5", rf"$\mathcal{{K}}_t$ and {display} and $1-\alpha$ [link](README.md)",
                 "`$a`, and in code\n\n```python\nprint(f'${x:,.0f}')\n```\n",
                 r"$\mathrm{supp}(m)$, $\operatorname{CVaR}_{0.95}$, $F_{max}$",
                 r"$$\begin{aligned} a &= b \\[2pt] c &= d \end{aligned}$$"):
        assert tex_problems(good) == [], good
    for bad in (r"\(K_t\)", r"\[K_t\]", "$K_t", "it costs $5", r"from \$5 to \$7", "it sells $5 and buys for $7",
                "from $a $ to $b$", "$argmax_a$", "a notional of $1,000 exceeds the desk limit of $500"):
        assert tex_problems(bad), bad
    assert links(r"$\mathbb{E}[X](t)$ and [README](README.md)") == ["README.md"]


@pytest.mark.parametrize("chapter", GUIDES, ids=lambda path: path.name)
def test_the_formulas_of_a_guide_are_typeset(chapter):
    for cell in read_notebook(chapter).cells:
        if cell.cell_type == "markdown":
            assert not tex_problems(cell.source), f"{tex_problems(cell.source)} in: {cell.source[:80]}"


def test_a_chapter_with_an_overview_has_a_guide():
    assert GUIDES == [chapter for chapter in CHAPTERS if (chapter / "overview.py").exists()]


@pytest.mark.parametrize("chapter", GUIDES, ids=lambda path: path.name)
def test_a_guide_opens_with_the_map_and_the_examples_at_a_glance(chapter):
    cells, described = read_notebook(chapter).cells, overview(chapter)
    code = [cell for cell in cells if cell.cell_type == "code"]
    assert code[0].source.endswith("\nchapter.map()") and code[1].source == "chapter.at_a_glance()"
    assert [cell.cell_type for cell in cells[:4]] == ["markdown", "code", "markdown", "code"]
    readme = (chapter / "README.md").read_text(encoding="utf-8").splitlines()
    assert cells[0].source.splitlines()[0] == readme[0]
    assert README_LINE in cells[0].source.splitlines() and "## Notes on the text" in readme
    assert cells[2].source.startswith(TINTED_LINE.format(subject=described.subject)) == (described.focus is not None)
    for number, step in enumerate(described.steps, start=1):
        assert f"{described.unit} {number}: {step.title} (" in cells[0].source.splitlines()[-1]

    (drawn,), (listed,) = code[0].outputs, code[1].outputs
    assert "image/png" in drawn["data"] and drawn["data"]["text/plain"] == described.outline()
    assert "text/html" in listed["data"]
    table = listed["data"]["text/html"]
    for number, step in enumerate(described.steps, start=1):
        assert described.heading(number) in table
        for entry in step.entries:
            assert f'<a href="{entry.link}">{html.escape(entry.title)}</a>' in table


@pytest.mark.parametrize("chapter", GUIDES, ids=lambda path: path.name)
def test_the_parts_of_a_guide_are_the_steps_of_its_map(chapter):
    """Headings, and under them the run cells: nothing is in the map that is not in the notebook, and in that order."""
    described, found = overview(chapter), []
    for cell in read_notebook(chapter).cells:
        heading = re.match(r"## (.+)\n\n(.+)", cell.source) if cell.cell_type == "markdown" else None
        run = RUN_CELL.fullmatch(cell.source) if cell.cell_type == "code" else None
        if heading and heading.group(1).startswith(f"{described.unit} "):
            found.append((heading.group(1), []))
        elif run:
            found[-1][1].append(run.group(2))
    assert found == [(described.heading(number), [entry.ref for entry in step.entries])
                     for number, step in enumerate(described.steps, start=1)]


@pytest.mark.parametrize("chapter", GUIDES, ids=lambda path: path.name)
def test_a_guide_shows_the_lines_that_decide_as_they_are_in_the_module(chapter):
    cells = read_notebook(chapter).cells
    by_ref = {entry.ref: entry for entry in overview(chapter).entries}
    for before, cell in zip(cells, cells[1:]):
        run = RUN_CELL.fullmatch(cell.source) if cell.cell_type == "code" else None
        if not run:
            continue
        stem = run.group(2)
        assert before.source.startswith(f"### {by_ref[stem].label} · {by_ref[stem].title}\n")
        assert f"]({stem}.py)" in before.source
        excerpts = EXCERPT.findall(before.source)
        assert len(excerpts) == 1, f"{stem}: the cell above the run cell shows one excerpt of the module"
        module = chapter / f"{stem}.py"
        problems = excerpt_problems(excerpts[0], module.read_text(encoding="utf-8"), beside(module))
        assert not problems, f"{stem}: {problems}; show the module's lines as they are now"


@pytest.mark.parametrize("chapter", GUIDES, ids=lambda path: path.name)
def test_a_guide_closes_with_its_claims_and_links_to_its_neighbours(chapter):
    cells, described = read_notebook(chapter).cells, overview(chapter)
    (close,) = [cell for cell in cells if cell.source == "chapter.close()"]
    runs = [index for index, cell in enumerate(cells) if RUN_CELL.fullmatch(cell.source)]
    assert cells.index(close) > runs[-1]
    assert "](overview.py)" in cells[cells.index(close) - 1].source                  # where a reader finds what was checked
    assert not any(cell.source.startswith(f"## {described.unit} ") for cell in cells[cells.index(close) - 1:])
    table = close.outputs[0]["data"]["text/html"]
    assert all(html.escape(claim.text) in table for claim in described.claims)
    assert table.count(">holds<") == len(described.claims)

    place = BOOK_ORDER.index(chapter)
    neighbours = [other.name for other in BOOK_ORDER[max(place - 1, 0):place + 2] if other != chapter]
    for cell in (cells[0], cells[-1]):
        assert re.findall(r"\]\(\.\./(\w+)/\1\.ipynb\)", cell.source) == neighbours
    for target in linked_files(cells):
        assert not target.startswith("#"), "GitHub gives a notebook's headings no ids: a #link leads out of the notebook"
        assert (chapter / target).exists(), target


def test_an_excerpt_that_fell_behind_its_module_is_caught():
    """The check itself, on a small module: verbatim lines pass; an edited, reordered or unused one does not."""
    module = (
        "LIMIT = 10\n\n\ndef gate(x):\n    \"\"\"The gate.\"\"\"\n    if x > LIMIT:\n        return 'reject'\n    return 'allow'\n\n\n"
        "class Desk:\n    def send(self, x):\n        status = gate(x)\n        return status\n\n\n"
        "def unused():\n    return 1\n\n\ndef main():\n    print(Desk().send(3))\n")
    good = "# in gate()\nif x > LIMIT:\n    return 'reject'\nreturn 'allow'\n\n# in Desk.send()\nstatus = gate(x)\n"
    assert excerpt_problems(good, module) == []
    assert excerpt_problems("# in Desk.send()\nreturn status\n\ndef gate(x):\n    \"\"\"The gate.\"\"\"\n", module) == []
    assert excerpt_problems("# at module level\nLIMIT = 10\n\n# in gate()\nif x > LIMIT:\n\n# ...\nreturn 'allow'\n", module) == []
    for bad in (good.replace("> LIMIT", ">= LIMIT"), good.replace("if x > LIMIT:\n", ""), "# in gate()\nreturn status\n",
                "# in unused()\nreturn 1\n", "# in other()\nreturn 1\n", "# in gate()\n", "# at module level\nLIMIT = 11\n", ""):
        assert excerpt_problems(bad, module), bad
    with pytest.raises(ValueError, match="which function"):
        excerpt_problems("return 'allow'\n", module)


def test_an_excerpt_may_come_from_a_special_method_or_a_module_beside_the_example():
    """Python calls `__call__` without naming it; and the rule that decides may be in the chapter's shared module."""
    example = ("from .env import project\n\n\nclass Shield:\n    def __call__(self, x):\n        return project(x)\n\n\n"
               "def main():\n    shield = Shield()\n    print(shield(3))\n")
    others = {"env": "def project(x):\n    return min(x, 2)\n\n\ndef unused(x):\n    return x\n"}
    assert excerpt_problems("# in Shield.__call__()\nreturn project(x)\n", example, others) == []
    assert excerpt_problems("# in env.project()\nreturn min(x, 2)\n", example, others) == []
    assert excerpt_problems("# in env.project()\nreturn min(x, 3)\n", example, others)
    assert excerpt_problems("# in env.unused()\nreturn x\n", example, others)
    assert excerpt_problems("# in env.project()\nreturn min(x, 2)\n", example)
