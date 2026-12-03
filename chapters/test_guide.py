"""The guide helper, and the rules for a chapter's `overview.py`.

The second half runs on every chapter folder that has an `overview.py` and needs no Jupyter: the overview lists every
example once, its sections are the README's, its results and its claims are computed by calling the examples they name,
no number and no verdict is typed into a result, every claim holds, and every topic it points to in another chapter is
in that chapter's README.
"""
from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import pytest

from chapters import guide

CHAPTERS = Path(__file__).resolve().parent
OVERVIEWS = sorted(path.parent for path in CHAPTERS.glob("*/overview.py"))
BARE_NUMBER = re.compile(r"(?<![A-Za-z\d])\d")                      # "VaR95" is a name; "14.2%" is a result
VERDICT = re.compile(r"\b(allow|reject|escalate|rewrite|no-go|pass|fail)\b", flags=re.IGNORECASE)


# --------------------------------------------------------------------------- #
# The helper
# --------------------------------------------------------------------------- #
def sample(**changes) -> guide.Guide:
    steps = [guide.Step("First question", "Why it comes first.", [
                 guide.Entry("ex01_one", "The one", "A section", "What is one?", lambda: "1 & only")]),
             guide.Step("Second question", "What follows.", [
                 guide.Entry("ex02_two", "The two", "Another section", "What is two?", lambda: "2"),
                 guide.Entry("Section 7", "Not a module", "Elsewhere", "What else?", lambda: "seven")])]
    claims = [guide.Claim("One is one.", "ex01_one", lambda: True,
                          [("ch04_substrate_memory", "memory"), ("appA_technical_appendices", "replay")]),
              guide.Claim("Two is three.", ["ex01_one", "ex02_two"], lambda: False)]
    return guide.Guide(**{"steps": steps, "claims": claims, "focus": 2, **changes})


def test_a_long_cell_wraps_and_is_never_cut():
    long = "A sentence that is longer than its column can be, in a table that has " + "several words more " * 12
    text = repr(guide.table(["Name", "What it says"], [["first", long], ["second", "short"]]))
    assert max(map(len, text.splitlines())) <= guide.TEXT_WIDTH
    assert " ".join(text.split()).count(long.split()[-1]) == long.split().count(long.split()[-1])
    for word in long.split():
        assert word in text
    assert "..." not in text
    assert long.strip() in guide.table(["Name", "What it says"], [["first", long.strip()]])._repr_html_()


def test_columns_of_numbers_are_set_to_the_right_in_both_forms():
    made = guide.table(["Case", "Weight", "Status"], [["order", "14.2%", "reject"], ["counteroffer", "9.6%", "allow"]])
    assert made.numeric == [False, True, False]
    assert repr(made).splitlines() == ["Case          Weight  Status", "------------  ------  ------",
                                       "order          14.2%  reject", "counteroffer    9.6%  allow"]
    assert made._repr_html_().count("text-align: right") == 3         # the header and two cells


def test_amounts_in_a_table_are_not_typeset_as_a_formula():
    """Jupyter runs MathJax over HTML outputs: two bare dollar signs in a cell would set the words between them as a formula."""
    cell = "Notional $1,500,000.00 exceeds desk limit $1,000,000.00."
    made = guide.table(["In $", "Link"], [[cell, guide.Link("from $5 to $7", "a.py")], guide.Group("$1 and $2")], strong=[cell])
    assert "$" not in made._repr_html_().replace("<span>$</span>", "")
    assert made._repr_html_().replace("<span>$</span>", "$").count(cell) == 1 and cell in " ".join(repr(made).split())


def test_html_is_escaped_and_the_marked_words_stand_out():
    made = guide.table(["Check", "Result"], [["a < b", "pass"], ["<script>", "FAIL"]], strong=["FAIL"], quiet=["pass"])
    shown = made._repr_html_()
    assert "a &lt; b" in shown and "<script>" not in shown
    assert "<b>FAIL</b>" in shown and ">·</td>" in shown and ">pass<" not in shown
    assert "pass" in repr(made) and "FAIL" in repr(made)
    assert "<style" not in shown                                      # GitHub would drop it


def test_a_row_of_the_wrong_length_is_refused():
    with pytest.raises(ValueError, match="2 columns"):
        guide.table(["a", "b"], [["only one"]])


def test_the_outline_names_every_step_and_example_and_marks_the_focus():
    text = sample().outline()
    assert text.index("Part 1 · First question") < text.index("01  The one") < text.index("Part 2 · Second question")
    assert "Section 7  Not a module" in text
    assert "Part 2 · Second question   [the step the chapter turns on]" in text and text.count("turns on") == 1
    assert "\n  v\n" in text
    assert "\n  v\n" not in sample(linked=False, focus=None).outline()
    assert "turns on" not in sample(linked=False, focus=None).outline()


def test_at_a_glance_computes_each_result_when_it_is_called():
    calls = []
    step = guide.Step("Only step", "Idea.", [guide.Entry("ex01_one", "The one", "A section", "What?",
                                                         lambda: calls.append(1) or f"call {len(calls)}")])
    chapter = guide.Guide(steps=[step])
    assert not calls
    assert "call 1" in repr(chapter.at_a_glance()) and "call 2" in chapter.at_a_glance()._repr_html_()
    shown = sample().at_a_glance()._repr_html_()
    assert '<a href="ex01_one.py">The one</a>' in shown and "1 &amp; only" in shown
    assert "<td" in shown and "Not a module</a>" not in shown         # no module, no link
    assert chapter.at_a_glance().columns == ["", "Example", "Question", "Result, computed here", "In the book"]


def test_the_place_in_the_book_is_left_out_where_no_entry_has_one():
    step = guide.Step("Only step", "Idea.", [guide.Entry("3", "A section of a notebook", "", "What?", lambda: "this")])
    made = guide.Guide(steps=[step], subject="notebook", entry_header="Section").at_a_glance()
    assert made.columns == ["", "Section", "Question", "Result, computed here"]


def test_close_reports_a_claim_that_does_not_hold():
    made = sample(elsewhere_header="Elsewhere in the book").close()
    assert made.columns == ["What the chapter established", "Evidence", "Check, computed here", "Elsewhere in the book"]
    text, shown = repr(made), made._repr_html_()
    assert "holds" in text and "DOES NOT HOLD" in shown and "<b>DOES NOT HOLD</b>" in shown
    assert '<a href="../ch04_substrate_memory/ch04_substrate_memory.ipynb">Chapter 4: memory</a>' in shown
    assert "Appendix A: replay" in shown and "01 The one" in text
    no_links = sample(claims=[guide.Claim("One is one.", "ex01_one", lambda: True)]).close()
    assert no_links.columns == ["What the chapter established", "Evidence", "Check, computed here"]


def test_a_check_that_raises_is_not_reported_as_holding():
    def broken() -> bool:
        raise RuntimeError("the example failed")

    with pytest.raises(RuntimeError):
        sample(claims=[guide.Claim("One is one.", "ex01_one", broken)]).close()


@pytest.mark.parametrize("changes", [{}, {"linked": False, "focus": None}], ids=["argument", "reference"])
def test_the_map_is_a_png_with_the_outline_as_its_text(changes):
    pytest.importorskip("matplotlib")
    shown = sample(**changes).map()
    png, metadata = shown._repr_png_()
    assert png.startswith(b"\x89PNG") and metadata == {"width": 640}
    assert repr(shown) == sample(**changes).outline()
    assert sample(**changes).map().png == png                         # the same drawing every time


def test_a_map_leaves_the_readers_matplotlib_settings_alone():
    mpl = pytest.importorskip("matplotlib")
    before = dict(mpl.rcParams)
    sample().map()
    assert dict(mpl.rcParams) == before


def test_a_sign_the_first_font_lacks_is_drawn_with_the_second(recwarn):
    mpl = pytest.importorskip("matplotlib")
    with mpl.rc_context():
        guide.use_style()
        assert mpl.rcParams["font.family"][-1] == "DejaVu Sans" and len(mpl.rcParams["font.family"]) == 2
    entry = guide.Entry("ex01_one", "σ → ∞, Π_t", "A section", "What?", lambda: "this")
    guide.Guide(steps=[guide.Step("The set K ∩ σ", "λ ≤ 1.", [entry])]).map()
    assert not [w for w in recwarn if "missing from font" in str(w.message)]


def test_a_picture_shows_its_data_as_text():
    pytest.importorskip("matplotlib").use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    shown = guide.picture(fig, guide.table(["x", "y"], [["0", "0"], ["1", "1"]]))
    assert shown._repr_png_()[0].startswith(b"\x89PNG")
    assert repr(shown).splitlines()[0] == "x  y"
    assert fig.number not in plt.get_fignums()                        # closed, so it is not drawn twice


# --------------------------------------------------------------------------- #
# Every overview.py
# --------------------------------------------------------------------------- #
def described(folder: Path) -> guide.Guide:
    return importlib.import_module(f"chapters.{folder.name}.overview").chapter


def table_cells(line: str) -> list[str]:
    """The cells of one line of a markdown table, where `\\|` is a pipe inside a cell."""
    return [cell.strip().replace("\\|", "|") for cell in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def test_an_escaped_pipe_does_not_end_a_table_cell():
    assert table_cells(r"| A signal | `ex05_common.py` | Cov(E[A_i\|Z], Z) is (\|b\| <= 1/2) |") == [
        "A signal", "`ex05_common.py`", "Cov(E[A_i|Z], Z) is (|b| <= 1/2)"]


def readme_sections(folder: Path) -> dict[str, str]:
    """{example: the first column of its row in the README's table}."""
    sections = {}
    for line in (folder / "README.md").read_text(encoding="utf-8").splitlines():
        cells = table_cells(line)
        if line.startswith("|") and len(cells) == 3:
            sections.update({stem: cells[0] for stem in re.findall(r"`(ex\d\d_\w+)\.py`", cells[1])})
    return sections


def definitions(source: str) -> dict[str, ast.stmt]:
    """The functions of overview.py, and its other names: a slow run may be shared as `runs = lru_cache(None)(ex04.run)`."""
    found: dict[str, ast.stmt] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.FunctionDef):
            found[node.name] = node
        elif isinstance(node, ast.Assign):
            found.update({target.id: node for target in node.targets if isinstance(target, ast.Name)})
    return found


def overview_of(folder: Path) -> dict[str, ast.stmt]:
    return definitions((folder / "overview.py").read_text(encoding="utf-8"))


def examples_called(name: str, functions: dict[str, ast.stmt]) -> set[str]:
    """The exNN modules a function of overview.py uses, itself or through other names defined there."""
    used, seen, queue = set(), {name}, [name]
    while queue:
        for node in ast.walk(functions[queue.pop()]):
            if isinstance(node, ast.Name):
                used.add(node.id)
                if node.id in functions and node.id not in seen:
                    seen.add(node.id)
                    queue.append(node.id)
    return {name for name in used if re.fullmatch(r"ex\d\d", name)}


def typed_text(function: ast.FunctionDef) -> list[str]:
    """The words a function writes itself. Not its docstring, keys, comparisons, number formats or the plain arguments of
    a call, which look something up, and not the column names of a table."""
    skipped = {id(function.body[0])} if ast.get_docstring(function) else set()
    words, queue = [], [node for node in function.body if id(node) not in skipped]
    while queue:
        node = queue.pop()
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            words.append(node.value)
        elif isinstance(node, ast.Subscript):
            queue.append(node.value)
        elif isinstance(node, ast.FormattedValue):
            queue.append(node.value)
        elif isinstance(node, ast.Call):
            table = getattr(node.func, "attr", None) == "table"
            queue += [node.func, *(a for a in node.args[table:] if not isinstance(a, ast.Constant))]
        elif not isinstance(node, ast.Compare):
            queue += list(ast.iter_child_nodes(node))
    return words


def test_the_check_for_typed_results_finds_them():
    def typed(source: str) -> list[str]:
        words = typed_text(ast.parse(source).body[0])
        return [word for word in words if BARE_NUMBER.search(word) or VERDICT.search(word)]

    assert typed("def f():\n    return f'{x:.1%} of VaR95, {d[\"2nd\"]} rejected'\n") == []
    assert typed("def f():\n    n = run('case-1')\n    return 'yes' if n.status == 'reject' else f'no, {n:04d}'\n") == []
    assert typed("def f():\n    return f'NVDA 14.2% of {cap}'\n") and typed("def f():\n    return 'reject'\n")
    assert typed("def f():\n    return f'{n} cases' if n else 'all 5'\n")
    assert typed("def f():\n    return guide.table(['Case', 'allow'], [[c.name, c.n] for c in cases], strong=['reject'])\n") == []
    assert typed("def f():\n    return guide.table(['Case', 'Verdict'], [['the order', 'reject']])\n")


def test_a_result_may_share_a_cached_run():
    source = "shared = lru_cache(maxsize=None)(ex04.run)\n\n\ndef helper():\n    return shared()\n\n\ndef f():\n    return helper()\n"
    assert examples_called("f", definitions(source)) == {"ex04"}


@pytest.mark.parametrize("folder", OVERVIEWS, ids=lambda path: path.name)
def test_an_overview_lists_every_example_once_under_its_section(folder):
    chapter, sections = described(folder), readme_sections(folder)
    assert [entry.ref for entry in chapter.entries] == sorted(path.stem for path in folder.glob("ex[0-9][0-9]_*.py"))
    assert 2 <= len(chapter.steps) <= 4 and (chapter.focus is None or 1 <= chapter.focus <= len(chapter.steps))
    for entry in chapter.entries:
        assert entry.book in sections[entry.ref], f"{entry.ref}: {entry.book!r} is not in the README: {sections[entry.ref]!r}"
        assert entry.question.endswith("?")


@pytest.mark.parametrize("folder", OVERVIEWS, ids=lambda path: path.name)
def test_every_result_is_computed_by_its_example(folder):
    functions = overview_of(folder)
    for entry in described(folder).entries:
        name = entry.result.__name__
        assert entry.ref[:4] in examples_called(name, functions), f"{name}() does not call {entry.ref}"
        result = entry.result()
        assert result and "\n" not in result and len(result) <= 140, f"{name}(): {result!r}"


@pytest.mark.parametrize("folder", OVERVIEWS, ids=lambda path: path.name)
def test_no_result_and_no_cell_of_a_table_is_typed(folder):
    functions = overview_of(folder)
    tables = [name for name, node in functions.items() if any(isinstance(n, ast.Attribute) and n.attr == "table"
                                                              for n in ast.walk(node))]
    for name in {*(entry.result.__name__ for entry in described(folder).entries), *tables}:
        for word in typed_text(functions[name]):
            assert not BARE_NUMBER.search(word) and not VERDICT.search(word), f"{name}() types {word!r}"


@pytest.mark.parametrize("folder", OVERVIEWS, ids=lambda path: path.name)
def test_every_claim_is_checked_on_its_evidence_and_holds(folder):
    functions, chapter = overview_of(folder), described(folder)
    assert 2 <= len(chapter.claims) <= 6
    for claim in chapter.claims:
        name = claim.holds.__name__
        assert set(claim.refs) <= {entry.ref for entry in chapter.entries}
        assert {ref[:4] for ref in claim.refs} <= examples_called(name, functions), f"{name}() does not call all of {claim.refs}"
        assert claim.holds() is True, claim.text


@pytest.mark.parametrize("folder", OVERVIEWS, ids=lambda path: path.name)
def test_every_topic_elsewhere_is_in_that_chapters_readme(folder):
    for claim in described(folder).claims:
        for target, topic in claim.elsewhere:
            assert target != folder.name
            readme = " ".join((CHAPTERS / target / "README.md").read_text(encoding="utf-8").split()).lower()
            assert topic.lower() in readme, f"{target}/README.md does not mention {topic!r}"
