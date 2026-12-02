"""The parts of a notebook that make it a guide: the map of a chapter's argument, its examples at a glance, its close.

Each chapter describes itself in `<folder>/overview.py` with a `Guide`: the steps of the argument, the question each
example answers and a function that computes the answer by calling the example, and the claims the chapter supports
with a function that checks them. The notebook then shows

    chapter.map()           # the steps and their examples, as one picture
    chapter.at_a_glance()   # one row per example: its question, its result, where it is in the book
    chapter.close()         # each claim, its evidence, checked again, and where the idea returns

`table` and `picture` give any other cell, or a function of `overview.py`, a rendered table or a figure with a text form. Everything returned here has
two forms: HTML or PNG for a notebook, and plain text for a terminal and for the notebook test.
"""
from __future__ import annotations

import html
import io
import logging
import re
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, NamedTuple, Optional, Sequence, Union

CHAPTERS = Path(__file__).resolve().parent
ROOT = CHAPTERS.parent
TEXT_WIDTH = 116                     # plain-text tables wrap their cells to stay within this many characters
_EXAMPLE = re.compile(r"ex(\d\d)_\w+")
_NUMBER = re.compile(r"[-+−±$]*\d[\d,.]*(e[-+]?\d+)?\s?(%|x|bp|M|bn|k)?|[-–·]|")


# --------------------------------------------------------------------------- #
# Tables and pictures, for any cell
# --------------------------------------------------------------------------- #
class Link(NamedTuple):
    """A table cell that links to a file next to the notebook; its text form is the text."""

    text: str
    href: str


class Group(str):
    """A table row of one cell that names the rows below it."""


Cell = Union[str, int, float, Link, Sequence[Link]]


def _html(text: str) -> str:
    """Text for an HTML cell. Jupyter looks for formulas in HTML outputs too, and in the spans a dollar sign opens none:
    "Notional $1,500,000.00 exceeds desk limit $1,000,000.00." stays text."""
    return html.escape(text).replace("$", "<span>$</span>")


def _links(cell: Cell) -> list[Link]:
    if isinstance(cell, Link):
        return [cell]
    return list(cell) if isinstance(cell, (list, tuple)) else []


def _plain(cell: Cell) -> str:
    return "; ".join(link.text for link in _links(cell)) if isinstance(cell, (list, tuple)) else str(cell)


class Table:
    """Rows of cells as an HTML table, and as an aligned plain-text table whose long cells wrap and are never cut."""

    def __init__(self, columns: Sequence[str], rows: Sequence[Union[Group, Sequence[Cell]]],
                 strong: Sequence[str] = (), quiet: Sequence[str] = ()):
        self.columns, self.strong, self.quiet = [str(c) for c in columns], set(strong), set(quiet)
        self.rows = [row if isinstance(row, Group) else list(row) for row in rows]
        wrong = [row for row in self.rows if not isinstance(row, Group) and len(row) != len(self.columns)]
        if wrong:
            raise ValueError(f"{len(self.columns)} columns, but a row has {len(wrong[0])} cells: {wrong[0]}")
        body = [row for row in self.rows if not isinstance(row, Group)]
        self.numeric = [bool(body) and all(_NUMBER.fullmatch(_plain(row[i])) for row in body)
                        for i in range(len(self.columns))]

    def _html_cell(self, cell: Cell) -> str:
        if _links(cell):
            return "<br>".join(f'<a href="{html.escape(link.href)}">{_html(link.text)}</a>' if link.href else
                               _html(link.text) for link in _links(cell))
        text = _plain(cell)
        return "·" if text in self.quiet else f"<b>{_html(text)}</b>" if text in self.strong else _html(text)

    def _repr_html_(self) -> str:
        """Plain elements and inline alignment only: GitHub drops style sheets from a notebook's outputs."""
        sides = [f'style="text-align: {"right" if n else "left"}; vertical-align: top"' for n in self.numeric]
        head = "".join(f"<th {side}>{_html(c)}</th>" for c, side in zip(self.columns, sides))
        lines = [f'<table>\n<thead><tr style="text-align: left">{head}</tr></thead>\n<tbody>']
        for row in self.rows:
            if isinstance(row, Group):
                lines.append(f'<tr><td colspan="{len(self.columns)}" style="text-align: left"><b>{_html(row)}</b></td></tr>')
            else:
                lines.append("<tr>" + "".join(f"<td {side}>{self._html_cell(cell)}</td>" for cell, side in zip(row, sides))
                             + "</tr>")
        return "\n".join([*lines, "</tbody>\n</table>"])

    def _widths(self) -> list[int]:
        """Natural column widths, the widest ones narrowed until the line fits, never below the longest word."""
        columns = [[name] + [_plain(row[i]) for row in self.rows if not isinstance(row, Group)]
                   for i, name in enumerate(self.columns)]
        widths = [max(map(len, cells)) for cells in columns]
        floors = [max([len(word) for cell in cells for word in cell.split()] or [1]) for cells in columns]
        while sum(widths) + 2 * (len(widths) - 1) > TEXT_WIDTH:
            wide = [i for i in range(len(widths)) if widths[i] > floors[i]]
            if not wide:
                break
            widths[max(wide, key=lambda i: widths[i])] -= 1
        return widths

    def __repr__(self) -> str:
        widths = self._widths()

        def lines_of(cells: Sequence[str]) -> list[str]:
            wrapped = [textwrap.wrap(cell, width, break_long_words=False, break_on_hyphens=False) or [""]
                       for cell, width in zip(cells, widths)]
            return ["  ".join((cell[i] if i < len(cell) else "").rjust(width) if number else
                              (cell[i] if i < len(cell) else "").ljust(width)
                              for cell, width, number in zip(wrapped, widths, self.numeric)).rstrip()
                    for i in range(max(map(len, wrapped)))]

        blocks = [[str(row)] if isinstance(row, Group) else lines_of([_plain(cell) for cell in row]) for row in self.rows]
        loose = any(len(block) > 1 for block in blocks)          # a blank line between rows once any of them wraps
        out = [*lines_of(self.columns), "  ".join("-" * width for width in widths)]
        for i, block in enumerate(blocks):
            out += ([""] if loose and i else []) + block
        return "\n".join(out)


def table(columns: Sequence[str], rows: Sequence[Union[Group, Sequence[Cell]]], strong: Sequence[str] = (),
          quiet: Sequence[str] = ()) -> Table:
    """A table for the last line of a cell. Cells are formatted strings; a column of numbers is set to the right.

    `strong` cells (a FAIL in an audit matrix) are bold and `quiet` ones (its passes) become a dot in the HTML form;
    the text form always keeps the words.
    """
    return Table(columns, rows, strong, quiet)


def use_style() -> None:
    """`figure_style.use()`, with a second font for the signs its first one lacks, such as a Greek letter or an arrow."""
    import matplotlib as mpl

    from chapters import figure_style

    figure_style.use()
    mpl.rcParams["font.family"] = [*mpl.rcParams["font.family"], "DejaVu Sans"]          # it comes with matplotlib


class Picture:
    """A figure as PNG with a text form: the notebook shows the image, a terminal and the notebook test read the text."""

    def __init__(self, fig: Any, text: Any, dpi: int = 200):
        from PIL import Image        # a dependency of matplotlib

        drawn, small = io.BytesIO(), io.BytesIO()
        fig.savefig(drawn, format="png", dpi=dpi)
        Image.open(drawn).convert("RGB").quantize(256, dither=0).save(small, "PNG", optimize=True)
        self.png, self.text, self.width = small.getvalue(), text, round(fig.get_figwidth() * 100)

    def _repr_png_(self) -> tuple[bytes, dict[str, int]]:
        return self.png, {"width": self.width}

    def __repr__(self) -> str:
        return str(self.text)


def picture(fig: Any, text: Any) -> Picture:
    """A pyplot figure for the last line of a cell, with what it shows as text: a `table` of its data, or a sentence."""
    from matplotlib import pyplot as plt

    shown = Picture(fig, text)
    plt.close(fig)                   # or the notebook would draw it a second time
    return shown


# --------------------------------------------------------------------------- #
# A chapter's description of itself
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Entry:
    """One example (or, in another notebook, one section): its question, its result and where it is in the book."""

    ref: str                         # the module, "ex02_admissible_set_shield", or any label, "Section 5"
    title: str                       # two to five words
    book: str                        # the section, in the words of the README's first column; "" where none applies
    question: str
    result: Callable[[], str]        # calls the example and returns one line
    href: Optional[str] = None       # a link for an entry that is not an example module

    @property
    def label(self) -> str:
        """02 for an example, the reference itself otherwise."""
        match = _EXAMPLE.fullmatch(self.ref)
        return match.group(1) if match else self.ref

    @property
    def link(self) -> Optional[str]:
        return self.href or (f"{self.ref}.py" if _EXAMPLE.fullmatch(self.ref) else None)


@dataclass(frozen=True)
class Step:
    """One step of the argument, and one part of the notebook."""

    title: str                       # two to six words
    idea: str                        # what the step contributes, in about ten words
    entries: Sequence[Entry]


@dataclass(frozen=True)
class Claim:
    """Something the chapter established: the example that is its evidence, a check, and where the idea comes back."""

    text: str
    evidence: Union[str, Sequence[str]]                         # one or more Entry.ref
    holds: Callable[[], bool]                                   # calls the example again
    elsewhere: Sequence[tuple[str, str]] = ()                   # (chapter folder, the topic in that README's words)

    @property
    def refs(self) -> list[str]:
        return [self.evidence] if isinstance(self.evidence, str) else list(self.evidence)


def chapter_name(folder: str) -> str:
    """"Chapter 4" for ch04_substrate_memory, "Appendix A" for appA_technical_appendices."""
    return f"Appendix {folder[3]}" if folder.startswith("app") else f"Chapter {int(folder[2:4])}"


@dataclass(frozen=True)
class Guide:
    """A chapter (or another notebook) on one page."""

    steps: Sequence[Step]
    claims: Sequence[Claim] = ()
    focus: Optional[int] = None      # the step the chapter turns on, counted from 1; tinted in the map
    linked: bool = True              # False for reference material: the steps are an order, not an argument
    subject: str = "chapter"         # what the map, the table and the close describe
    unit: str = "Part"
    entry_header: str = "Example"
    elsewhere_header: str = "Where the idea returns"
    chapters: str = ".."             # from the notebook's folder to chapters/

    @property
    def entries(self) -> list[Entry]:
        return [entry for step in self.steps for entry in step.entries]

    def link(self, ref: str) -> Link:
        """An example as a table cell: "02 The admissible set", linked to its module."""
        entry = next(entry for entry in self.entries if entry.ref == ref)
        return Link(f"{entry.label} {entry.title}", entry.link or "")

    def heading(self, number: int) -> str:
        """The name of a step, as the map, the table and the notebook's headings write it."""
        return f"{self.unit} {number} · {self.steps[number - 1].title}"

    def outline(self) -> str:
        """The map in words."""
        lines = []
        for number, step in enumerate(self.steps, start=1):
            turn = f"   [the step the {self.subject} turns on]" if number == self.focus else ""
            lines += [f"{self.heading(number)}{turn}", *textwrap.wrap(step.idea, 100, initial_indent="    ",
                                                                      subsequent_indent="    ")]
            lines += [f"      {entry.label}  {entry.title}" for entry in step.entries]
            if self.linked and number < len(self.steps):
                lines.append("  |")
                lines.append("  v")
        return "\n".join(lines)

    def map(self) -> Picture:
        """The steps as boxes from top to bottom, joined by arrows when one leads to the next, with their examples."""
        fonts = logging.getLogger("matplotlib.font_manager")
        level = fonts.level
        fonts.setLevel(logging.ERROR)                                    # the second font has no medium weight; that is fine
        try:
            return Picture(_draw_map(self), self.outline())
        finally:
            fonts.setLevel(level)

    def at_a_glance(self) -> Table:
        """One row per example, grouped by step. Every result is computed now, by the function in its entry.

        The place in the book comes last: each example repeats it under its heading, and a phone cuts off the last column.
        """
        placed = any(entry.book for entry in self.entries)
        rows: list[Any] = []
        for number, step in enumerate(self.steps, start=1):
            rows.append(Group(self.heading(number)))
            rows += [[entry.label, Link(entry.title, entry.link) if entry.link else entry.title,
                      entry.question, entry.result(), *([entry.book] if placed else [])] for entry in step.entries]
        return Table(["", self.entry_header, "Question", "Result, computed here", *(["In the book"] if placed else [])], rows)

    def close(self) -> Table:
        """One row per claim: its evidence, whether its check holds in this run, and where the idea is in other chapters."""
        header = [f"What the {self.subject} established", "Evidence", "Check, computed here"]
        rows: list[list[Any]] = []
        for claim in self.claims:
            rows.append([claim.text, [self.link(ref) for ref in claim.refs], "holds" if claim.holds() else "DOES NOT HOLD"])
        if any(claim.elsewhere for claim in self.claims):
            header.append(self.elsewhere_header)
            for row, claim in zip(rows, self.claims):
                row.append([Link(f"{chapter_name(folder)}: {topic}", f"{self.chapters}/{folder}/{folder}.ipynb")
                            for folder, topic in claim.elsewhere] or "")
        return Table(header, rows, strong=["DOES NOT HOLD"])


# --------------------------------------------------------------------------- #
# Drawing the map
# --------------------------------------------------------------------------- #
_WIDTH, _MARGIN, _PAD, _GAP = 640.0, 4.0, 12.0, 15.0             # in pixels of the picture at full width, as all sizes below
_TITLE, _IDEA, _ITEM = (20.0, 25.0), (15.5, 19.0), (16.5, 22.0)  # (letter size, line height): a phone shows about half of it


def _draw_map(guide: Guide) -> Any:
    """One box per step, from top to bottom: its title and idea, and its examples beside them.

    Boxes are thin ink outlines, the focal one has the mineral outline and a light tint; arrowheads are solid triangles.
    """
    import matplotlib as mpl
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import FontProperties, fontManager
    from matplotlib.patches import Polygon, Rectangle

    from chapters import figure_style as style

    with mpl.rc_context():
        use_style()
        family = mpl.rcParams["font.family"]
        medium = any(f.name == family[0] and f.weight in (500, "medium") for f in fontManager.ttflist)
        measure = FigureCanvasAgg(Figure(dpi=100)).get_renderer()

        def font(size: float, weight: str = "normal") -> FontProperties:
            return FontProperties(family=family, size=0.72 * size, weight=weight if medium else "normal")      # 72 points, 100 pixels

        def wide(text: str, props: FontProperties) -> float:
            return measure.get_text_width_height_descent(text, props, ismath=False)[0]

        def wrap(text: str, width: float, props: FontProperties) -> list[str]:
            lines = [""]
            for word in text.split():
                longer = f"{lines[-1]} {word}".strip()
                if lines[-1] and wide(longer, props) > width:
                    lines.append(word)
                else:
                    lines[-1] = longer
            return lines

        left, middle = _MARGIN + _PAD + 22, _MARGIN + 0.55 * _WIDTH           # where the title and the examples start
        names = middle + 10 + max(wide(entry.label, font(_ITEM[0])) for entry in guide.entries)
        blocks = []
        for step in guide.steps:
            title = wrap(step.title, middle - 14 - left, font(_TITLE[0], "medium"))
            idea = wrap(step.idea, middle - 14 - left, font(_IDEA[0]))
            items = [(entry.label if i == 0 else "", line) for entry in step.entries
                     for i, line in enumerate(wrap(entry.title, _WIDTH - _MARGIN - 6 - names, font(_ITEM[0])))]
            tall = max(len(title) * _TITLE[1] + 2 + len(idea) * _IDEA[1], 2 + len(items) * _ITEM[1])
            blocks.append((title, idea, items, tall + 2 * _PAD - 4))
        height = 2 * _MARGIN + sum(block[-1] for block in blocks) + _GAP * (len(blocks) - 1)

        fig = Figure(figsize=(_WIDTH / 100, height / 100), facecolor=style.GROUND)
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set(xlim=(0, _WIDTH), ylim=(height, 0))
        ax.axis("off")

        def write(x: float, y: float, text: str, size: float, color: str, weight: str = "normal") -> None:
            ax.text(x, y, text, fontproperties=font(size, weight), color=color, va="center", ha="left", parse_math=False)

        top = _MARGIN
        for number, (title, idea, items, tall) in enumerate(blocks, start=1):
            focal = guide.focus == number
            ax.add_patch(Rectangle((_MARGIN, top), _WIDTH - 2 * _MARGIN, tall, facecolor="#E8EDEB" if focal else "none",
                                   edgecolor=style.FOCAL_COLOR if focal else style.INK, linewidth=1.3 if focal else 0.8))
            y = top + _PAD - 2 + _TITLE[1] / 2
            write(_MARGIN + _PAD, y, str(number), _TITLE[0], style.FOCAL_DEEP, "medium")
            for line in title:
                write(left, y, line, _TITLE[0], style.INK, "medium")
                y += _TITLE[1]
            y += 2 + (_IDEA[1] - _TITLE[1]) / 2
            for line in idea:
                write(left, y, line, _IDEA[0], style.INK_SECONDARY)
                y += _IDEA[1]
            y = top + _PAD - 2 + _TITLE[1] / 2
            for label, line in items:
                write(middle, y, label, _ITEM[0], style.FOCAL_DEEP)
                write(names, y, line, _ITEM[0], style.INK)
                y += _ITEM[1]
            top += tall
            if guide.linked and number < len(blocks):
                x = _MARGIN + _PAD + 5
                ax.plot([x, x], [top, top + _GAP - 7], color=style.INK, linewidth=0.8, solid_capstyle="butt")
                ax.add_patch(Polygon([(x, top + _GAP), (x - 4, top + _GAP - 7), (x + 4, top + _GAP - 7)], closed=True,
                                     facecolor=style.INK, edgecolor="none"))
            top += _GAP
        FigureCanvasAgg(fig)
        return fig
