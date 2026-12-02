"""The drawing half of make_guide.py: a map of parts, a board of decisions and the links between the notebooks.

Nothing here knows what the notebooks say: every text comes from make_guide.py. The look is that of the maps in the
chapter notebooks: the colours and the font of chapters/figure_style.py, thin ink outlines, one focal box in teal with
a tint, small solid arrowheads, and type that is still readable when a phone shows the picture at half its width.
Positions are in CSS pixels, with the origin at the top left.
"""
from __future__ import annotations

import io
import json
from collections import Counter
from typing import Callable, Dict, List, NamedTuple, Sequence, Tuple

import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from chapters import figure_style
from chapters.figure_style import FOCAL_COLOR, FOCAL_DEEP, GROUND, INK, INK_SECONDARY, RULE

TINT = "#E8EDEB"        # the focal teal at 7% on the ground
WIDTH = 640             # of every picture, in CSS pixels; the notebooks show them at this width
SCALE = 2               # PNG pixels per CSS pixel
POINTS = 0.72           # points per CSS pixel at 100 dpi
SMALL, TITLE = 15.5, 20  # the two type sizes
LINE = 19.5             # between two lines of small text
EDGE, PAD = 4, 12       # from the picture to its boxes, and from a box to its text

Point = Tuple[float, float]


class Canvas:
    """A drawing that remembers its text, so that a test can compare it without comparing pixels."""

    def __init__(self, height: float) -> None:
        self.figure = Figure(figsize=(WIDTH / 100, height / 100), dpi=100, facecolor=GROUND)
        FigureCanvasAgg(self.figure)
        self.axes = self.figure.add_axes([0, 0, 1, 1])
        self.axes.set(xlim=(0, WIDTH), ylim=(height, 0))
        self.axes.axis("off")
        self.texts: List[str] = []
        self._limits: list = []

    def text(self, x: float, y: float, text: str, size: float = SMALL, color: str = INK_SECONDARY, weight: int = 400,
             align: str = "left", until: float = WIDTH - EDGE - PAD) -> None:
        """Text on the baseline y, which may not run past `until`."""
        drawn = self.axes.text(x, y, text, fontsize=size * POINTS, fontweight=weight, color=color, ha=align,
                               va="baseline")
        self.texts.append(text)
        self._limits.append((drawn, until))

    def line(self, *points: Point, color: str = INK) -> None:
        xs, ys = zip(*points)
        self.axes.plot(xs, ys, color=color, linewidth=POINTS, solid_capstyle="butt", solid_joinstyle="miter")

    def arrow(self, *points: Point) -> None:
        """A line through the points, along the axes, that ends in a small solid triangle."""
        (x0, y0), (x1, y1) = points[-2:]
        dx, dy = (x1 > x0) - (x1 < x0), (y1 > y0) - (y1 < y0)
        x, y = x1 - 8 * dx, y1 - 8 * dy
        self.line(*points[:-1], (x, y))
        self.axes.fill([x1, x - 4 * dy, x + 4 * dy], [y1, y - 4 * dx, y + 4 * dx], color=INK, linewidth=0)

    def box(self, x: float, y: float, width: float, height: float, focal: bool = False, dashed: bool = False) -> None:
        edge = FOCAL_COLOR if focal else INK_SECONDARY if dashed else INK
        self.axes.add_patch(Rectangle(
            (x, y), width, height, facecolor=TINT if focal else "none", edgecolor=edge,
            linewidth=(1.5 if focal else 1) * POINTS, linestyle=(0, (4, 3)) if dashed else "-"))

    def square(self, x: float, y: float, side: float, color: str, hollow: bool) -> None:
        self.axes.add_patch(Rectangle((x, y), side, side, facecolor="none" if hollow else color, edgecolor=color,
                                      linewidth=POINTS))

    def check_fit(self) -> None:
        """Refuse a picture whose text runs out of its box. Only meaningful with the font it was laid out for."""
        renderer = self.figure.canvas.get_renderer()
        for drawn, until in self._limits:
            excess = drawn.get_window_extent(renderer).x1 - until       # at 100 dpi a pixel is a CSS pixel
            if excess > 0:
                raise SystemExit(f"text runs {excess:.0f} px too far: {drawn.get_text()!r}")

    def png(self) -> bytes:
        file = io.BytesIO()
        self.figure.savefig(file, dpi=100 * SCALE, format="png",
                            metadata={"Software": None, "Description": json.dumps(self.texts)})
        return file.getvalue()


def in_house_style(draw: Callable[[], Dict[str, Canvas]]) -> Dict[str, Canvas]:
    with mpl.rc_context():
        figure_style.use()
        return draw()


# --- the map ----------------------------------------------------------------------------------------------------

class Step(NamedTuple):
    letter: str
    title: str
    idea: str
    lines: Sequence[Tuple[str, str]]    # a section number, which may be empty, and a text
    focal: bool = False
    elsewhere: bool = False             # only in another notebook


class Ending(NamedTuple):
    title: str
    lines: Sequence[str]


def draw_map(steps: Sequence[Step], label: str = "", endings: Sequence[Ending] = ()) -> Canvas:
    """One box per step, from top to bottom, its sections beside it, and the endings that the last step leads to."""
    gap, between, middle, stem = 13, 44, EDGE + 0.55 * WIDTH, EDGE + PAD + 6
    heights = [max(48, 2 + LINE * len(step.lines)) + 16 for step in steps]
    last = 33 + LINE * max((len(ending.lines) for ending in endings), default=0) + 12
    canvas = Canvas(2 * EDGE + sum(heights) + gap * (len(steps) - 1) + ((between + last) if endings else 0))
    y = float(EDGE)
    for index, (step, height) in enumerate(zip(steps, heights)):
        if index:
            canvas.arrow((stem, y - gap), (stem, y))
        ink, accent = (INK_SECONDARY, INK_SECONDARY) if step.elsewhere else (INK, FOCAL_DEEP)
        canvas.box(EDGE, y, WIDTH - 2 * EDGE, height, focal=step.focal, dashed=step.elsewhere)
        canvas.text(EDGE + PAD, y + 27, step.letter, TITLE, accent, 500)
        canvas.text(EDGE + PAD + 24, y + 27, step.title, TITLE, ink, 500, until=middle - 12)
        canvas.text(EDGE + PAD + 24, y + 50, step.idea, until=middle - 12)
        for place, (number, text) in enumerate(step.lines):
            canvas.text(middle + 18, y + 25 + place * LINE, number, color=accent, align="right")
            canvas.text(middle + 28, y + 25 + place * LINE, text, color=ink)
        y += height + gap
    if endings:
        y -= gap
        wide = (WIDTH - 2 * EDGE - gap * (len(endings) - 1)) / len(endings)
        for index, ending in enumerate(endings):
            left = EDGE + index * (wide + gap)
            turn = [(stem, y)] if not index else [(stem, y + 10), (left + stem - EDGE, y + 10)]
            canvas.arrow(*turn, (left + stem - EDGE, y + between))
            canvas.box(left, y + between, wide, last)
            canvas.text(left + PAD, y + between + 27, ending.title, TITLE, INK, 500)
            for place, text in enumerate(ending.lines):
                canvas.text(left + PAD, y + between + 50 + place * LINE, text, until=left + wide - 4)
        canvas.text(stem + 14, y + 32, label, until=EDGE + wide + gap)
    return canvas


# --- the board of decisions -------------------------------------------------------------------------------------

class Column(NamedTuple):
    key: str
    title: str
    x: float
    color: str


COLUMNS = (Column("allow", "Allowed", 274, FOCAL_COLOR), Column("escalate", "Escalated", 394, INK_SECONDARY),
           Column("reject", "Rejected", 514, INK))


class Section(NamedTuple):
    number: int
    name: str
    marks: Sequence[Tuple[str, bool]]   # per decision: the column, and whether its square is hollow


def draw_decisions(title: str, groups: Sequence[Tuple[str, Sequence[Section]]], note: Sequence[str]) -> Canvas:
    """One square per decision. The column says how it went, so the picture also reads in grey."""
    height, apart, side, pitch, left, right = 25, 9, 14, 20, EDGE + PAD, WIDTH - EDGE - PAD
    sections = [section for _, members in groups for section in members]
    total = Counter(column for section in sections for column, _ in section.marks)
    canvas = Canvas(64 + height * len(sections) + apart * len(groups) + 14 + LINE * len(note))
    names_until = COLUMNS[0].x - 8
    canvas.text(left, 30, title, TITLE, INK, 500, until=names_until)
    for column in COLUMNS:
        canvas.text(column.x, 29, column.title, SMALL, INK, 500)
        canvas.text(column.x, 50, str(total[column.key]))
    y = 64.0
    for letter, members in groups:
        canvas.line((left, y), (right, y), color=RULE)
        y += apart / 2
        canvas.text(left, y + 18, letter, SMALL, FOCAL_DEEP, 500)
        for section in members:
            canvas.text(left + 42, y + 18, str(section.number), color=FOCAL_DEEP, align="right")
            canvas.text(left + 52, y + 18, section.name, color=INK, until=names_until)
            for column in COLUMNS:
                for place, hollow in enumerate([hollow for key, hollow in section.marks if key == column.key]):
                    canvas.square(column.x + place * pitch, y + 5.5, side, column.color, hollow)
            y += height
        y += apart / 2
    canvas.line((left, y), (right, y), color=RULE)
    for place, text in enumerate(note):
        canvas.text(left, y + 22 + place * LINE, text)
    return canvas


# --- how the notebooks connect ----------------------------------------------------------------------------------

class Box(NamedTuple):
    title: str
    detail: str
    focal: bool = False


def draw_connections(headings: Sequence[str], writers: Tuple[Box, Box], logs: Tuple[Box, Box], reader: Box) -> Canvas:
    """The first writer fills the first group of logs, the second writer both groups; the reader needs both."""
    wide, high, top, bottom = 186, 64, 34, 118
    left, middle, right = EDGE, (WIDTH - wide) / 2, WIDTH - EDGE - wide
    centre = (top + bottom) / 2
    canvas = Canvas(bottom + high + EDGE)
    for x, heading in zip((left, middle, right), headings):
        canvas.text(x, 22, heading)
    places: List[Tuple[float, float, Box]] = [
        (left, top, writers[0]), (left, bottom, writers[1]), (middle, top, logs[0]), (middle, bottom, logs[1]),
        (right, centre, reader)]
    for x, y, box in places:
        canvas.box(x, y, wide, high, focal=box.focal)
        canvas.text(x + PAD, y + 27, box.title, TITLE, INK, 500, until=x + wide - 8)
        canvas.text(x + PAD, y + 50, box.detail, until=x + wide - 8)
    bend, join = middle - 24, right - 24
    canvas.arrow((left + wide, top + 22), (middle, top + 22))
    canvas.arrow((left + wide, bottom + 22), (bend, bottom + 22), (bend, top + 44), (middle, top + 44))
    canvas.arrow((left + wide, bottom + 44), (middle, bottom + 44))
    for y, arrival in ((top + high / 2, centre + 21), (bottom + high / 2, centre + 43)):
        canvas.arrow((middle + wide, y), (join, y), (join, arrival), (right, arrival))
    return canvas
