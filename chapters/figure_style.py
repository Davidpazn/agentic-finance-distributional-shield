"""One figure style for the chapter notebooks.

A reading-white ground, ink text and one focal series. Comparisons step down to secondary ink
and silver and also carry a dash or a marker, so they stay distinct when printed in grey.
Gridlines are horizontal only, series are labelled in place rather than in a legend where that
fits, titles are sentence case, and every figure carries a source line.

    from chapters import figure_style
    figure_style.use()
    ax.plot(x, y)                                  # focal series
    ax.plot(x, z, **figure_style.COMPARISON)       # dashed, secondary ink
    figure_style.source_line(fig)
"""
from __future__ import annotations

import matplotlib as mpl
from matplotlib import font_manager

GROUND = "#F5F5F2"
INK = "#18232B"
INK_SECONDARY = "#526069"
SILVER = "#AFB9BD"
RULE = "#D8DEDD"
FOCAL_COLOR = "#397F89"
FOCAL_DEEP = "#24616B"

FOCAL = {"color": FOCAL_COLOR}
COMPARISON = {"color": INK_SECONDARY, "linestyle": "--"}
CONTEXT = {"color": SILVER, "linestyle": ":"}
LIMIT = {"color": INK, "linestyle": "-", "linewidth": 0.9}     # a policy limit or threshold line

_FAMILIES = ("Geist", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans")


def use() -> None:
    """Apply the style to every figure drawn after this call."""
    installed = {font.name for font in font_manager.fontManager.ttflist}
    family = next((name for name in _FAMILIES if name in installed), "sans-serif")
    mpl.rcParams.update({
        "figure.facecolor": GROUND, "axes.facecolor": GROUND, "savefig.facecolor": GROUND,
        "figure.figsize": (7.2, 3.6), "figure.dpi": 110,
        "font.family": family, "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.edgecolor": RULE, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": RULE, "grid.linewidth": 0.8,
        "xtick.color": RULE, "ytick.color": RULE,
        "xtick.labelcolor": INK_SECONDARY, "ytick.labelcolor": INK_SECONDARY,
        "axes.prop_cycle": mpl.cycler(color=[FOCAL_COLOR, INK_SECONDARY, SILVER]),
        "lines.linewidth": 1.6, "patch.linewidth": 0,
        "legend.frameon": False, "legend.labelcolor": INK_SECONDARY,
    })


def source_line(fig, text: str = "Synthetic data · fixed seed") -> None:
    """The provenance line in the figure's lower left corner, in secondary ink."""
    fig.text(0.01, 0.01, text, color=INK_SECONDARY, fontsize=8, ha="left", va="bottom")
