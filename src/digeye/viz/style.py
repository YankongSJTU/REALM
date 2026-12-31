"""Shared figure style: validated categorical palette, single-hue sequential ramp,
blue<->red diverging ramp, recessive chrome.  Palette values come from the dataviz
reference instance (fixed slot order, never cycled)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
NEUTRAL = "#f0efec"

# categorical slots, fixed order (blue, orange, aqua, yellow, magenta, green, violet, red)
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

# sequential blue ramp, light -> dark (100 .. 700)
SEQ = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6",
       "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
seq_cmap = LinearSegmentedColormap.from_list("de_seq", SEQ)
seq_cmap.set_bad(SURFACE)

# diverging: blue (cool) <-> neutral gray <-> red (warm)
div_cmap = LinearSegmentedColormap.from_list(
    "de_div", ["#0d366b", "#1c5cab", "#2a78d6", "#86b6ef", NEUTRAL, "#f0988f", "#e34948", "#a82a2a", "#6e1616"])
div_cmap.set_bad(SURFACE)

FLUID = "#e34948"


def setup():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "text.color": INK, "axes.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "lines.linewidth": 1.6, "lines.markersize": 5, "axes.grid": False, "legend.fontsize": 8,
        "figure.dpi": 110, "savefig.dpi": DPI, "axes.titleweight": "medium", "axes.titlelocation": "left",
    })


def style_axes(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(length=0, pad=3)
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)


def layer_colors(proto):
    """Fixed categorical assignment for the anatomical layers, inner -> outer."""
    return {k: CAT[i % len(CAT)] for i, k in enumerate(proto.layers)}


# ---------------------------------------------------------------- print mode
# Figures are designed on a large canvas (about 22 in wide) for on-screen reading.  For the
# Word/PDF version the canvas is shrunk while the font sizes stay the same, so that text remains
# legible when the figure is placed on an A4 page.  Only plt.figure is rebound: pyplot.subplots
# calls the module-level figure(), so it inherits the scale (wrapping both would scale twice).
FIG_SCALE = 1.0
DPI = 150
_orig_figure = plt.figure


def set_scale(scale, dpi=None):
    global FIG_SCALE, DPI
    FIG_SCALE = float(scale)
    if dpi:
        DPI = dpi
    plt.rcParams["savefig.dpi"] = DPI


def figure(*a, figsize=None, **k):
    if figsize is not None:
        figsize = (figsize[0] * FIG_SCALE, figsize[1] * FIG_SCALE)
    return _orig_figure(*a, figsize=figsize, **k)


plt.figure = figure
