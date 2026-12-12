"""
Shared figure style for the Phase 2 report.

Every generated figure in the report imports this module, so the whole
document is visually consistent and a change here propagates everywhere.

House style, matched to the Phase 1 draw.io figures and to the plot style
requested for data charts:

  * FULL BLACK BOX FRAME on every axes, ticks turned inward on all four sides
  * BLACK text, axes and labels -- no soft greys, no coloured body text
  * PASTEL FILLS WITH A BLACK OUTLINE, so a bar reads in colour, in greyscale
    and in black-and-white print
  * LEGEND IN A BORDERED BOX
  * NO TITLE AND NO SOURCE NOTE INSIDE THE IMAGE. Phase 1 puts the caption in
    the document, italic, below the figure ("Figure 2.1: ..."), and a title
    baked into the PNG would duplicate it.

On colour: fills use a muted four-hue palette verified with a colour-vision
validator (worst adjacent pair dE 20.9 normal, 8.1 protanopia -- all checks
pass). Every fill also carries a black outline and every bar carries a direct
value label, which together satisfy the secondary-encoding requirement and
relieve the low fill-to-paper contrast a muted palette necessarily has.
Saturated hues are retained for LINES, where no outline can do that work.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- saturated series palette (lines, markers) -----------------------------
BLUE, AQUA, ORANGE, VIOLET = "#2a78d6", "#1baf7a", "#eb6834", "#4a3aa7"

# --- muted fill palette (bars, filled areas) ------------------------------
#
# Chosen by running the colour-vision validator, not by eye. Light pastels
# in the style of the reference plot FAILED: light blue against light violet
# came out at dE 3.7 for normal vision, which is unreadable. Deepening the
# tints and dropping blue from the fill set fixes it.
#
#   orange/green/violet/olive  ->  ALL CHECKS PASS
#   worst adjacent pair dE 20.9 normal vision, 8.1 protanopia
#
# Blue is deliberately absent here: at fill lightness it collides with violet.
# It is kept in the SOLID palette for lines, where it never sits beside a
# violet fill.
FILL_ORANGE = "#e08b45"
FILL_GREEN  = "#3cb184"
FILL_VIOLET = "#8070bd"
FILL_OLIVE  = "#b0a13a"

BLACK = "#000000"
EDGE = BLACK
EDGE_LW = 0.8

FILLS = [FILL_ORANGE, FILL_GREEN, FILL_VIOLET, FILL_OLIVE]
SOLIDS = [BLUE, AQUA, ORANGE, VIOLET]


def apply():
    """Install the house style. Call once at module import."""
    plt.rcParams.update({
        "figure.dpi": 300, "savefig.dpi": 300,
        "font.family": "DejaVu Sans", "font.size": 9,

        # black box frame on all four sides
        "axes.edgecolor": BLACK, "axes.linewidth": 1.1,
        "axes.labelcolor": BLACK, "axes.labelsize": 10,
        "axes.spines.top": True, "axes.spines.right": True,

        # ticks inward, all four sides, black
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.color": BLACK, "ytick.color": BLACK,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "xtick.major.size": 4.5, "ytick.major.size": 4.5,
        "xtick.minor.size": 2.5, "ytick.minor.size": 2.5,
        "xtick.major.width": 1.0, "ytick.major.width": 1.0,

        # bordered legend box
        "legend.frameon": True, "legend.edgecolor": BLACK,
        "legend.framealpha": 1.0, "legend.fancybox": False,
        "legend.fontsize": 9, "legend.borderpad": 0.5,
        "legend.labelcolor": BLACK,

        "text.color": BLACK,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
    })


def frame(ax, grid_axis=None):
    """
    Finish an axes in house style.

    grid_axis: "x", "y" or None -- a light dotted grid on the value axis only,
    as in the reference plot. Never both axes; never solid.
    """
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color(BLACK)
        ax.spines[side].set_linewidth(1.1)
    if grid_axis:
        ax.grid(axis=grid_axis, color=BLACK, linewidth=0.5,
                linestyle=(0, (1, 4)), alpha=0.45, zorder=0)
        ax.set_axisbelow(True)
    return ax


def bar_kw(color):
    """Standard keyword set for a pastel bar with a black outline."""
    return dict(color=color, edgecolor=EDGE, linewidth=EDGE_LW, zorder=3)


def legend(ax, handles=None, labels=None, **kw):
    """Legend in a bordered box, black text."""
    opts = dict(handlelength=1.6, borderaxespad=0.6)
    opts.update(kw)
    lg = ax.legend(handles, labels, **opts) if handles else ax.legend(**opts)
    lg.get_frame().set_linewidth(0.9)
    return lg


def swatch(color):
    """Legend proxy patch in house style."""
    return plt.Rectangle((0, 0), 1, 1, facecolor=color,
                         edgecolor=EDGE, linewidth=EDGE_LW)


apply()
