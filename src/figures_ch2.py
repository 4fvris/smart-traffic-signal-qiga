"""
Chapter 2 data figures.

Three figures plotted from literature values recorded in the reference dossier
(refs_A to refs_H) or computed from a published formula. Nothing here uses
this project's own results -- Chapter 2 precedes them.

House style comes from figstyle.py: black box frame, inward ticks on all four
sides, black text, muted fills with black outlines, bordered legend.

NO TITLE OR SOURCE NOTE IS DRAWN INSIDE THE IMAGE. Captions go in the Word
document, italic, below the figure, as in Phase 1. Caption text for each
figure is printed to the console when this script runs.

    python figures_ch2.py
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figstyle as fs
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, AutoMinorLocator

# Written to figures/ch2 alongside the Chapter 4 and 5 figures. Previously
# this defaulted to a "figures_ch2" folder inside whatever directory the
# script was launched from (normally src/), away from every other figure.
from config import FIGURES_DIR
OUT = os.environ.get("FIGDIR", str(FIGURES_DIR / "ch2"))
os.makedirs(OUT, exist_ok=True)

CAPTIONS = {}


# ==========================================================================
def fig_webster_delay():
    """Webster's delay equation against degree of saturation."""
    C, g = 90.0, 0.45
    s = 1900.0 / 3600.0
    x = np.linspace(0.05, 0.985, 600)
    q = x * g * s

    d1 = C * (1 - g) ** 2 / (2 * (1 - g * x))
    d2 = x ** 2 / (2 * q * (1 - x))
    d3 = 0.65 * (C / q ** 2) ** (1 / 3) * x ** (2 + 5 * g)
    d = d1 + d2 - d3

    fig, ax = plt.subplots(figsize=(6.0, 3.6))

    ax.axvspan(0.0, 0.8, color=fs.FILL_GREEN, alpha=0.10, zorder=0)
    ax.axvspan(0.8, 1.0, color=fs.FILL_ORANGE, alpha=0.13, zorder=0)

    ax.plot(x, d, color=fs.BLUE, linewidth=2.0, zorder=4,
            solid_capstyle="round", label="Webster total delay")
    ax.plot(x, d1, color=fs.BLACK, linewidth=1.1, linestyle=(0, (5, 3)),
            zorder=3, label="Uniform delay term only")

    ax.axvline(0.8, color=fs.BLACK, linewidth=1.0, linestyle=(0, (2, 2)), zorder=5)

    i80 = int(np.argmin(np.abs(x - 0.80)))
    i97 = int(np.argmin(np.abs(x - 0.972)))
    ax.annotate("below v/c $\\approx$ 0.8, virtually\nidentical to HCM estimates",
                xy=(x[i80], d[i80]), xytext=(0.10, 78),
                fontsize=8, ha="left", va="top",
                arrowprops=dict(arrowstyle="->", color=fs.BLACK, linewidth=0.9,
                                shrinkA=0, shrinkB=3,
                                connectionstyle="arc3,rad=-0.15"))
    ax.annotate("delay $\\rightarrow\\infty$ as v/c $\\rightarrow$ 1.0",
                xy=(x[i97], d[i97]), xytext=(0.50, 118),
                fontsize=8, ha="left", va="center",
                arrowprops=dict(arrowstyle="->", color=fs.BLACK, linewidth=1.0,
                                shrinkA=0, shrinkB=3,
                                connectionstyle="arc3,rad=0.18"))
    ax.text(0.40, 6, "valid range", fontsize=8, ha="center", style="italic")
    ax.text(0.90, 6, "invalid", fontsize=8, ha="center", style="italic")

    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 140)
    ax.set_xlabel("Degree of saturation, v/c")
    ax.set_ylabel("Average delay per vehicle (s)")
    ax.xaxis.set_major_locator(MultipleLocator(0.2))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    fs.frame(ax, grid_axis="y")
    fs.legend(ax, loc="upper left")

    fig.savefig(f"{OUT}/fig_2_3_webster_delay.png")
    plt.close(fig)
    CAPTIONS["2.3"] = ("Webster delay against degree of saturation, computed from Webster's "
                       "delay equation as restated by Jamal et al. (2020), with a 90 s "
                       "cycle, green ratio 0.45 and saturation flow 1,900 veh/h/lane "
                       "(Bonneson et al., 2005)")
    print("  fig_2_3_webster_delay.png")


# ==========================================================================
def fig_reported_reductions():
    """Reported reduction by study, simulation studies against field deployments."""
    sim = [
        ("Li et al. (2020)\nDQN, demand switch", 46.4),
        ("Zahid et al. (2020)\nGA, TRANSYT", 37.0),
        ("Bhattacharyya et al. (2026)\nhybrid GA+PSO, 50-study mean", 28.9),
        ("Bhattacharyya et al. (2026)\nPSO, 50-study mean", 25.8),
        ("Zahid et al. (2020)\nDifferential Evolution", 24.0),
        ("Bhattacharyya et al. (2026)\nGA, 50-study mean", 22.3),
        ("Albdairi & Almusawi (2026)\nqueue-responsive, SUMO", 14.3),
    ]
    field = [
        ("Wang et al. (2024)\nfield, Birmingham MI", 20.0, 12.0),
        ("Dept. of Transport (1995)\nSCOOT vs fixed plans", 20.0, 12.0),
        ("Martin & Stevanovic (2008)\nSCATS field, Park City UT", 7.6, None),
    ]

    labels = [a for a, _ in sim] + [a for a, _, _ in field]
    vals = [b for _, b in sim] + [b for _, b, _ in field]
    lows = [None] * len(sim) + [c for _, _, c in field]
    fills = [fs.FILL_VIOLET] * len(sim) + [fs.FILL_ORANGE] * len(field)

    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 4.5))

    for yi, v, lo, c in zip(y, vals, lows, fills):
        if lo is None:
            ax.barh(yi, v, height=0.56, **fs.bar_kw(c))
            ax.text(v + 1.0, yi, f"{v:.1f}%", va="center", ha="left",
                    fontsize=8, fontweight="bold")
        else:
            ax.barh(yi, v - lo, left=lo, height=0.56, **fs.bar_kw(c))
            ax.text(v + 1.0, yi, f"{lo:.0f}–{v:.0f}%", va="center",
                    ha="left", fontsize=8, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.set_xlim(0, 56)
    ax.set_xlabel("Reported reduction in delay or travel time (%)")
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(axis="y", length=0)
    fs.frame(ax, grid_axis="x")
    fs.legend(ax, [fs.swatch(fs.FILL_VIOLET), fs.swatch(fs.FILL_ORANGE)],
              ["Simulation studies", "Field deployments"],
              loc="lower right", bbox_to_anchor=(0.995, 0.02))

    fig.savefig(f"{OUT}/fig_2_4_reported_reductions.png")
    plt.close(fig)
    CAPTIONS["2.4"] = ("Reported improvement across reviewed studies. Values as reported "
                       "by each study; baselines and conditions differ, and are given for "
                       "each study in Table 2.2. SCOOT is reported as 12% against an "
                       "up-to-date fixed plan and 20% against a typical one")
    print("  fig_2_4_reported_reductions.png")


# ==========================================================================
def fig_claim_vs_measured():
    """Programme and operator statements against independent field evaluation."""
    rows = [
        ("FHWA EDC-1 (programme statement)", "in particularly poor conditions", 50.0, True),
        ("Dept. of Transport (1995), SCOOT", "against a typical fixed plan", 20.0, True),
        ("Dept. of Transport (1995), SCOOT", "against an up-to-date fixed plan", 12.0, True),
        ("FHWA EDC-1 (programme statement)", "stated minimum", 10.0, True),
        ("Martin & Stevanovic (2008), SCATS", "AM peak, Park City UT", 7.6, False),
        ("Martin & Stevanovic (2008), SCATS", "PM peak, Park City UT", 3.9, False),
        ("Martin & Stevanovic (2008), SCATS", "weekend, Park City UT", 1.9, False),
    ]

    y = np.arange(len(rows))[::-1]
    fig, ax = plt.subplots(figsize=(6.2, 3.5))

    for yi, (src, cond, v, is_claim) in zip(y, rows):
        c = fs.FILL_VIOLET if is_claim else fs.FILL_ORANGE
        ax.barh(yi, v, height=0.58, **fs.bar_kw(c))
        ax.text(v + 1.0, yi, f"{v:g}%", va="center", ha="left",
                fontsize=8, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{s}\n{c}" for s, c, _, _ in rows], fontsize=7.3)
    ax.set_xlim(0, 58)
    ax.set_xlabel("Reduction in travel time or delay (%)")
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(axis="y", length=0)
    fs.frame(ax, grid_axis="x")
    fs.legend(ax, [fs.swatch(fs.FILL_VIOLET), fs.swatch(fs.FILL_ORANGE)],
              ["Programme or operator statement", "Independently evaluated"],
              loc="lower right", bbox_to_anchor=(0.995, 0.02))

    fig.savefig(f"{OUT}/fig_2_2_claim_vs_measured.png")
    plt.close(fig)
    CAPTIONS["2.2"] = ("Attributed benefits against independent field evaluation. FHWA "
                       "states improvement of 10% or more, and 50% or more where existing "
                       "conditions are particularly poor")
    print("  fig_2_2_claim_vs_measured.png")


if __name__ == "__main__":
    print(f"writing to {OUT}/")
    fig_webster_delay()
    fig_reported_reductions()
    fig_claim_vs_measured()
    print("\nCaptions for the Word document (italic, centred, below each figure):")
    for k in sorted(CAPTIONS):
        print(f"\n  Figure {k}: {CAPTIONS[k]}")
