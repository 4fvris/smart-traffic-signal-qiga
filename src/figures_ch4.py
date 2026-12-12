"""
Generates the two Chapter 4 figures that are charts rather than diagrams.

    Figure 4.3   Demand profiles of the three time-varying scenarios
    Figure 4.14  Convergence of GA against QIGA on the direction-switch scenario

Both use figstyle.py, so they match the Chapter 2 figures. Run from src/:

    python figures_ch4.py

Output goes to figures/ch4/ at 300 dpi.
"""

import json
import os
import glob

import matplotlib.pyplot as plt

import figstyle
from figstyle import BLUE, ORANGE, AQUA, VIOLET, BLACK, frame, legend
from config import (
    SCENARIOS, TIMEVAR_SCENARIOS, RESULTS_DIR, FIGURES_DIR,
    WARMUP_TIME, GA_PARAMS,
)

OUT = os.path.join(str(FIGURES_DIR), "ch4")
os.makedirs(OUT, exist_ok=True)

BASELINE_FITNESS = 0.80
NICE = {
    "tv_peak":   "tv_peak — commuter peak, build-up and decay",
    "tv_switch": "tv_switch — directional reversal",
    "tv_surge":  "tv_surge — short surge and recovery",
}


# ---------------------------------------------------------------- Figure 4.3
def figure_4_3():
    """Demand profiles of the three time-varying scenarios, three stacked panels."""
    scens = TIMEVAR_SCENARIOS
    fig, axes = plt.subplots(len(scens), 1, figsize=(6.6, 6.4), sharex=True)

    for ax, name in zip(axes, scens):
        profile = SCENARIOS[name]["profile"]

        # step series for the north-south and east-west axes
        t, ns, ew = [], [], []
        for (begin, end, demand) in profile:
            t += [begin, end]
            ns += [demand["N"], demand["N"]]
            ew += [demand["E"], demand["E"]]

        ax.plot(t, ns, color=BLUE, linewidth=1.8, label="North-south")
        ax.plot(t, ew, color=ORANGE, linewidth=1.8, linestyle=(0, (5, 2)),
                label="East-west")

        # warm-up shading
        ax.axvspan(0, WARMUP_TIME, color=BLACK, alpha=0.07, zorder=0)
        ax.text(WARMUP_TIME / 2, ax.get_ylim()[1], "warm-up",
                ha="center", va="top", fontsize=7, color=BLACK, rotation=90)

        ax.set_ylabel("Demand\n(veh/h/approach)")
        ax.set_xlim(0, max(seg[1] for seg in profile))
        ax.set_ylim(0, 2000)
        ax.set_title(NICE[name], fontsize=9, loc="left", pad=4)
        frame(ax, grid_axis="y")

    axes[-1].set_xlabel("Simulation time (s)")
    legend(axes[0], loc="upper left", ncol=2)
    fig.tight_layout()
    path = os.path.join(OUT, "fig_4_3_demand_profiles.png")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


# --------------------------------------------------------------- Figure 4.14
def _histories(method, scenario):
    """Every convergence history recorded for one method and scenario."""
    pattern = os.path.join(str(RESULTS_DIR), "raw",
                           f"{method}__{scenario}__run*.json")
    out = []
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            out.append(json.load(fh)["history"])
    if not out:
        raise SystemExit(f"no result files matched {pattern}")
    return out


def figure_4_14(scenario="tv_switch"):
    """
    Convergence of GA against QIGA.

    The solid line is the mean best-fitness-so-far across the ten independent
    runs; the band spans the best and worst run at each generation. Plotting a
    single run would invite the question of which run was chosen.
    """
    fig, ax = plt.subplots(figsize=(6.6, 4.0))

    for method, label, colour in (("ga", "Genetic Algorithm", ORANGE),
                                  ("qiga", "Quantum-Inspired GA", BLUE)):
        hs = _histories(method, scenario)
        n = min(len(h) for h in hs)
        gens = list(range(n))
        mean = [sum(h[g] for h in hs) / len(hs) for g in gens]
        lo = [min(h[g] for h in hs) for g in gens]
        hi = [max(h[g] for h in hs) for g in gens]

        ax.fill_between(gens, lo, hi, color=colour, alpha=0.15, linewidth=0,
                        zorder=2)
        ax.plot(gens, mean, color=colour, linewidth=1.9, label=label, zorder=3)

    ax.axhline(BASELINE_FITNESS, color=BLACK, linewidth=1.1,
               linestyle=(0, (4, 3)), zorder=4)
    ax.annotate("fixed-time baseline (0.80)",
                xy=(GA_PARAMS["generations"] * 0.60, BASELINE_FITNESS),
                xytext=(0, 5), textcoords="offset points",
                fontsize=8, color=BLACK, ha="left", va="bottom")

    ax.set_xlabel("Generation")
    ax.set_ylabel("Best composite fitness so far\n(lower is better)")
    ax.set_xlim(0, GA_PARAMS["generations"])
    frame(ax, grid_axis="y")
    legend(ax, loc="upper right")
    fig.tight_layout()
    path = os.path.join(OUT, f"fig_4_14_convergence_{scenario}.png")
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    figure_4_3()
    figure_4_14()
