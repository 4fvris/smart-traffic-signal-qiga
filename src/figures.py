"""
Report figure generation.

Produces the charts used in Chapters 4 and 5. Figures are written to figures/
at 300 dpi, sized for a single column of an A4 report.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import FIGURES_DIR, SCENARIOS, WARMUP_TIME, EVAL_DURATION

# Validated categorical palette (slots 1 and 2 of the reference theme).
# Checked with the palette validator: CVD dE 24.7, normal-vision dE 33.6,
# both well clear of the floors, and both >= 3:1 contrast on a light surface.
C_BASELINE = "#2a78d6"     # blue
C_PROPOSED = "#eb6834"     # orange
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#d9d8d4"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.edgecolor": GRID,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK_SOFT,
    "ytick.color": INK_SOFT,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def _rolling(y, window=9):
    """Centred rolling mean; window is in samples."""
    if len(y) < window:
        return np.asarray(y, dtype=float)
    kernel = np.ones(window) / window
    padded = np.pad(np.asarray(y, dtype=float), (window // 2, window // 2),
                    mode="edge")
    return np.convolve(padded, kernel, mode="valid")[:len(y)]


def queue_comparison(scenario="tv_switch", baseline_plan=None,
                     proposed_plan=None, proposed_label="QIGA optimised",
                     filename=None):
    """
    Queue length over time under the fixed-time baseline versus the optimised
    plan, with the demand regimes marked.

    This is the figure that shows WHY optimisation wins under time-varying
    demand: the fixed-time plan is sized for the average and falls behind when
    the dominant direction changes.
    """
    from simulation import run_simulation
    from fixed_time import get_baseline_timing

    if baseline_plan is None:
        baseline_plan = get_baseline_timing(scenario)

    a = run_simulation(scenario, baseline_plan, seed=1000,
                       collect_timeseries=True)
    b = run_simulation(scenario, proposed_plan, seed=1000,
                       collect_timeseries=True)

    ta = np.array([p["time"] for p in a["timeseries"]])
    qa = np.array([p["queue"] for p in a["timeseries"]], dtype=float)
    tb = np.array([p["time"] for p in b["timeseries"]])
    qb = np.array([p["queue"] for p in b["timeseries"]], dtype=float)

    fig, ax = plt.subplots(figsize=(7.2, 3.9))

    # --- demand regime bands -------------------------------------------
    profile = SCENARIOS[scenario]["profile"]
    labels = []
    for (begin, end, flows) in profile:
        if end <= WARMUP_TIME:
            continue
        ns, ew = flows["N"], flows["E"]
        if ns > ew * 1.5:
            txt = "N–S dominant"
        elif ew > ns * 1.5:
            txt = "E–W dominant"
        else:
            txt = "balanced"
        labels.append((max(begin, WARMUP_TIME), end, txt))

    for i, (begin, end, txt) in enumerate(labels):
        if i % 2 == 1:
            ax.axvspan(begin, end, color="#000000", alpha=0.035, lw=0)
        if begin > WARMUP_TIME:
            ax.axvline(begin, color=GRID, lw=1, zorder=1)
        ax.text((begin + end) / 2, 0.965, txt, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color=INK_SOFT)

    # --- series ---------------------------------------------------------
    ax.plot(ta, qa, color=C_BASELINE, lw=0.7, alpha=0.22, zorder=2)
    ax.plot(tb, qb, color=C_PROPOSED, lw=0.7, alpha=0.22, zorder=2)
    ax.plot(ta, _rolling(qa), color=C_BASELINE, lw=2,
            label=f"Fixed-time (Webster)  {baseline_plan}", zorder=4)
    ax.plot(tb, _rolling(qb), color=C_PROPOSED, lw=2,
            label=f"{proposed_label}  {list(proposed_plan)}", zorder=5)

    ax.set_xlabel("Simulation time (s)")
    ax.set_ylabel("Vehicles queued at the junction")
    ax.set_xlim(WARMUP_TIME, WARMUP_TIME + EVAL_DURATION)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=0.8, alpha=0.7)
    ax.set_axisbelow(True)

    mean_a, mean_b = qa.mean(), qb.mean()
    ax.set_title(
        f"Queue length under time-varying demand — {scenario}\n"
        f"mean queue {mean_a:.1f} → {mean_b:.1f} vehicles, "
        f"{(mean_a - mean_b) / mean_a * 100:.1f}% lower",
        fontsize=10, loc="left", color=INK, pad=26)

    leg = ax.legend(loc="upper left", frameon=False, fontsize=8.5,
                    bbox_to_anchor=(0, -0.16), ncol=1)
    for t in leg.get_texts():
        t.set_color(INK_SOFT)

    fig.tight_layout()
    out = FIGURES_DIR / (filename or f"queue_comparison_{scenario}.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out, mean_a, mean_b


if __name__ == "__main__":
    out, ma, mb = queue_comparison(
        "tv_switch", proposed_plan=[27, 16, 25, 10])
    print(f"wrote {out}")
    print(f"mean queue: baseline {ma:.2f}  proposed {mb:.2f}  "
          f"reduction {(ma - mb) / ma * 100:.1f}%")
