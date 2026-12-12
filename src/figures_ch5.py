"""
Chapter 5 result figures.

Ten generated figures, all built from the JSON already in results/ and
styled through figstyle.py so they match the Chapter 2 and Chapter 4 plots.

    5.1  Baseline flow ratio and degree of saturation by scenario
    5.2  Training improvement over the baseline by scenario
    5.3  Improvement over the baseline, training vs held-out test
    5.4  Generalisation gap by scenario
    5.5  QIGA minus GA on held-out test, paired by seed
    5.6  Best fitness against simulation budget
    5.7  Unique candidate evaluations, GA vs QIGA
    5.8  Convergence, GA vs QIGA, four scenarios
    5.9  Adaptive control: improvement by mode and scenario
    5.10 Window sweep: improvement against window, capped and uncapped

Usage:  python figures_ch5.py
"""
import json, statistics as st, collections, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as F
from config import (RESULTS_DIR, FIGURES_DIR, SCENARIOS, STEADY_SCENARIOS,
                    TIMEVAR_SCENARIOS, FITNESS_WEIGHTS, SATURATION_FLOW,
                    LOST_TIME, N_PHASES, G_MAX)
from fixed_time import critical_lane_flows, webster_timing

OUT = Path(FIGURES_DIR) / "ch5"
OUT.mkdir(parents=True, exist_ok=True)
RAW = Path(RESULTS_DIR) / "raw"

ORDER = list(STEADY_SCENARIOS) + list(TIMEVAR_SCENARIOS)
LBL = {"low": "low", "medium": "medium", "high": "high",
       "asymmetric": "asym.", "tv_peak": "tv_peak",
       "tv_switch": "tv_switch", "tv_surge": "tv_surge"}


# ---------------------------------------------------------------- data ----
def composite(m, b):
    s = 0.0
    for k, w in FITNESS_WEIGHTS.items():
        s += (-w if k == "throughput" else w) * (m[k] / b[k])
    return s


def load():
    recs = []
    for p in sorted(RAW.glob("*.json")):
        r = json.loads(p.read_text())
        r["test_composite"] = composite(r["test_metrics"],
                                        r["baseline_test_metrics"])
        r["improvement_test_pct"] = ((r["baseline_fitness"] - r["test_composite"])
                                     / r["baseline_fitness"] * 100.0)
        recs.append(r)
    return recs


def group(recs, key):
    g = collections.defaultdict(list)
    for r in recs:
        g[key(r)].append(r)
    return g


def fitness_at(rec, budget):
    best = None
    for f, s in zip(rec["history"], rec["sims_history"]):
        if s <= budget:
            best = f if best is None else min(best, f)
    return best if best is not None else rec["history"][0]


def save(fig, name):
    p = OUT / name
    fig.savefig(p)
    plt.close(fig)
    print("wrote", p)


# ------------------------------------------------------------ figure 5.1 --
def fig_5_1():
    """Flow ratio Y and degree of saturation per scenario, against capacity."""
    Ys, Xs = [], []
    for s in ORDER:
        q = critical_lane_flows(s)
        y = {k: v / SATURATION_FLOW for k, v in q.items()}
        g = webster_timing(s)
        C = sum(g) + LOST_TIME
        Ys.append(sum(y.values()))
        Xs.append(max(y[k] / (gi / C) for k, gi in zip("ABCD", g)))
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    x = np.arange(len(ORDER)); w = 0.36
    b1 = ax.bar(x - w / 2, Ys, w, label="Total flow ratio Y", **F.bar_kw(F.FILL_VIOLET))
    b2 = ax.bar(x + w / 2, Xs, w, label="Degree of saturation x",
                **F.bar_kw(F.FILL_ORANGE))
    ax.bar_label(b1, fmt="%.2f", fontsize=7, padding=1)
    ax.bar_label(b2, fmt="%.2f", fontsize=7, padding=1)
    ax.axhline(1.0, color=F.BLACK, lw=1.2, ls=(0, (5, 3)))
    ax.annotate("capacity", xy=(len(ORDER) - 0.55, 1.0), xytext=(-2, 4),
                textcoords="offset points", ha="right", va="bottom", fontsize=8)
    ax.axvline(len(STEADY_SCENARIOS) - 0.5, color=F.BLACK, lw=1.0, ls=(0, (4, 3)))
    ax.set_ylim(0, 1.30)
    ax.set_xticks(x); ax.set_xticklabels([LBL[s] for s in ORDER])
    ax.set_ylabel("Ratio")
    ax.set_xlabel("Scenario  (left of the dashed line: steady family)")
    F.frame(ax, grid_axis="y"); F.legend(ax, ncol=2, loc="upper left")
    save(fig, "fig_5_1_baseline_saturation.png")


# ------------------------------------------------------------ figure 5.2 --
def fig_5_2(recs):
    """Training improvement over the baseline, both algorithms."""
    g = group(recs, lambda r: (r["scenario"], r["method"]))
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    x = np.arange(len(ORDER)); w = 0.36
    for i, (meth, col, lab) in enumerate([("ga", F.FILL_ORANGE, "GA"),
                                          ("qiga", F.FILL_GREEN, "QIGA")]):
        v = [st.mean(r["improvement_train_pct"] for r in g[(s, meth)]) for s in ORDER]
        b = ax.bar(x + (i - 0.5) * w, v, w, label=lab, **F.bar_kw(col))
        ax.bar_label(b, fmt="%.1f", fontsize=7, padding=1)
    ax.axhline(0, color=F.BLACK, lw=1.0)
    ax.axvline(len(STEADY_SCENARIOS) - 0.5, color=F.BLACK, lw=1.0, ls=(0, (4, 3)))
    ax.margins(y=0.22)
    ax.set_xticks(x); ax.set_xticklabels([LBL[s] for s in ORDER])
    ax.set_ylabel("Improvement on training traffic (%)")
    ax.set_xlabel("Scenario  (left of the dashed line: steady family)")
    F.frame(ax, grid_axis="y"); F.legend(ax, ncol=2, loc="upper left")
    save(fig, "fig_5_2_training_improvement.png")


# ------------------------------------------------------------ figure 5.3 --
def fig_5_3(recs):
    g = group(recs, lambda r: (r["scenario"], r["method"]))
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    x = np.arange(len(ORDER))
    w = 0.2
    series = [("ga", "train", F.FILL_OLIVE, "GA, training"),
              ("qiga", "train", F.FILL_VIOLET, "QIGA, training"),
              ("ga", "test", F.FILL_ORANGE, "GA, held-out test"),
              ("qiga", "test", F.FILL_GREEN, "QIGA, held-out test")]
    for i, (meth, split, col, lab) in enumerate(series):
        key = "improvement_train_pct" if split == "train" else "improvement_test_pct"
        v = [st.mean(r[key] for r in g[(s, meth)]) for s in ORDER]
        ax.bar(x + (i - 1.5) * w, v, w, label=lab, **F.bar_kw(col))
    ax.axhline(0, color=F.BLACK, lw=1.0)
    ax.axvline(len(STEADY_SCENARIOS) - 0.5, color=F.BLACK, lw=1.0, ls=(0, (4, 3)))
    ax.set_xticks(x); ax.set_xticklabels([LBL[s] for s in ORDER])
    ax.set_ylabel("Improvement over baseline (%)")
    ax.set_xlabel("Scenario  (left of the dashed line: steady family)")
    F.frame(ax, grid_axis="y"); F.legend(ax, ncol=2, loc="upper left")
    save(fig, "fig_5_3_train_vs_test.png")


# ------------------------------------------------------------ figure 5.4 --
def fig_5_4(recs):
    g = group(recs, lambda r: (r["scenario"], r["method"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = np.arange(len(ORDER)); w = 0.36
    for i, (meth, col, lab) in enumerate([("ga", F.FILL_ORANGE, "GA"),
                                          ("qiga", F.FILL_GREEN, "QIGA")]):
        v = [st.mean(r["improvement_train_pct"] - r["improvement_test_pct"]
                     for r in g[(s, meth)]) for s in ORDER]
        b = ax.bar(x + (i - 0.5) * w, v, w, label=lab, **F.bar_kw(col))
        ax.bar_label(b, fmt="%.1f", fontsize=7, padding=1)
    ax.axvline(len(STEADY_SCENARIOS) - 0.5, color=F.BLACK, lw=1.0, ls=(0, (4, 3)))
    ax.margins(y=0.16)
    ax.set_xticks(x); ax.set_xticklabels([LBL[s] for s in ORDER])
    ax.set_ylabel("Training minus test improvement (pp)")
    ax.set_xlabel("Scenario")
    F.frame(ax, grid_axis="y"); F.legend(ax, loc="upper left")
    save(fig, "fig_5_4_generalisation_gap.png")


# ------------------------------------------------------------ figure 5.5 --
def fig_5_5(recs):
    g = group(recs, lambda r: (r["scenario"], r["method"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    for i, s in enumerate(ORDER):
        ga = {r["run"]: r["improvement_test_pct"] for r in g[(s, "ga")]}
        qi = {r["run"]: r["improvement_test_pct"] for r in g[(s, "qiga")]}
        d = [qi[k] - ga[k] for k in sorted(set(ga) & set(qi))]
        ax.scatter([i] * len(d), d, s=16, facecolor="white",
                   edgecolor=F.BLACK, linewidth=0.8, zorder=3)
        ax.plot([i - 0.28, i + 0.28], [st.mean(d)] * 2,
                color=F.ORANGE, lw=2.2, zorder=4)
    ax.axhline(0, color=F.BLACK, lw=1.0)
    ax.axvline(len(STEADY_SCENARIOS) - 0.5, color=F.BLACK, lw=1.0, ls=(0, (4, 3)))
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([LBL[s] for s in ORDER])
    ax.set_ylabel("QIGA minus GA (pp), held-out test")
    ax.set_xlabel("Scenario")
    F.frame(ax, grid_axis="y")
    F.legend(ax, [plt.Line2D([], [], color=F.ORANGE, lw=2.2),
                  plt.Line2D([], [], marker="o", ls="none", mfc="white",
                             mec=F.BLACK, ms=5)],
             ["scenario mean", "one paired run"], loc="upper left")
    save(fig, "fig_5_5_qiga_minus_ga.png")


# ------------------------------------------------------------ figure 5.6 --
def fig_5_6(recs):
    g = group(recs, lambda r: (r["scenario"], r["method"]))
    budgets = list(range(100, 1050, 50))
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    for meth, col, mk, lab in [("ga", F.BLUE, "o", "GA"),
                               ("qiga", F.ORANGE, "s", "QIGA")]:
        v = [st.mean(fitness_at(r, b) for s in ORDER for r in g[(s, meth)])
             for b in budgets]
        ax.plot(budgets, v, color=col, marker=mk, ms=3.4, lw=1.5, label=lab)
    ax.axhline(0.80, color=F.BLACK, lw=1.1, ls=(0, (5, 3)))
    ax.annotate("fixed-time baseline", xy=(budgets[-1], 0.80),
                xytext=(-4, 4), textcoords="offset points",
                ha="right", va="bottom", fontsize=8)
    ax.set_xlabel("Simulations expended")
    ax.set_ylabel("Best composite fitness (lower is better)")
    F.frame(ax, grid_axis="y"); F.legend(ax, loc="upper right")
    save(fig, "fig_5_6_equal_budget.png")


# ------------------------------------------------------------ figure 5.7 --
def fig_5_7(recs):
    g = group(recs, lambda r: (r["scenario"], r["method"]))
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    x = np.arange(len(ORDER)); w = 0.36
    for i, (meth, col, lab) in enumerate([("ga", F.FILL_ORANGE, "GA"),
                                          ("qiga", F.FILL_GREEN, "QIGA")]):
        v = [st.mean(r["n_simulations"] / r["n_requests"] * 100.0
                     for r in g[(s, meth)]) for s in ORDER]
        b = ax.bar(x + (i - 0.5) * w, v, w, label=lab, **F.bar_kw(col))
        ax.bar_label(b, fmt="%.0f", fontsize=7, padding=1)
    ax.set_ylim(0, 126)
    ax.set_xticks(x); ax.set_xticklabels([LBL[s] for s in ORDER])
    ax.set_ylabel("Unique candidates evaluated (%)")
    ax.set_xlabel("Scenario")
    F.frame(ax, grid_axis="y")
    F.legend(ax, ncol=2, loc="upper center")
    save(fig, "fig_5_7_search_diversity.png")


# ------------------------------------------------------------ figure 5.8 --
def fig_5_8(recs):
    g = group(recs, lambda r: (r["scenario"], r["method"]))
    show = ["medium", "asymmetric", "tv_peak", "tv_switch"]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharex=True)
    for ax, s in zip(axes.ravel(), show):
        for meth, col, lab in [("ga", F.BLUE, "GA"), ("qiga", F.ORANGE, "QIGA")]:
            h = np.array([r["history"] for r in g[(s, meth)]])
            gen = np.arange(h.shape[1])
            ax.plot(gen, h.mean(axis=0), color=col, lw=1.5, label=lab)
            ax.fill_between(gen, h.min(axis=0), h.max(axis=0),
                            color=col, alpha=0.14, lw=0)
        ax.axhline(0.80, color=F.BLACK, lw=1.0, ls=(0, (5, 3)))
        ax.set_title(s, fontsize=9, color=F.BLACK)
        F.frame(ax, grid_axis="y")
    for ax in axes[1]:
        ax.set_xlabel("Generation")
    for ax in axes[:, 0]:
        ax.set_ylabel("Best fitness")
    F.legend(axes[0, 0], loc="upper right", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_5_8_convergence.png")


# ------------------------------------------------------------ figure 5.9 --
def fig_5_9():
    rows = json.loads((Path(RESULTS_DIR) / "adaptive_results.json").read_text())["rows"]
    rows = [r for r in rows if r["window_s"] == 45 or r["mode"] == "fixed"]
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["scenario"], r["mode"])].append(r["improvement_pct"])
    modes = [("webster", F.FILL_OLIVE, "Webster recompute"),
             ("ga", F.FILL_ORANGE, "GA"),
             ("qiga", F.FILL_GREEN, "QIGA")]
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    x = np.arange(len(ORDER)); w = 0.26
    for i, (m, col, lab) in enumerate(modes):
        v = [st.mean(g[(s, m)]) if g[(s, m)] else 0.0 for s in ORDER]
        ax.bar(x + (i - 1) * w, v, w, label=lab, **F.bar_kw(col))
    ax.axhline(0, color=F.BLACK, lw=1.0)
    ax.axvline(len(STEADY_SCENARIOS) - 0.5, color=F.BLACK, lw=1.0, ls=(0, (4, 3)))
    ax.margins(y=0.20)
    ax.set_xticks(x); ax.set_xticklabels([LBL[s] for s in ORDER])
    ax.set_ylabel("Improvement over the fixed plan (%)")
    ax.set_xlabel("Scenario,  45 s window,  110 s cycle cap")
    F.frame(ax, grid_axis="y")
    F.legend(ax, ncol=3, loc="upper left")
    save(fig, "fig_5_9_adaptive_by_mode.png")


# ------------------------------------------------------------ figure 5.10 --
def fig_5_10():
    rows = json.loads((Path(RESULTS_DIR) / "window_sweep_results.json").read_text())["rows"]
    g = collections.defaultdict(list)
    for r in rows:
        g[(r["scenario"], r["mode"], r["window_s"],
           "cap" if r["cycle_cap_s"] else "none")].append(r["improvement_pct"])
    wins = [45, 60, 90, 120, 180]
    scen = ["tv_peak", "tv_switch", "tv_surge"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    styles = [("webster", F.BLUE, "o", "Webster"),
              ("ga", F.ORANGE, "s", "GA"),
              ("qiga", F.AQUA, "^", "QIGA")]
    for ax, s in zip(axes, scen):
        for m, col, mk, lab in styles:
            for cap, ls in (("cap", "-"), ("none", (0, (3, 2)))):
                v = [st.mean(g[(s, m, w, cap)]) for w in wins]
                ax.plot(wins, v, color=col, marker=mk, ms=3.2, lw=1.4, ls=ls,
                        label=lab if cap == "cap" else None)
        ax.axhline(0, color=F.BLACK, lw=1.0)
        ax.set_title(s, fontsize=9, color=F.BLACK)
        ax.set_xticks(wins)
        ax.set_xlabel("Window (s)")
        F.frame(ax, grid_axis="y")
    axes[0].set_ylabel("Improvement (%)")
    h = [plt.Line2D([], [], color=c, marker=mk, ms=3.2, lw=1.4)
         for _, c, mk, _ in styles]
    h += [plt.Line2D([], [], color=F.BLACK, lw=1.4),
          plt.Line2D([], [], color=F.BLACK, lw=1.4, ls=(0, (3, 2)))]
    lab = [l for *_, l in styles] + ["110 s cycle cap", "uncapped"]
    fig.tight_layout(rect=(0.01, 0.14, 1, 1))
    lg = fig.legend(h, lab, ncol=5, fontsize=8, loc="lower center",
                    frameon=True, edgecolor=F.BLACK, framealpha=1.0,
                    fancybox=False, handlelength=1.8, borderpad=0.5,
                    bbox_to_anchor=(0.5, 0.005))
    lg.get_frame().set_linewidth(0.9)
    save(fig, "fig_5_10_window_sweep.png")


if __name__ == "__main__":
    recs = load()
    print("loaded %d records" % len(recs))
    fig_5_1();       fig_5_2(recs)
    fig_5_3(recs);   fig_5_4(recs)
    fig_5_5(recs);   fig_5_6(recs)
    fig_5_7(recs);   fig_5_8(recs)
    fig_5_9();       fig_5_10()
