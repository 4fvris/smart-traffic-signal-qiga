"""
Statistical analysis of the experimental campaign.

Produces the tables that Chapter 5 is built from:

  1. Per-scenario summary   mean +/- standard deviation across independent runs
  2. Significance testing   Wilcoxon signed-rank (paired), QIGA vs GA
  3. Equal-budget compare   QIGA uses more simulations per generation, so the
                            comparison is also made at matched computational
                            cost, not only at matched generation count
  4. Generalisation         training performance vs held-out test seeds
  5. Search diversity       unique vs total evaluations - the measure that
                            exposed GA's premature convergence

The WILCOXON SIGNED-RANK test is used here, not the Mann-Whitney U test.
Mann-Whitney (the rank-sum test) compares two INDEPENDENT groups. These samples
are not independent: GA run k and QIGA run k are optimised against the same
training seed and evaluated on the same held-out seeds, so they are matched
pairs, and the correct non-parametric procedure is the signed-rank test on the
paired differences (Whitley & Ball, 2002; Derrac et al., 2011). A paired t-test
is avoided because normality is not assumed and n = 10 per cell.

Every record is also checked against the current fitness definition before it
is counted. Files written under an earlier definition (five metrics,
baseline_fitness = 0.65) are REFUSED rather than silently pooled with current
ones -- a fault that previously reached the results tables unnoticed.
"""

import json
import glob
import os
import statistics as st
from typing import Dict, List

from scipy.stats import wilcoxon

from config import (
    RESULTS_DIR, SCENARIOS, FITNESS_WEIGHTS, STEADY_SCENARIOS,
    TIMEVAR_SCENARIOS,
)
from fitness import composite_from_metrics, BASELINE_FITNESS

RAW_DIR = RESULTS_DIR / "raw"
METRIC_KEYS = ["waiting_time", "queue_length", "travel_time",
               "throughput", "co2", "stops"]
LOWER_IS_BETTER = {"waiting_time", "queue_length", "travel_time", "co2", "stops"}


# --------------------------------------------------------------------------
def load_records() -> List[Dict]:
    """
    Load every result file, REFUSING any that does not match the current
    fitness definition.

    The campaign runner is resumable: it skips any task whose output file
    already exists. That is what makes a long run restartable, but it also
    means a stale file left in results/raw from an earlier fitness definition
    is silently adopted rather than regenerated. Two such files (five metrics,
    baseline_fitness = 0.65) once reached the results tables this way. The
    check below makes that failure loud instead of silent.
    """
    out, rejected = [], []
    for path in sorted(glob.glob(str(RAW_DIR / "*.json"))):
        try:
            rec = json.loads(open(path, encoding="utf-8").read())
        except (json.JSONDecodeError, OSError):
            continue
        got = rec.get("baseline_fitness")
        missing = [k for k in METRIC_KEYS
                   if k not in (rec.get("test_metrics") or {})]
        if got is None or abs(got - BASELINE_FITNESS) > 1e-9 or missing:
            rejected.append((os.path.basename(path), got, missing))
            continue
        out.append(rec)

    if rejected:
        print("!" * 88)
        print(f"REFUSED {len(rejected)} result file(s): they do not match the "
              f"current fitness definition")
        print(f"(expected baseline_fitness = {BASELINE_FITNESS:.2f} over "
              f"{len(METRIC_KEYS)} metrics).")
        for name, got, missing in rejected:
            print(f"   {name}   baseline_fitness={got}   "
                  f"missing metrics={missing or 'none'}")
        print()
        print("These are stale files from an earlier definition. Delete them,")
        print("then re-run experiment.py -- it regenerates only what is missing.")
        print("!" * 88)
        print()
    return out


def test_composite(rec: Dict) -> float:
    """
    Composite score of the optimised plan on the HELD-OUT test seeds,
    normalised against the baseline evaluated on the same seeds.
    Lower is better; the baseline scores 0.80 by construction.
    """
    return composite_from_metrics(rec["test_metrics"],
                                  rec["baseline_test_metrics"])


def test_improvement_pct(rec: Dict) -> float:
    base = rec["baseline_fitness"]
    return (base - test_composite(rec)) / base * 100.0


def fitness_at_budget(rec: Dict, budget: int) -> float:
    """Best fitness reached by the time `budget` simulations had been spent."""
    best = None
    for f, sims in zip(rec["history"], rec["sims_history"]):
        if sims <= budget:
            best = f if best is None else min(best, f)
    return best if best is not None else rec["history"][0]


# --------------------------------------------------------------------------
def summarise(records: List[Dict]) -> Dict:
    by = {}
    for r in records:
        by.setdefault((r["scenario"], r["method"]), []).append(r)
    return by


def _fmt(vals, dp=1):
    if not vals:
        return "  n/a "
    m = st.mean(vals)
    s = st.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:+6.1f} ± {s:4.1f}"


def report(records: List[Dict]) -> None:
    by = summarise(records)
    scen_order = [s for s in SCENARIOS if any(k[0] == s for k in by)]

    # ---------- 1. per-scenario summary --------------------------------
    print("=" * 88)
    print("TABLE 1 — Improvement over the Webster fixed-time baseline (%)")
    print("           mean ± standard deviation across independent runs")
    print("=" * 88)
    print(f"{'scenario':<13}{'family':<13}{'n':>3}  "
          f"{'GA (train)':>15}{'QIGA (train)':>16}"
          f"{'GA (test)':>15}{'QIGA (test)':>16}")
    print("-" * 88)
    for s in scen_order:
        ga, qi = by.get((s, "ga"), []), by.get((s, "qiga"), [])
        n = min(len(ga), len(qi)) if (ga and qi) else max(len(ga), len(qi))
        print(f"{s:<13}{SCENARIOS[s]['family']:<13}{n:>3}  "
              f"{_fmt([r['improvement_train_pct'] for r in ga]):>15}"
              f"{_fmt([r['improvement_train_pct'] for r in qi]):>16}"
              f"{_fmt([test_improvement_pct(r) for r in ga]):>15}"
              f"{_fmt([test_improvement_pct(r) for r in qi]):>16}")

    # ---------- 2. significance ----------------------------------------
    print()
    print("=" * 88)
    print("TABLE 2 - QIGA vs GA, Wilcoxon signed-rank (paired, two-sided)")
    print("           Held-out test performance. Runs are paired by training seed.")
    print("=" * 88)
    print(f"{'scenario':<13}{'GA mean':>10}{'QIGA mean':>11}{'diff':>9}"
          f"{'W':>9}{'p':>10}   verdict")
    print("-" * 88)
    for sc in scen_order:
        gmap = {r["run"]: test_improvement_pct(r) for r in by.get((sc, "ga"), [])}
        qmap = {r["run"]: test_improvement_pct(r) for r in by.get((sc, "qiga"), [])}
        runs = sorted(set(gmap) & set(qmap))
        if len(runs) < 3:
            print(f"{sc:<13}   (insufficient paired runs: {len(runs)})")
            continue
        ga = [gmap[i] for i in runs]
        qi = [qmap[i] for i in runs]
        w, p = wilcoxon(qi, ga, alternative="two-sided")
        wins = sum(1 for a, b in zip(qi, ga) if a > b)
        if p < 0.05:
            verdict = ("QIGA better (p<0.05)" if st.mean(qi) > st.mean(ga)
                       else "GA better (p<0.05)")
        else:
            verdict = f"no significant difference ({wins}/{len(runs)} to QIGA)"
        print(f"{sc:<13}{st.mean(ga):10.1f}{st.mean(qi):11.1f}"
              f"{st.mean(qi) - st.mean(ga):+9.1f}{w:9.1f}{p:10.4f}   {verdict}")

    # ---------- 3. equal computational budget --------------------------
    print()
    print("=" * 88)
    print("TABLE 3 — Comparison at EQUAL SIMULATION BUDGET (best fitness; lower is better)")
    print("           QIGA evaluates more unique candidates per generation, so a")
    print("           generation-matched comparison would favour it unfairly")
    print("=" * 88)
    budgets = [200, 400, 600]
    print(f"{'scenario':<13}{'method':<7}" + "".join(f"{b:>12}" for b in budgets))
    print("-" * 88)
    for s in scen_order:
        for m in ("ga", "qiga"):
            recs = by.get((s, m), [])
            if not recs:
                continue
            row = "".join(
                f"{st.mean([fitness_at_budget(r, b) for r in recs]):12.4f}"
                for b in budgets)
            print(f"{s:<13}{m:<7}{row}")

    # ---------- 4. generalisation --------------------------------------
    print()
    print("=" * 88)
    print("TABLE 4 — Generalisation: training vs held-out test performance (%)")
    print("           A large positive gap indicates overfitting to the training traffic")
    print("=" * 88)
    print(f"{'scenario':<13}{'method':<7}{'train':>10}{'test':>10}{'gap':>10}")
    print("-" * 88)
    for s in scen_order:
        for m in ("ga", "qiga"):
            recs = by.get((s, m), [])
            if not recs:
                continue
            tr = st.mean([r["improvement_train_pct"] for r in recs])
            te = st.mean([test_improvement_pct(r) for r in recs])
            print(f"{s:<13}{m:<7}{tr:10.1f}{te:10.1f}{tr - te:+10.1f}")

    # ---------- 5. search diversity ------------------------------------
    print()
    print("=" * 88)
    print("TABLE 5 — Search diversity: unique candidate solutions evaluated")
    print("           A low ratio means the population kept regenerating solutions")
    print("           it had already tried, i.e. premature convergence")
    print("=" * 88)
    print(f"{'scenario':<13}{'method':<7}{'requests':>11}{'unique sims':>13}{'unique %':>11}")
    print("-" * 88)
    for s in scen_order:
        for m in ("ga", "qiga"):
            recs = by.get((s, m), [])
            if not recs:
                continue
            req = st.mean([r["n_requests"] for r in recs])
            sim = st.mean([r["n_simulations"] for r in recs])
            print(f"{s:<13}{m:<7}{req:11.0f}{sim:13.0f}{sim / req * 100:10.1f}%")

    # ---------- 6. family-level pooled result --------------------------
    print()
    print("=" * 88)
    print("TABLE 6 — Pooled by scenario family (held-out test performance, %)")
    print("=" * 88)
    for fam, names in (("steady (validation control)", STEADY_SCENARIOS),
                       ("time-varying (primary test)", TIMEVAR_SCENARIOS)):
        ga, qi = [], []
        for sc in names:
            gmap = {r["run"]: test_improvement_pct(r) for r in by.get((sc, "ga"), [])}
            qmap = {r["run"]: test_improvement_pct(r) for r in by.get((sc, "qiga"), [])}
            for i in sorted(set(gmap) & set(qmap)):
                ga.append(gmap[i]); qi.append(qmap[i])
        print(f"  {fam:<30}GA {_fmt(ga)}   QIGA {_fmt(qi)}   n={len(ga)}")
        if len(ga) >= 3:
            w, p = wilcoxon(qi, ga, alternative="two-sided")
            tag = "SIGNIFICANT" if p < 0.05 else "not significant"
            print(f"  {'':30}Wilcoxon signed-rank W={w:.1f}, p={p:.4f}  ->  {tag}")
    print()


if __name__ == "__main__":
    recs = load_records()
    print(f"loaded {len(recs)} completed experiments\n")
    if recs:
        report(recs)
