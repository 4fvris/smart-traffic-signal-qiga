"""
Adaptive rolling-horizon campaign runner.

Executes the closed-loop counterpart to experiment.py:

    7 scenarios  x  4 control modes  x  10 seeds  =  280 simulations

Modes
=====
    fixed      one plan for the whole run, no adaptation  (the control)
    webster    recompute Webster's closed-form timing on measured demand
    ga         search with the Genetic Algorithm on the delay model
    qiga       search with QIGA on the delay model        (proposed)

Every mode is evaluated honestly in SUMO. Only the INNER optimiser uses the
analytical delay model, because a real controller has milliseconds to choose
its next plan and cannot run a microsimulation to do it.

Normalisation
=============
Each mode is scored against the `fixed` run FOR THE SAME SCENARIO AND SEED,
using the same baseline-referenced composite as the offline campaign. That
makes `fixed` score exactly BASELINE_FITNESS by construction, so its
improvement is 0.0% -- a built-in sanity check on every aggregation.

Statistics
==========
Modes are compared to `fixed` with the WILCOXON SIGNED-RANK test, paired by
(scenario, seed). The runs are matched, not independent, so the rank-sum
(Mann-Whitney) test would be the wrong choice.

Resumability
============
One JSON per (scenario, mode, seed) is written to results/adaptive_raw/ as
soon as it completes, so an interrupted campaign resumes where it stopped.
The aggregate is rebuilt from those files into results/adaptive_results.json.

Configuration, and why these defaults
=====================================
The re-optimisation window defaults to 45 s, NOT the 180 s module default.
window_sweep.py tested 45/60/90/120/180 s against a cap and no cap, 930 runs.
At 180 s every mode was significantly WORSE than the fixed plan: the controller
measures the previous window and applies a plan for the next one, so against
demand that reverses every ~300 s the plan arrives after the traffic it was
computed for has gone.

The 110 s cycle cap is kept, and matters most for the `webster` mode. Webster's
optimum cycle C0 = (1.5L + 5)/(1 - Y) diverges as Y approaches saturation, so on
a surge the uncapped formula returns an enormous cycle -- the behaviour Dion,
Rakha & Kang (2004) describe. GA and QIGA are structurally protected because the
bit encoding bounds every phase at G_MAX.

Override either from the shell:
    set ADAPT_WINDOW=180
    set CYCLE_CAP=none

Result files record the window and cap in their names, so configurations do not
overwrite one another and each can be re-run independently. `fixed` adapts to
nothing, so its runs are shared across every configuration.

Usage
=====
    set N_PROC=10
    python adaptive_experiment.py

Runtime is roughly 3 minutes at N_PROC=10; the inner optimiser works on the
closed-form delay model, so it costs milliseconds per replan.
"""

import json
import multiprocessing as mp
import os
import statistics as st
import time
import traceback
from typing import Dict, List

from scipy.stats import wilcoxon

from config import (
    SCENARIOS, RESULTS_DIR, N_RUNS, TRAIN_SEED_BASE, LOST_TIME,
)

RAW_DIR = RESULTS_DIR / "adaptive_raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = RESULTS_DIR / "adaptive_results.json"
LOG_FILE = RESULTS_DIR / "adaptive_campaign.log"

MODES = ["fixed", "webster", "ga", "qiga"]

# Re-optimisation interval, seconds. Default 45 s, chosen from window_sweep.py
# rather than inherited from adaptive.py's 180 s module default (see above).
WINDOW = int(os.environ.get("ADAPT_WINDOW", "45"))

# Cycle-length cap, seconds.
#
# NOTE FOR THE REPORT: this is a REACTIVE GUARD, not a principled limit. Naive
# flow-based re-timing responded to a demand surge that had already passed by
# blowing the cycle out to 158 s and then 171 s, which penalises every
# approach at once. Capping keeps the responsiveness of flow-based re-timing
# without that damage. Chapter 5 should state it as a design guard and say
# what it was worth, not present it as a derived value.
#
# Set the environment variable CYCLE_CAP=none to disable it.
_cc = os.environ.get("CYCLE_CAP", "110")
CYCLE_CAP = None if _cc.lower() in ("none", "off", "0") else float(_cc)


def log(msg: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _cap_tag():
    return "none" if CYCLE_CAP is None else f"{int(CYCLE_CAP)}"


def _path(scenario: str, mode: str, seed: int):
    # `fixed` never re-optimises, so its result is independent of the window
    # and the cap and is shared across configurations.
    if mode == "fixed":
        return RAW_DIR / f"{scenario}__fixed__seed{seed}.json"
    return RAW_DIR / (f"{scenario}__{mode}__w{WINDOW}__cap{_cap_tag()}"
                      f"__seed{seed}.json")


# --------------------------------------------------------------------------
def run_task(task):
    """Execute one (scenario, mode, seed) adaptive simulation."""
    scenario, mode, seed = task
    out_path = _path(scenario, mode, seed)
    if out_path.exists():
        return f"skip  {out_path.name}"

    # Imported inside the worker so each process owns its own libsumo
    # instance (libsumo supports one simulation per process).
    from adaptive import run_adaptive

    t0 = time.time()
    try:
        # The first seed of each cell also records a time series, which is
        # what the "plans applied over time against the demand profile"
        # figure is drawn from. Collecting it for all 280 runs would bloat
        # the result files for no analytical gain.
        want_series = (seed == TRAIN_SEED_BASE)

        r = run_adaptive(
            scenario,
            mode=mode,
            seed=seed,
            window=WINDOW,
            cycle_cap=CYCLE_CAP,
            collect_timeseries=want_series,
        )
        record = {
            "scenario": scenario,
            "family": SCENARIOS[scenario]["family"],
            "mode": mode,
            "seed": seed,
            "window_s": WINDOW,
            "cycle_cap_s": CYCLE_CAP,
            "metrics": {k: r[k] for k in ("waiting_time", "queue_length",
                                          "travel_time", "throughput",
                                          "co2", "stops")},
            "n_completed": r["n_completed"],
            "n_replans": r["n_replans"],
            "applied_plans": r["applied_plans"],
            "decision_time_ms_mean": r["decision_time_ms_mean"],
            "decision_time_ms_max": r["decision_time_ms_max"],
            "wallclock_s": time.time() - t0,
        }
        if want_series and "timeseries" in r:
            record["timeseries"] = r["timeseries"]

        out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return (f"done  {out_path.name}  wait={r['waiting_time']:.2f} "
                f"queue={r['queue_length']:.2f} replans={r['n_replans']} "
                f"decide={r['decision_time_ms_mean']:.1f}ms "
                f"[{record['wallclock_s']:.0f}s]")

    except Exception:
        return f"FAIL  {out_path.name}\n{traceback.format_exc()}"


def build_task_list():
    seeds = [TRAIN_SEED_BASE + i for i in range(N_RUNS)]
    return [(s, m, sd) for s in SCENARIOS for m in MODES for sd in seeds]


# --------------------------------------------------------------------------
def load_raw() -> List[Dict]:
    out = []
    for p in sorted(RAW_DIR.glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            continue
    return out


def aggregate(records: List[Dict]) -> Dict:
    """
    Score every mode against the `fixed` run for the same scenario and seed.
    """
    from fitness import composite_from_metrics, BASELINE_FITNESS

    # Keyed by the FULL configuration, not just (scenario, mode, seed).
    # results/adaptive_raw can hold several windows and cap settings at once,
    # and a key that omits them lets one configuration silently overwrite
    # another -- which would pool 45 s and 180 s runs into one mean.
    def key(r):
        return (r["scenario"], r["mode"], r["seed"],
                r.get("window_s"), r.get("cycle_cap_s"))

    by = {key(r): r for r in records}

    # `fixed` never re-optimises, so its run is shared across configurations
    # and is keyed on scenario and seed alone.
    fixed = {(r["scenario"], r["seed"]): r
             for r in records if r["mode"] == "fixed"}

    rows = []
    for (scen, mode, seed, win, cap), r in sorted(
            by.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        base = fixed.get((scen, seed))
        if base is None:
            continue
        comp = composite_from_metrics(r["metrics"], base["metrics"])
        rows.append({
            "scenario": scen,
            "family": r["family"],
            "mode": mode,
            "seed": seed,
            "window_s": win,
            "cycle_cap_s": cap,
            "composite": comp,
            "improvement_pct":
                (BASELINE_FITNESS - comp) / BASELINE_FITNESS * 100.0,
            "n_replans": r["n_replans"],
            "decision_time_ms_mean": r["decision_time_ms_mean"],
            "decision_time_ms_max": r["decision_time_ms_max"],
            "metrics": r["metrics"],
        })
    return {
        "baseline_fitness": BASELINE_FITNESS,
        "window_s": WINDOW,
        "cycle_cap_s": CYCLE_CAP,
        "modes": MODES,
        "n_records": len(rows),
        "rows": rows,
    }


def _fmt(vals):
    if not vals:
        return "   n/a  "
    m = st.mean(vals)
    s = st.stdev(vals) if len(vals) > 1 else 0.0
    return f"{m:+6.1f} ± {s:4.1f}"


def report(agg: Dict) -> None:
    # results/adaptive_raw may hold several configurations side by side.
    # Report only the one this run is configured for.
    rows = [r for r in agg["rows"]
            if r["mode"] == "fixed"
            or (r.get("window_s") == agg["window_s"]
                and r.get("cycle_cap_s") == agg["cycle_cap_s"])]
    print()
    print(f"CONFIGURATION REPORTED: window = {agg['window_s']} s, "
          f"cycle cap = {agg['cycle_cap_s']}")
    other = len(agg["rows"]) - len(rows)
    if other > 0:
        print(f"({other} rows from other configurations are in "
              f"adaptive_results.json but excluded from these tables)")
    scen_order = [s for s in SCENARIOS if any(r["scenario"] == s for r in rows)]
    adaptive_modes = [m for m in MODES if m != "fixed"]

    print()
    print("=" * 88)
    print("TABLE A1 - Adaptive control: improvement over the fixed plan (%)")
    print("           mean ± standard deviation across seeds; `fixed` is 0.0 by")
    print("           construction, which is the sanity check on this table")
    print("=" * 88)
    header = f"{'scenario':<13}{'family':<14}"
    for m in MODES:
        header += f"{m:>16}"
    print(header)
    print("-" * 88)
    for s in scen_order:
        line = f"{s:<13}{SCENARIOS[s]['family']:<14}"
        for m in MODES:
            line += f"{_fmt([r['improvement_pct'] for r in rows if r['scenario'] == s and r['mode'] == m]):>16}"
        print(line)

    print()
    print("=" * 88)
    print("TABLE A2 - Each adaptive mode vs the fixed plan")
    print("           Wilcoxon signed-rank, paired by (scenario, seed)")
    print("=" * 88)
    print(f"{'mode':<10}{'mean %':>9}{'sd':>8}{'n':>5}{'W':>9}{'p':>10}   verdict")
    print("-" * 88)
    for m in adaptive_modes:
        pairs = [(r["improvement_pct"], 0.0) for r in rows if r["mode"] == m]
        vals = [a for a, _ in pairs]
        if len(vals) < 3:
            print(f"{m:<10}   (insufficient runs: {len(vals)})")
            continue
        w, p = wilcoxon(vals, [0.0] * len(vals), alternative="two-sided")
        if p < 0.05:
            verdict = ("better than fixed (p<0.05)" if st.mean(vals) > 0
                       else "WORSE than fixed (p<0.05)")
        else:
            verdict = "no significant difference"
        print(f"{m:<10}{st.mean(vals):9.1f}{st.stdev(vals):8.1f}{len(vals):5d}"
              f"{w:9.1f}{p:10.4f}   {verdict}")

    print()
    print("=" * 88)
    print("TABLE A3 - Per-scenario significance vs the fixed plan")
    print("           A negative entry marked SIG is a REGRESSION and must be")
    print("           reported, not buried")
    print("=" * 88)
    print(f"{'scenario':<13}{'mode':<10}{'mean %':>9}{'p':>10}   verdict")
    print("-" * 88)
    for s in scen_order:
        for m in adaptive_modes:
            vals = [r["improvement_pct"] for r in rows
                    if r["scenario"] == s and r["mode"] == m]
            if len(vals) < 3:
                continue
            w, p = wilcoxon(vals, [0.0] * len(vals), alternative="two-sided")
            if p < 0.05:
                tag = "SIG better" if st.mean(vals) > 0 else "SIG WORSE"
            else:
                tag = "ns"
            print(f"{s:<13}{m:<10}{st.mean(vals):9.1f}{p:10.4f}   {tag}")

    print()
    print("=" * 88)
    print("TABLE A4 - Deployability: optimiser decision time per replan")
    print(f"           The control window is {agg['window_s']} s. A mode is")
    print("           deployable only if it decides far inside that window.")
    print("=" * 88)
    print(f"{'mode':<10}{'mean ms':>10}{'max ms':>10}{'replans':>9}"
          f"{'max / window':>15}")
    print("-" * 88)
    for m in adaptive_modes:
        mt = [r["decision_time_ms_mean"] for r in rows if r["mode"] == m]
        xt = [r["decision_time_ms_max"] for r in rows if r["mode"] == m]
        rp = [r["n_replans"] for r in rows if r["mode"] == m]
        if not mt:
            continue
        ratio = max(xt) / (agg["window_s"] * 1000.0)
        print(f"{m:<10}{st.mean(mt):10.2f}{max(xt):10.2f}{st.mean(rp):9.1f}"
              f"{ratio:14.5f}x")
    print()


# --------------------------------------------------------------------------
def main():
    n_proc = int(os.environ.get("N_PROC", "2"))
    tasks = build_task_list()
    pending = [t for t in tasks if not _path(*t).exists()]

    log("=" * 68)
    log(f"ADAPTIVE CAMPAIGN START  tasks={len(tasks)}  pending={len(pending)}  "
        f"processes={n_proc}")
    log(f"modes={MODES}  seeds={N_RUNS}  window={WINDOW}s  "
        f"cycle_cap={CYCLE_CAP}  lost_time={LOST_TIME}s")
    log("=" * 68)

    if pending:
        t0 = time.time()
        done = 0
        with mp.Pool(n_proc) as pool:
            for msg in pool.imap_unordered(run_task, pending):
                done += 1
                elapsed = time.time() - t0
                eta = (elapsed / done) * (len(pending) - done)
                log(f"({done}/{len(pending)}) {msg}  "
                    f"| elapsed {elapsed/60:.1f}m eta {eta/60:.1f}m")
        log(f"ADAPTIVE CAMPAIGN COMPLETE in {(time.time() - t0)/60:.1f} minutes")
    else:
        log("nothing pending - all results already present")

    records = load_raw()
    agg = aggregate(records)
    OUT_FILE.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    log(f"aggregate written to {OUT_FILE.name}  ({agg['n_records']} rows)")
    report(agg)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
