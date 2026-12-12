"""
Rolling-horizon window sensitivity sweep.

WHY THIS EXISTS
===============
The first adaptive campaign ran at the module default, ADAPT_WINDOW = 180 s,
with a 110 s cycle cap, and came out significantly WORSE than the fixed plan
on the time-varying scenarios -- the very scenarios adaptation exists to
handle. Inspection of the applied plans showed why: the controller measures
demand over the previous window and applies a plan for the next one, so with a
180 s window against demand that reverses every 300 s, plans arrive after the
traffic they were computed for has gone. On tv_switch the east-west plan was
applied at t = 733 s, thirteen seconds after east-west demand ended.

That is a hypothesis about a PARAMETER, not a verdict on the method. This
script tests it directly: does the failure disappear when the window is short
relative to the timescale of demand variation?

DESIGN
======
    3 time-varying scenarios
      x  3 adaptive modes (webster, ga, qiga)
      x  5 windows (45, 60, 90, 120, 180 s)
      x  2 cycle-cap settings (110 s, uncapped)
      x  10 seeds                                    =  900 runs

  plus the `fixed` control, which depends on neither window nor cap:
    3 scenarios x 10 seeds                           =   30 runs

Each adaptive run is scored against the `fixed` run for the SAME scenario and
seed, using the same baseline-referenced composite as everywhere else, so
`fixed` is 0.0% by construction.

READING THE RESULT
==================
Two outcomes, both usable:

  * If improvement rises as the window shortens, the window is a design
    variable with a defensible operating range, and the sweep IS the
    sensitivity analysis Chapter 5 needs.
  * If it does not, the finding stands on its own: rolling-horizon control
    over an analytical surrogate does not beat a well-sized fixed plan on
    this intersection, and the reason is measurable rather than assumed.

Usage:
    set N_PROC=10
    python window_sweep.py
"""

import json
import multiprocessing as mp
import os
import statistics as st
import time
import traceback
from typing import Dict, List

from scipy.stats import wilcoxon

from config import SCENARIOS, RESULTS_DIR, N_RUNS, TRAIN_SEED_BASE, TIMEVAR_SCENARIOS

RAW_DIR = RESULTS_DIR / "sweep_raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUT_FILE = RESULTS_DIR / "window_sweep_results.json"
LOG_FILE = RESULTS_DIR / "window_sweep.log"

WINDOWS = [45, 60, 90, 120, 180]
CAPS = [110.0, None]
MODES = ["webster", "ga", "qiga"]
SCENARIOS_UNDER_TEST = list(TIMEVAR_SCENARIOS)


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _tag(cap):
    return "none" if cap is None else f"{int(cap)}"


def _path(scenario, mode, window, cap, seed):
    if mode == "fixed":
        return RAW_DIR / f"{scenario}__fixed__seed{seed}.json"
    return RAW_DIR / f"{scenario}__{mode}__w{window}__cap{_tag(cap)}__seed{seed}.json"


# --------------------------------------------------------------------------
def run_task(task):
    scenario, mode, window, cap, seed = task
    out_path = _path(scenario, mode, window, cap, seed)
    if out_path.exists():
        return f"skip  {out_path.name}"

    from adaptive import run_adaptive

    t0 = time.time()
    try:
        r = run_adaptive(scenario, mode=mode, seed=seed,
                         window=window, cycle_cap=cap,
                         collect_timeseries=False)
        cycles = [sum(p) + 20 for _, p in r["applied_plans"]]
        record = {
            "scenario": scenario, "mode": mode, "window_s": window,
            "cycle_cap_s": cap, "seed": seed,
            "metrics": {k: r[k] for k in ("waiting_time", "queue_length",
                                          "travel_time", "throughput",
                                          "co2", "stops")},
            "n_replans": r["n_replans"],
            "cycle_min": min(cycles), "cycle_max": max(cycles),
            "cycle_mean": sum(cycles) / len(cycles),
            "decision_time_ms_mean": r["decision_time_ms_mean"],
            "decision_time_ms_max": r["decision_time_ms_max"],
            "wallclock_s": time.time() - t0,
        }
        out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return (f"done  {out_path.name}  wait={r['waiting_time']:.1f} "
                f"replans={r['n_replans']} cyc={record['cycle_max']:.0f} "
                f"[{record['wallclock_s']:.0f}s]")
    except Exception:
        return f"FAIL  {out_path.name}\n{traceback.format_exc()}"


def build_task_list():
    seeds = [TRAIN_SEED_BASE + i for i in range(N_RUNS)]
    tasks = [(s, "fixed", None, None, sd)
             for s in SCENARIOS_UNDER_TEST for sd in seeds]
    for s in SCENARIOS_UNDER_TEST:
        for m in MODES:
            for w in WINDOWS:
                for c in CAPS:
                    for sd in seeds:
                        tasks.append((s, m, w, c, sd))
    return tasks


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
    from fitness import composite_from_metrics, BASELINE_FITNESS
    fixed = {(r["scenario"], r["seed"]): r for r in records if r["mode"] == "fixed"}
    rows = []
    for r in records:
        if r["mode"] == "fixed":
            continue
        base = fixed.get((r["scenario"], r["seed"]))
        if base is None:
            continue
        comp = composite_from_metrics(r["metrics"], base["metrics"])
        rows.append({
            "scenario": r["scenario"], "mode": r["mode"],
            "window_s": r["window_s"], "cycle_cap_s": r["cycle_cap_s"],
            "seed": r["seed"],
            "improvement_pct": (BASELINE_FITNESS - comp) / BASELINE_FITNESS * 100.0,
            "n_replans": r["n_replans"], "cycle_max": r["cycle_max"],
            "decision_time_ms_mean": r["decision_time_ms_mean"],
        })
    return {"baseline_fitness": BASELINE_FITNESS, "windows": WINDOWS,
            "caps": [_tag(c) for c in CAPS], "modes": MODES,
            "scenarios": SCENARIOS_UNDER_TEST, "n_records": len(rows),
            "rows": rows}


def _sel(rows, **kw):
    return [r for r in rows
            if all((_tag(r["cycle_cap_s"]) == v) if k == "cap"
                   else r[k] == v for k, v in kw.items())]


def report(agg: Dict) -> None:
    rows = agg["rows"]

    print()
    print("=" * 92)
    print("TABLE S1 - Improvement over the fixed plan (%), pooled over the three")
    print("           time-varying scenarios, by re-optimisation window")
    print("=" * 92)
    for cap in agg["caps"]:
        print(f"\n  cycle cap = {cap}")
        print(f"  {'mode':<10}" + "".join(f"{str(w) + ' s':>14}" for w in agg["windows"]))
        print("  " + "-" * 78)
        for m in agg["modes"]:
            line = f"  {m:<10}"
            for w in agg["windows"]:
                v = [r["improvement_pct"] for r in _sel(rows, mode=m, window_s=w, cap=cap)]
                line += f"{st.mean(v):>+9.1f} ± {st.stdev(v):>3.0f}" if len(v) > 1 else f"{'-':>14}"
            print(line)

    print()
    print("=" * 92)
    print("TABLE S2 - Significance vs the fixed plan (Wilcoxon signed-rank, n=30 per cell)")
    print("=" * 92)
    print(f"  {'mode':<10}{'window':>8}{'cap':>7}{'mean %':>9}{'p':>10}   verdict")
    print("  " + "-" * 78)
    best = None
    for m in agg["modes"]:
        for w in agg["windows"]:
            for cap in agg["caps"]:
                v = [r["improvement_pct"] for r in _sel(rows, mode=m, window_s=w, cap=cap)]
                if len(v) < 3:
                    continue
                _, p = wilcoxon(v, [0.0] * len(v), alternative="two-sided")
                mean = st.mean(v)
                if p < 0.05:
                    verdict = "better than fixed" if mean > 0 else "WORSE than fixed"
                else:
                    verdict = "ns"
                if best is None or mean > best[0]:
                    best = (mean, m, w, cap, p)
                print(f"  {m:<10}{w:>8}{cap:>7}{mean:>9.1f}{p:>10.4f}   {verdict}")

    print()
    print("=" * 92)
    print("TABLE S3 - Per-scenario detail at the best configuration found")
    print("=" * 92)
    if best:
        mean, m, w, cap, p = best
        print(f"  best overall: mode={m}  window={w}s  cap={cap}  "
              f"mean={mean:+.1f}%  p={p:.4f}")
        print()
        print(f"  {'scenario':<13}{'mean %':>9}{'sd':>7}{'p':>10}{'replans':>9}{'cyc max':>9}")
        print("  " + "-" * 60)
        for s in agg["scenarios"]:
            v = [r["improvement_pct"] for r in _sel(rows, mode=m, window_s=w, cap=cap, scenario=s)]
            rp = [r["n_replans"] for r in _sel(rows, mode=m, window_s=w, cap=cap, scenario=s)]
            cy = [r["cycle_max"] for r in _sel(rows, mode=m, window_s=w, cap=cap, scenario=s)]
            if len(v) < 3:
                continue
            _, pp = wilcoxon(v, [0.0] * len(v), alternative="two-sided")
            print(f"  {s:<13}{st.mean(v):>9.1f}{st.stdev(v):>7.1f}{pp:>10.4f}"
                  f"{st.mean(rp):>9.1f}{max(cy):>9.0f}")

    print()
    print("=" * 92)
    print("TABLE S4 - Deployability at each window: decision time vs the window itself")
    print("           A controller must decide well inside its own window.")
    print("=" * 92)
    print(f"  {'mode':<10}{'window':>8}{'decide ms':>12}{'ms / window':>14}")
    print("  " + "-" * 60)
    for m in agg["modes"]:
        for w in agg["windows"]:
            v = [r["decision_time_ms_mean"] for r in _sel(rows, mode=m, window_s=w)]
            if not v:
                continue
            print(f"  {m:<10}{w:>8}{st.mean(v):>12.2f}{st.mean(v)/(w*1000):>13.5f}x")
    print()


# --------------------------------------------------------------------------
def main():
    n_proc = int(os.environ.get("N_PROC", "2"))
    tasks = build_task_list()
    pending = [t for t in tasks if not _path(*t).exists()]

    log("=" * 68)
    log(f"WINDOW SWEEP START  tasks={len(tasks)}  pending={len(pending)}  "
        f"processes={n_proc}")
    log(f"windows={WINDOWS}  caps={[_tag(c) for c in CAPS]}  modes={MODES}")
    log(f"scenarios={SCENARIOS_UNDER_TEST}  seeds={N_RUNS}")
    log("=" * 68)

    if pending:
        t0 = time.time()
        done = 0
        with mp.Pool(n_proc) as pool:
            for msg in pool.imap_unordered(run_task, pending):
                done += 1
                if done % 25 == 0 or msg.startswith("FAIL"):
                    el = time.time() - t0
                    log(f"({done}/{len(pending)}) {msg}  | elapsed {el/60:.1f}m "
                        f"eta {(el/done)*(len(pending)-done)/60:.1f}m")
        log(f"SWEEP COMPLETE in {(time.time()-t0)/60:.1f} minutes")
    else:
        log("nothing pending - all sweep results already present")

    agg = aggregate(load_raw())
    OUT_FILE.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    log(f"aggregate written to {OUT_FILE.name}  ({agg['n_records']} rows)")
    report(agg)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
