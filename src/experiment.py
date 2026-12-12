"""
Experimental campaign runner.

Executes the full factorial experiment:

    7 scenarios  x  {GA, QIGA}  x  10 independent runs
    plus the Fixed-Time (Webster) baseline for every scenario

Protocol
========
Each optimisation run is performed against ONE training traffic realisation
(a training seed). The resulting timing plan is then evaluated on five
HELD-OUT test seeds it has never seen. Reporting only training performance
would be optimistically biased, because the optimiser can exploit the
particular arrival sequence it was tuned against. The gap between training
and test performance is recorded as a measure of generalisation.

Every task writes its own JSON file as soon as it completes, so the campaign
is resumable: re-running skips tasks that already have results. Progress is
appended to results/campaign.log.
"""

import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

from config import (
    SCENARIOS, RESULTS_DIR, N_RUNS, TRAIN_SEED_BASE, TEST_SEEDS,
    GA_PARAMS, QIGA_PARAMS, FITNESS_WEIGHTS,
)

RAW_DIR = RESULTS_DIR / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
LOG_FILE = RESULTS_DIR / "campaign.log"


def log(msg: str) -> None:
    stamp = time.strftime("%H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


# --------------------------------------------------------------------------
def run_task(task):
    """Execute one (method, scenario, run) optimisation task."""
    method, scenario, run_idx = task
    out_path = RAW_DIR / f"{method}__{scenario}__run{run_idx:02d}.json"
    if out_path.exists():
        return f"skip  {out_path.name}"

    # Imports are done inside the worker so each process owns its own libsumo
    # instance (libsumo supports one simulation per process).
    from fitness import (FitnessEvaluator, BASELINE_FITNESS,
                         evaluate_plan_on_seeds)
    from fixed_time import get_baseline_timing
    from ga import run_ga
    from qiga import run_qiga

    t0 = time.time()
    train_seed = TRAIN_SEED_BASE + run_idx

    try:
        evaluator = FitnessEvaluator(scenario, train_seed)

        if method == "ga":
            res = run_ga(evaluator, seed=train_seed)
        elif method == "qiga":
            res = run_qiga(evaluator, seed=train_seed)
        else:
            raise ValueError(f"unknown method {method}")

        # Out-of-sample evaluation on held-out traffic realisations
        test_metrics = evaluate_plan_on_seeds(
            scenario, res["best_greens"], TEST_SEEDS
        )
        baseline_greens = get_baseline_timing(scenario)
        baseline_test = evaluate_plan_on_seeds(
            scenario, baseline_greens, TEST_SEEDS
        )

        record = {
            "method": method,
            "scenario": scenario,
            "family": SCENARIOS[scenario]["family"],
            "run": run_idx,
            "train_seed": train_seed,
            "test_seeds": TEST_SEEDS,
            "best_greens": res["best_greens"],
            "best_fitness_train": res["best_fitness"],
            "baseline_fitness": BASELINE_FITNESS,
            "improvement_train_pct":
                (BASELINE_FITNESS - res["best_fitness"]) / BASELINE_FITNESS * 100,
            "history": res["history"],
            "sims_history": res["sims_history"],
            "n_simulations": res["n_simulations"],
            "n_requests": res["n_requests"],
            "baseline_greens": baseline_greens,
            "test_metrics": test_metrics,
            "baseline_test_metrics": baseline_test,
            "wallclock_s": time.time() - t0,
        }
        out_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return (f"done  {out_path.name}  fit={res['best_fitness']:.4f} "
                f"imp={record['improvement_train_pct']:+.1f}% "
                f"sims={res['n_simulations']} [{record['wallclock_s']:.0f}s]")

    except Exception:
        return f"FAIL  {out_path.name}\n{traceback.format_exc()}"


# --------------------------------------------------------------------------
def build_task_list():
    tasks = []
    for scenario in SCENARIOS:
        for method in ("ga", "qiga"):
            for run_idx in range(N_RUNS):
                tasks.append((method, scenario, run_idx))
    return tasks


def save_baselines():
    """Record the Webster plan and its held-out performance per scenario."""
    from fixed_time import webster_timing
    from fitness import evaluate_plan_on_seeds

    out = {}
    for scenario in SCENARIOS:
        g = webster_timing(scenario)
        out[scenario] = {
            "greens": g,
            "family": SCENARIOS[scenario]["family"],
            "test_metrics": evaluate_plan_on_seeds(scenario, g, TEST_SEEDS),
        }
    (RESULTS_DIR / "baselines.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    log(f"baselines written for {len(out)} scenarios")


def main():
    n_proc = int(os.environ.get("N_PROC", "2"))
    tasks = build_task_list()
    pending = [t for t in tasks
               if not (RAW_DIR / f"{t[0]}__{t[1]}__run{t[2]:02d}.json").exists()]

    log("=" * 68)
    log(f"CAMPAIGN START  tasks={len(tasks)}  pending={len(pending)}  "
        f"processes={n_proc}")
    log(f"weights={FITNESS_WEIGHTS}")
    log(f"GA gens={GA_PARAMS['generations']} pop={GA_PARAMS['population_size']} | "
        f"QIGA gens={QIGA_PARAMS['generations']} pop={QIGA_PARAMS['population_size']}")
    log("=" * 68)

    if not (RESULTS_DIR / "baselines.json").exists():
        save_baselines()

    t0 = time.time()
    done = 0
    with mp.Pool(n_proc) as pool:
        for msg in pool.imap_unordered(run_task, pending):
            done += 1
            elapsed = time.time() - t0
            rate = elapsed / done if done else 0
            eta = rate * (len(pending) - done)
            log(f"({done}/{len(pending)}) {msg}  "
                f"| elapsed {elapsed/60:.1f}m eta {eta/60:.1f}m")

    log(f"CAMPAIGN COMPLETE in {(time.time() - t0)/60:.1f} minutes")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
