"""
Visual runner - launches sumo-gui with a SPECIFIC signal timing plan applied.

Running sumo-gui directly on a .sumocfg uses the placeholder timings stored in
the network file, which are neither the Webster baseline nor an optimised
plan. This script drives the GUI through TraCI so that a chosen plan is
actually in force, which is what makes a visual comparison meaningful.

Note this deliberately uses socket TraCI rather than libsumo: libsumo runs
in-process and cannot drive the graphical interface.

Usage
=====
    python visualise.py <scenario> <plan>

where <plan> is one of:
    webster              the Webster fixed-time baseline
    best                 the best plan found for that scenario in results/
    default              the placeholder plan stored in the network
    25,15,23,13          four explicit green times, in seconds

Examples
========
    python visualise.py tv_switch webster
    python visualise.py tv_switch best
    python visualise.py tv_switch 25,15,23,13

Press the play button in the GUI once it opens. Set Delay to about 60 ms so
vehicle movement is visible.
"""

import glob
import json
import os
import sys

# Force socket TraCI - libsumo cannot drive the GUI.
import traci
import sumolib

from config import (
    CONFIG_DIR, TLS_ID, sumocfg_path, GREEN_PHASE_INDICES, G_MIN, G_MAX,
    RESULTS_DIR, SCENARIOS, WARMUP_TIME, EVAL_DURATION,
)
from simulation import BASE_PHASES
from fixed_time import webster_timing


def resolve_plan(scenario: str, spec: str):
    """Turn a command-line plan specification into four green times."""
    spec = spec.strip().lower()

    if spec == "webster":
        return webster_timing(scenario), "Webster fixed-time baseline"

    if spec == "default":
        return [BASE_PHASES[i][0] for i in GREEN_PHASE_INDICES], \
               "network default (placeholder)"

    if spec == "best":
        best, best_fit, best_method = None, float("inf"), None
        for path in glob.glob(str(RESULTS_DIR / "raw" / f"*__{scenario}__*.json")):
            rec = json.loads(open(path, encoding="utf-8").read())
            if rec["best_fitness_train"] < best_fit:
                best_fit = rec["best_fitness_train"]
                best = rec["best_greens"]
                best_method = rec["method"]
        if best is None:
            raise SystemExit(
                f"No results found for '{scenario}'. Run the experiments first, "
                f"or pass explicit green times."
            )
        return best, f"best {best_method.upper()} plan (fitness {best_fit:.4f})"

    greens = [int(x) for x in spec.split(",")]
    if len(greens) != 4:
        raise SystemExit("Provide exactly four green times, e.g. 25,15,23,13")
    return greens, "user-specified plan"


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        raise SystemExit(1)

    scenario = sys.argv[1]
    if scenario not in SCENARIOS:
        raise SystemExit(
            f"Unknown scenario '{scenario}'. Choose from: {', '.join(SCENARIOS)}"
        )
    plan_spec = sys.argv[2] if len(sys.argv) > 2 else "webster"
    greens, label = resolve_plan(scenario, plan_spec)
    greens = [max(G_MIN, min(G_MAX, int(round(g)))) for g in greens]

    from config import LOST_TIME
    print("=" * 62)
    print(f"  scenario : {scenario}  ({SCENARIOS[scenario]['family']})")
    print(f"             {SCENARIOS[scenario]['description']}")
    print(f"  plan     : {greens}   [{label}]")
    print(f"  cycle    : {sum(greens) + LOST_TIME} s")
    print("=" * 62)
    print("  Press PLAY in the GUI. Set Delay to ~60 ms to watch it run.")
    print("=" * 62)

    cmd = [
        sumolib.checkBinary("sumo-gui"),
        "-c", str(sumocfg_path(scenario)),
        "--seed", "1000",
        "--start", "false",
        "--quit-on-end", "false",
        "--delay", "60",
        "--no-warnings", "true",
    ]
    traci.start(cmd)
    try:
        durations = [d for d, _ in BASE_PHASES]
        for slot, phase_idx in enumerate(GREEN_PHASE_INDICES):
            durations[phase_idx] = greens[slot]
        phases = [
            traci.trafficlight.Phase(float(d), state)
            for d, (_, state) in zip(durations, BASE_PHASES)
        ]
        traci.trafficlight.setProgramLogic(
            TLS_ID, traci.trafficlight.Logic("visualised", 0, 0, phases)
        )
        traci.trafficlight.setPhase(TLS_ID, 0)

        total = WARMUP_TIME + EVAL_DURATION
        step = 0
        while step < total and traci.simulation.getMinExpectedNumber() > 0:
            traci.simulationStep()
            step += 1
    except traci.TraCIException:
        # Window closed by the user - a normal way to end
        pass
    finally:
        try:
            traci.close()
        except Exception:
            pass
    print("done.")


if __name__ == "__main__":
    main()
