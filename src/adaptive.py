"""
Adaptive rolling-horizon signal control - the closed-loop mode.

Where the offline methods compute ONE timing plan and apply it for the whole
control period, the adaptive controller re-optimises during the run:

    every WINDOW seconds:
        1. measure the arrivals that actually occurred on each approach
        2. optimise a new timing plan for that measured demand
        3. apply it for the next window

This is the closed-loop framework described in the Phase 1 report: traffic
state is observed, processed by the algorithm, and converted into an updated
signal timing decision. The offline modes are open-loop by comparison - they
never see what actually happened.

Why the inner optimiser uses an analytical delay model
=====================================================
A real adaptive controller has seconds, not minutes, to choose its next plan,
so it cannot evaluate candidates by microsimulation. It optimises against a
closed-form delay model instead. Using Webster's delay equation here means a
full QIGA search completes in milliseconds, which makes the proposed method
genuinely deployable rather than an offline-only curiosity. The resulting plan
is then evaluated honestly, in SUMO, exactly like every other method.

Modes
=====
    fixed      no adaptation - a single plan for the whole run (control)
    webster    recompute Webster's closed-form timing on measured demand
    ga         search with the Genetic Algorithm on the delay model
    qiga       search with QIGA on the delay model  (proposed)
"""

import os
import random
import tempfile
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Sequence

import sumolib

from config import (
    CONFIG_DIR, TLS_ID, sumocfg_path, GREEN_PHASE_INDICES, G_MIN, G_MAX, LOST_TIME,
    N_PHASES as N_PHASES_LOCAL,
    WARMUP_TIME, EVAL_DURATION, STEP_LENGTH, QUEUE_SAMPLE_INTERVAL,
    CHROMOSOME_BITS, GA_PARAMS, QIGA_PARAMS,
)
from delay_model import total_delay, webster_optimal
from fitness import decode, encode
from simulation import (
    INCOMING_EDGES, BASE_PHASES, _parse_tripinfo, _traci, build_program,
)

APPROACH_OF_EDGE = {"N_in": "N", "E_in": "E", "S_in": "S", "W_in": "W"}

# Lanes serving each signal phase, as (edge, lane index) pairs.
# Lane layout per approach: 0 = right, 1 & 2 = through, 3 = left.
PHASE_LANES = {
    "A": [("N_in", 0), ("N_in", 1), ("N_in", 2),
          ("S_in", 0), ("S_in", 1), ("S_in", 2)],
    "B": [("N_in", 3), ("S_in", 3)],
    "C": [("E_in", 0), ("E_in", 1), ("E_in", 2),
          ("W_in", 0), ("W_in", 1), ("W_in", 2)],
    "D": [("E_in", 3), ("W_in", 3)],
}


def phase_queues() -> Dict[str, float]:
    """Current number of halting vehicles waiting for each signal phase."""
    return {
        ph: float(sum(_traci.lane.getLastStepHaltingNumber(f"{e}_{i}")
                      for e, i in lanes))
        for ph, lanes in PHASE_LANES.items()
    }


def queue_proportional_split(queues: Dict[str, float],
                             target_cycle: float) -> List[int]:
    """
    Allocate a FIXED cycle between the four phases in proportion to the
    vehicles currently queued for each.

    Holding the cycle length constant is the key design choice. Recomputing
    the cycle from measured flow makes it swing widely (up to 171 s observed),
    and a long cycle penalises every approach; worse, by the time the long
    cycle takes effect the surge that justified it has usually passed. Queue
    length, unlike a windowed flow estimate, is a state variable measured
    right now, so splitting a fixed cycle on it responds without lag.
    """
    available = target_cycle - LOST_TIME - N_PHASES_LOCAL * G_MIN
    if available <= 0:
        return [G_MIN] * N_PHASES_LOCAL

    total = sum(queues.values())
    keys = ("A", "B", "C", "D")
    if total <= 0:
        weights = {k: 0.25 for k in keys}
    else:
        weights = {k: queues[k] / total for k in keys}

    greens = []
    for k in keys:
        g = G_MIN + available * weights[k]
        greens.append(int(round(max(G_MIN, min(G_MAX, g)))))
    return greens

ADAPT_WINDOW = 180          # s between re-optimisations


# ==========================================================================
# Fast inner optimisers - fitness is the analytical delay model
# ==========================================================================
def _optimise_ga(demand: Dict[str, float], rng: random.Random,
                 generations: int = 150, pop: int = 30) -> List[int]:
    def fit(bits):
        return total_delay(decode(bits), demand)

    population = [[rng.randint(0, 1) for _ in range(CHROMOSOME_BITS)]
                  for _ in range(pop)]
    fits = [fit(i) for i in population]
    best_i = min(range(pop), key=lambda i: fits[i])
    best, best_f = population[best_i][:], fits[best_i]

    for _ in range(generations):
        order = sorted(range(pop), key=lambda i: fits[i])
        new = [population[i][:] for i in order[:2]]
        while len(new) < pop:
            def tour():
                b = rng.randrange(pop)
                for _ in range(2):
                    c = rng.randrange(pop)
                    if fits[c] < fits[b]:
                        b = c
                return population[b][:]
            p1, p2 = tour(), tour()
            if rng.random() < 0.85:
                a, b_ = sorted(rng.sample(range(1, CHROMOSOME_BITS), 2))
                p1, p2 = p1[:a] + p2[a:b_] + p1[b_:], p2[:a] + p1[a:b_] + p2[b_:]
            for child in (p1, p2):
                if len(new) < pop:
                    new.append([(1 - x) if rng.random() < 1.0 / CHROMOSOME_BITS
                                else x for x in child])
        population = new
        fits = [fit(i) for i in population]
        i = min(range(pop), key=lambda j: fits[j])
        if fits[i] < best_f:
            best_f, best = fits[i], population[i][:]
    return decode(best)


def _optimise_qiga(demand: Dict[str, float], rng: random.Random,
                   generations: int = 150, pop: int = 30) -> List[int]:
    import math
    from qiga import QIndividual

    def fit(bits):
        return total_delay(decode(bits), demand)

    individuals = [QIndividual(CHROMOSOME_BITS) for _ in range(pop)]
    delta = QIGA_PARAMS["rotation_angle"]

    # WARM START. Webster's closed form is the analytical optimum of this very
    # objective, so starting the search from a random population wastes the
    # budget rediscovering it - and, as measured, often failing to. Seeding the
    # incumbent with the closed-form solution means QIGA can only refine it,
    # never return something worse. This is standard practice when a good
    # analytical solution exists for the surrogate objective.
    seed_bits = encode(webster_optimal(demand))
    gbest, gbest_f = seed_bits[:], fit(seed_bits)
    for ind in individuals:
        ind.best_bits, ind.best_fit = seed_bits[:], gbest_f

    for gen in range(generations):
        obs = []
        for ind in individuals:
            x = ind.observe(rng)
            f = fit(x)
            obs.append((x, f))
            if f < ind.best_fit:
                ind.best_fit, ind.best_bits = f, x[:]
        x, f = min(obs, key=lambda t: t[1])
        if f < gbest_f:
            gbest_f, gbest = f, x[:]
        for ind, (x_i, f_i) in zip(individuals, obs):
            ref = ind.best_bits if ind.best_bits is not None else gbest
            ind.rotate_toward(x_i, f_i, ref, ind.best_fit, delta)

        # Global migration: propagate the incumbent through the population.
        if (gen + 1) % 5 == 0:
            for ind in individuals:
                if gbest_f < ind.best_fit:
                    ind.best_bits, ind.best_fit = gbest[:], gbest_f
    return decode(gbest)


# ==========================================================================
def run_adaptive(
    scenario: str,
    mode: str = "qiga",
    seed: int = 1000,
    window: int = ADAPT_WINDOW,
    duration: int = EVAL_DURATION,
    warmup: int = WARMUP_TIME,
    initial_plan: Sequence[int] = None,
    damping: float = 0.0,
    cycle_cap: float = None,
    collect_timeseries: bool = False,
) -> Dict:
    """
    Run one adaptive simulation and return the same metric dict as
    run_simulation, plus the sequence of plans applied and the optimiser
    decision times.
    """
    from fixed_time import get_baseline_timing

    cfg = sumocfg_path(scenario)
    sumo_bin = sumolib.checkBinary("sumo")
    fd, trip_path = tempfile.mkstemp(suffix=".tripinfo.xml")
    os.close(fd)

    rng = random.Random(seed)
    plan = list(initial_plan) if initial_plan else get_baseline_timing(scenario)

    cmd = [
        sumo_bin, "-c", str(cfg), "--seed", str(seed),
        "--tripinfo-output", trip_path,
        "--device.emissions.probability", "1",
        "--no-step-log", "true", "--no-warnings", "true",
        "--duration-log.disable", "true",
    ]

    queue_samples: List[float] = []
    timeseries = [] if collect_timeseries else None
    applied_plans = [(0.0, list(plan))]
    decision_times_ms: List[float] = []

    seen_ids = {e: set() for e in INCOMING_EDGES}
    window_new = {e: 0 for e in INCOMING_EDGES}

    # A new timing plan is computed at the window boundary but NOT applied
    # immediately. Applying it mid-cycle restarts the signal program from
    # phase 0, truncating whatever phase is running; with a short window this
    # starves the later phases entirely and queues explode. Real controllers
    # therefore switch plans only at a cycle boundary, which is what the
    # pending-plan mechanism below implements.
    pending_plan = None
    prev_phase = 0

    # Exponentially smoothed queue estimate, so the split responds to the
    # trend rather than to one noisy instant.
    q_smooth = {k: 0.0 for k in ("A", "B", "C", "D")}
    Q_ALPHA = 0.15
    target_cycle = float(sum(plan) + LOST_TIME)

    _traci.start(cmd)
    try:
        _traci.trafficlight.setProgramLogic(TLS_ID, build_program(plan))
        _traci.trafficlight.setPhase(TLS_ID, 0)

        total_steps = int((warmup + duration) / STEP_LENGTH)
        warmup_steps = int(warmup / STEP_LENGTH)

        for step in range(total_steps):
            _traci.simulationStep()
            now = _traci.simulation.getTime()

            # --- smoothed queue state (for queue-driven modes) ----------
            if mode in ("queue", "qiga_q"):
                qn = phase_queues()
                for k in q_smooth:
                    q_smooth[k] = (1 - Q_ALPHA) * q_smooth[k] + Q_ALPHA * qn[k]

            # --- measure arrivals on each approach ---------------------
            for e in INCOMING_EDGES:
                for vid in _traci.edge.getLastStepVehicleIDs(e):
                    if vid not in seen_ids[e]:
                        seen_ids[e].add(vid)
                        window_new[e] += 1

            # --- queue sampling ----------------------------------------
            if step >= warmup_steps and (step % QUEUE_SAMPLE_INTERVAL == 0):
                halting = sum(_traci.edge.getLastStepHaltingNumber(e)
                              for e in INCOMING_EDGES)
                queue_samples.append(float(halting))
                if collect_timeseries:
                    timeseries.append({"time": now, "queue": halting,
                                       "phase": _traci.trafficlight.getPhase(TLS_ID)})

            # --- re-optimise at window boundaries -----------------------
            if mode != "fixed" and step > 0 and step % int(window / STEP_LENGTH) == 0:
                demand = {
                    APPROACH_OF_EDGE[e]: window_new[e] * 3600.0 / window
                    for e in INCOMING_EDGES
                }
                t0 = time.perf_counter()
                if mode == "webster":
                    new_plan = webster_optimal(demand)
                elif mode == "ga":
                    new_plan = _optimise_ga(demand, rng)
                elif mode == "qiga":
                    new_plan = _optimise_qiga(demand, rng)
                elif mode == "queue":
                    new_plan = queue_proportional_split(q_smooth, target_cycle)
                elif mode == "qiga_q":
                    # QIGA optimises the split, with the queue state used as
                    # the demand signal and the cycle held fixed.
                    scale = sum(q_smooth.values())
                    if scale <= 0:
                        new_plan = queue_proportional_split(q_smooth, target_cycle)
                    else:
                        pseudo = {
                            "N": q_smooth["A"] * 60, "S": q_smooth["A"] * 60,
                            "E": q_smooth["C"] * 60, "W": q_smooth["C"] * 60,
                        }
                        cand = _optimise_qiga(pseudo, rng)
                        tot = sum(cand)
                        avail = target_cycle - LOST_TIME
                        cand = [max(G_MIN, min(G_MAX, int(round(g * avail / tot))))
                                for g in cand]
                        new_plan = cand
                else:
                    raise ValueError(f"unknown adaptive mode: {mode}")
                decision_times_ms.append((time.perf_counter() - t0) * 1000.0)

                # Damping: move only part of the way toward the newly
                # computed plan. Undamped control chases every fluctuation in
                # measured demand and the resulting cycle-length swings arrive
                # a window too late; damping trades responsiveness for
                # stability, as in any practical feedback controller.
                if damping > 0.0:
                    new_plan = [(1 - damping) * n + damping * c
                                for n, c in zip(new_plan, plan)]
                # Cap the cycle length. The diagnosed failure mode of naive
                # reactive control is the cycle blowing out (171 s observed)
                # in response to a demand surge that has already passed; a
                # long cycle penalises every approach. Capping keeps the
                # responsiveness of flow-based re-timing without that damage.
                if cycle_cap is not None:
                    cyc = sum(new_plan) + LOST_TIME
                    if cyc > cycle_cap:
                        avail = cycle_cap - LOST_TIME
                        tot = sum(new_plan)
                        new_plan = [g * avail / tot for g in new_plan]

                pending_plan = [max(G_MIN, min(G_MAX, int(round(g))))
                                for g in new_plan]
                window_new = {e: 0 for e in INCOMING_EDGES}

            # --- apply a pending plan only at the start of a cycle -------
            cur_phase = _traci.trafficlight.getPhase(TLS_ID)
            if pending_plan is not None and cur_phase == 0 and prev_phase != 0:
                plan = pending_plan
                _traci.trafficlight.setProgramLogic(TLS_ID, build_program(plan))
                applied_plans.append((now, list(plan)))
                pending_plan = None
            prev_phase = cur_phase
    finally:
        try:
            _traci.close()
        except Exception:
            pass

    waits, travels, co2s, stops = _parse_tripinfo(trip_path, warmup)
    try:
        os.unlink(trip_path)
    except OSError:
        pass

    n = len(waits)
    mean = lambda xs: (sum(xs) / len(xs)) if xs else 0.0

    result = {
        "waiting_time": mean(waits),
        "queue_length": mean(queue_samples),
        "travel_time": mean(travels),
        "throughput": n * 3600.0 / duration,
        "co2": mean(co2s),
        "stops": mean(stops),
        "n_completed": n,
        "mode": mode,
        "applied_plans": applied_plans,
        "n_replans": len(applied_plans) - 1,
        "decision_time_ms_mean": mean(decision_times_ms),
        "decision_time_ms_max": max(decision_times_ms) if decision_times_ms else 0.0,
    }
    if collect_timeseries:
        result["timeseries"] = timeseries
    return result


# ==========================================================================
if __name__ == "__main__":
    from config import TIMEVAR_SCENARIOS
    from fixed_time import get_baseline_timing

    print(f"{'scenario':<11}{'mode':<9}{'wait':>8}{'queue':>8}{'travel':>9}"
          f"{'thru':>8}{'stops':>7}{'replans':>8}{'decide ms':>11}")
    print("=" * 80)
    for scen in TIMEVAR_SCENARIOS:
        for mode in ("fixed", "webster", "ga", "qiga"):
            r = run_adaptive(scen, mode=mode, seed=1000)
            print(f"{scen:<11}{mode:<9}{r['waiting_time']:8.2f}"
                  f"{r['queue_length']:8.2f}{r['travel_time']:9.2f}"
                  f"{r['throughput']:8.0f}{r['stops']:7.2f}"
                  f"{r['n_replans']:8d}{r['decision_time_ms_mean']:11.1f}")
        print("-" * 80)
