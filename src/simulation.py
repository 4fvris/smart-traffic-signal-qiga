"""
SUMO simulation harness.

Primary entry point:

    run_simulation(scenario, green_times, seed, ...) -> dict of metrics

Applies a candidate green-time vector to the junction, runs a headless SUMO
simulation, and returns the traffic performance metrics used by the fitness
function and the final evaluation.

Design decisions
================

1. libsumo is preferred over socket-based TraCI. The two expose the same API,
   but libsumo runs in-process and is roughly an order of magnitude faster.
   A single optimisation run performs hundreds of simulations, so this is the
   difference between a campaign taking hours and one taking days. TraCI
   remains available as a fallback and for driving the GUI.

2. Per-vehicle metrics come from SUMO's native tripinfo output rather than
   from per-step TraCI polling. This is both faster (the accounting happens
   in C++ instead of a Python loop over every vehicle every step) and more
   CORRECT: traci.vehicle.getAccumulatedWaitingTime only accumulates over a
   rolling window set by --waiting-time-memory, 100 s by default. Journeys
   longer than that window - which occur in the time-varying scenarios - had
   their waiting time systematically under-reported. tripinfo reports true
   whole-journey totals.

3. A warm-up period is discarded, and only vehicles that DEPART after warm-up
   are counted. Measuring from an empty network would flatter every
   controller, because the earliest arrivals never queue.

Metrics returned
================
    waiting_time : mean time per vehicle spent below the halting speed (s)
    queue_length : mean number of halting vehicles across the four approaches
    travel_time  : mean journey duration per vehicle (s)
    throughput   : completed vehicles per hour
    co2          : mean CO2 emitted per vehicle (g)
    stops        : mean number of stops per vehicle
"""

import os
import tempfile
import xml.etree.ElementTree as ET
from typing import Dict, List, Sequence

import sumolib

from config import (
    NET_FILE, CONFIG_DIR, TLS_ID, sumocfg_path, GREEN_PHASE_INDICES,
    WARMUP_TIME, EVAL_DURATION, G_MIN, G_MAX, STEP_LENGTH, LOST_TIME,
    QUEUE_SAMPLE_INTERVAL,
)

INCOMING_EDGES = ["N_in", "E_in", "S_in", "W_in"]

# --------------------------------------------------------------------------
# Backend selection
# --------------------------------------------------------------------------
try:
    import libsumo as _traci
    _BACKEND = "libsumo"
except ImportError:                                   # pragma: no cover
    import traci as _traci
    _BACKEND = "traci"


def backend_name() -> str:
    return _BACKEND


# --------------------------------------------------------------------------
# Base signal program, read once from the network
# --------------------------------------------------------------------------
def _load_base_phases():
    net = sumolib.net.readNet(str(NET_FILE), withPrograms=True)
    prog = list(net.getTLS(TLS_ID).getPrograms().values())[0]
    return [(int(p.duration), p.state) for p in prog.getPhases()]


BASE_PHASES = _load_base_phases()


def build_program(green_times: Sequence[float]):
    """
    Build a complete 12-phase signal program with the supplied green durations
    substituted into the four green phases. Yellow and all-red durations are
    fixed by design and never optimised - they are safety intervals, not free
    parameters.
    """
    if len(green_times) != len(GREEN_PHASE_INDICES):
        raise ValueError(
            f"expected {len(GREEN_PHASE_INDICES)} green times, got {len(green_times)}"
        )
    durations = [d for d, _ in BASE_PHASES]
    for slot, phase_idx in enumerate(GREEN_PHASE_INDICES):
        g = int(round(green_times[slot]))
        durations[phase_idx] = max(G_MIN, min(G_MAX, g))

    phases = [
        _traci.trafficlight.Phase(float(dur), state)
        for dur, (_, state) in zip(durations, BASE_PHASES)
    ]
    return _traci.trafficlight.Logic("optimised", 0, 0, phases)


# --------------------------------------------------------------------------
def _parse_tripinfo(path: str, warmup: float):
    """
    Parse a tripinfo file, keeping only vehicles that departed after warm-up.

    Returns (waits, travels, co2_grams, stops).
    """
    waits, travels, co2s, stops = [], [], [], []
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, FileNotFoundError):
        return waits, travels, co2s, stops

    for ti in root.findall("tripinfo"):
        depart = float(ti.get("depart", -1))
        if depart < warmup:
            continue
        waits.append(float(ti.get("waitingTime", 0.0)))
        travels.append(float(ti.get("duration", 0.0)))
        stops.append(float(ti.get("waitingCount", 0.0)))
        em = ti.find("emissions")
        if em is not None:
            co2s.append(float(em.get("CO2_abs", 0.0)) / 1000.0)   # mg -> g
    return waits, travels, co2s, stops


# --------------------------------------------------------------------------
def run_simulation(
    scenario: str,
    green_times: Sequence[float],
    seed: int = 42,
    duration: int = EVAL_DURATION,
    warmup: int = WARMUP_TIME,
    collect_timeseries: bool = False,
) -> Dict:
    """Run one headless SUMO simulation and return performance metrics."""
    cfg = sumocfg_path(scenario)
    sumo_bin = sumolib.checkBinary("sumo")

    fd, trip_path = tempfile.mkstemp(suffix=".tripinfo.xml")
    os.close(fd)

    cmd = [
        sumo_bin,
        "-c", str(cfg),
        "--seed", str(seed),
        "--tripinfo-output", trip_path,
        # Emissions device on every vehicle, so CO2 appears in tripinfo
        "--device.emissions.probability", "1",
        "--no-step-log", "true",
        "--no-warnings", "true",
        "--duration-log.disable", "true",
    ]

    queue_samples: List[float] = []
    timeseries = [] if collect_timeseries else None

    _traci.start(cmd)
    try:
        _traci.trafficlight.setProgramLogic(TLS_ID, build_program(green_times))
        _traci.trafficlight.setPhase(TLS_ID, 0)

        total_steps = int((warmup + duration) / STEP_LENGTH)
        warmup_steps = int(warmup / STEP_LENGTH)

        for step in range(total_steps):
            _traci.simulationStep()
            if step >= warmup_steps and (step % QUEUE_SAMPLE_INTERVAL == 0):
                halting = sum(
                    _traci.edge.getLastStepHaltingNumber(e)
                    for e in INCOMING_EDGES
                )
                queue_samples.append(float(halting))
                if collect_timeseries:
                    timeseries.append({
                        "time": _traci.simulation.getTime(),
                        "queue": halting,
                        "phase": _traci.trafficlight.getPhase(TLS_ID),
                    })
    finally:
        try:
            _traci.close()          # flushes the tripinfo file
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
        "cycle_length": float(sum(int(round(g)) for g in green_times) + LOST_TIME),
    }
    if collect_timeseries:
        result["timeseries"] = timeseries
    return result


# --------------------------------------------------------------------------
if __name__ == "__main__":
    import time
    from config import SCENARIOS
    print("backend:", backend_name())
    for scen in SCENARIOS:
        t0 = time.time()
        m = run_simulation(scen, [30, 15, 30, 15], seed=1000)
        dt = time.time() - t0
        print(
            f"{scen:<11} wait={m['waiting_time']:7.2f}s queue={m['queue_length']:6.2f} "
            f"travel={m['travel_time']:7.2f}s thru={m['throughput']:7.1f}/h "
            f"co2={m['co2']:7.2f}g stops={m['stops']:5.2f} n={m['n_completed']:<5} "
            f"[{dt:.2f}s]"
        )
