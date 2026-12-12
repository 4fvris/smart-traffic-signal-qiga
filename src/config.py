"""
Central configuration for the QIGA traffic signal optimisation study.

Every design constant used anywhere in the system lives here, so that the
parameter table in the report can be generated directly from this file rather
than transcribed by hand (and therefore drift out of date).

Project : Quantum-Inspired Optimization Algorithms for Smart City Traffic
          Flow Management
Author  : Mohammed Faris Farook (TP071862)
"""

from pathlib import Path

# ==========================================================================
# Paths
# ==========================================================================
ROOT = Path(__file__).resolve().parent.parent
NETWORK_DIR = ROOT / "network"
DEMAND_DIR = ROOT / "demand"
CONFIG_DIR = ROOT / "config"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

NET_FILE = NETWORK_DIR / "junction.net.xml"

for _d in (DEMAND_DIR, CONFIG_DIR, RESULTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def sumocfg_path(scenario: str) -> Path:
    """
    Path of the SUMO configuration file for a scenario.

    The expected name is config/<scenario>.sumocfg. Copying or downloading the
    project through some tools appends ".xml" (giving <scenario>.sumocfg.xml),
    which previously stopped every simulation with "Could not access
    configuration". That variant is accepted as well, and if neither file
    exists the configuration is regenerated from the scenario definition, so a
    damaged copy of the project repairs itself instead of failing.
    """
    cfg = CONFIG_DIR / f"{scenario}.sumocfg"
    if cfg.exists():
        return cfg
    alt = CONFIG_DIR / f"{scenario}.sumocfg.xml"
    if alt.exists():
        return alt
    from demand import build_sumocfg          # local import: demand imports config
    return Path(build_sumocfg(scenario))

# ==========================================================================
# Signal timing design
# ==========================================================================
TLS_ID = "C"

# Program phase indices of the four GREEN phases in junction.tll.xml.
# These are the phases whose durations are the decision variables.
GREEN_PHASE_INDICES = [0, 3, 6, 9]
PHASE_NAMES = ["NS through+right", "NS left", "EW through+right", "EW left"]
N_PHASES = 4

YELLOW_TIME = 3          # s, per phase transition
ALL_RED_TIME = 2         # s, per phase transition
LOST_TIME = N_PHASES * (YELLOW_TIME + ALL_RED_TIME)   # = 20 s per cycle

G_MIN = 10               # s, minimum green per phase
G_MAX = 60               # s, maximum green per phase

# Saturation flow rate per lane, used by Webster's method to size the
# fixed-time baseline. 1900 veh/h/lane is the standard HCM value for an
# urban through lane under ideal conditions.
SATURATION_FLOW = 1900   # veh/h/lane

# Binary encoding: 6 bits per phase over the range [G_MIN, G_MAX]
BITS_PER_PHASE = 6
CHROMOSOME_BITS = N_PHASES * BITS_PER_PHASE          # = 24 bits
SEARCH_SPACE = 2 ** CHROMOSOME_BITS                  # = 16,777,216 candidates

# ==========================================================================
# Simulation control
# ==========================================================================
STEP_LENGTH = 1.0        # s, simulation step

# Queue length is a time-averaged quantity, so it does not need to be sampled
# every single step. Sampling every 5 s matches the aggregation interval of a
# real loop detector and removes ~80% of the per-step TraCI calls, which
# dominate runtime once per-vehicle metrics come from tripinfo.
QUEUE_SAMPLE_INTERVAL = 5

WARMUP_TIME = 120        # s, discarded before metrics are collected so that
                         # the network is loaded when measurement begins
EVAL_DURATION = 900      # s, measurement window used during optimisation
FINAL_DURATION = 3600    # s, measurement window for final evaluation runs

# ==========================================================================
# Traffic demand scenarios
# ==========================================================================
# Turning proportions applied to every approach.
TURN_SPLIT = {"right": 0.20, "through": 0.60, "left": 0.20}

# Scenarios are organised into two FAMILIES.
#
#   Family A (steady)      - demand is constant and known. Webster's method is
#                            the analytical delay optimum under exactly these
#                            assumptions, so this family acts as a VALIDATION
#                            CONTROL: a correct optimiser should converge to
#                            approximately the Webster solution and no method
#                            should significantly beat it.
#
#   Family B (time-varying) - demand changes within the control period, which
#                            is what real traffic does. Webster's defining
#                            assumption fails here, so this family is the
#                            PRIMARY TEST of the proposed optimisation.
#
# Each scenario defines:
#   profile : [(begin, end, {approach: veh/h}), ...] - the actual demand
#   flows   : the demand a traffic engineer would survey and design the
#             fixed-time plan against (the time-weighted mean of the profile)
#
# Profiles span 0 .. (WARMUP_TIME + EVAL_DURATION) so that the whole demand
# pattern falls inside the measurement window.

SCENARIOS = {
    # ================= Family A - steady (validation control) =============
    "low": {
        "family": "steady",
        "description": "Light demand, free-flow conditions",
        "flows": {"N": 300, "S": 300, "E": 300, "W": 300},
        "profile": [(0, 1020, {"N": 300, "S": 300, "E": 300, "W": 300})],
    },
    "medium": {
        "family": "steady",
        "description": "Moderate balanced urban demand",
        "flows": {"N": 700, "S": 700, "E": 700, "W": 700},
        "profile": [(0, 1020, {"N": 700, "S": 700, "E": 700, "W": 700})],
    },
    "high": {
        "family": "steady",
        "description": "Heavy demand with sustained queue formation",
        "flows": {"N": 1100, "S": 1100, "E": 1100, "W": 1100},
        "profile": [(0, 1020, {"N": 1100, "S": 1100, "E": 1100, "W": 1100})],
    },
    "asymmetric": {
        "family": "steady",
        "description": "Strongly unbalanced demand: heavy north-south, "
                       "light east-west",
        "flows": {"N": 1300, "S": 1300, "E": 250, "W": 250},
        "profile": [(0, 1020, {"N": 1300, "S": 1300, "E": 250, "W": 250})],
    },

    # ================= Family B - time-varying (primary test) =============
    "tv_peak": {
        "family": "time_varying",
        "description": "Peak build-up and decay: demand rises to a congested "
                       "peak then recedes, as in a commuter peak period",
        "flows": {"N": 1062, "S": 1062, "E": 1062, "W": 1062},
        "profile": [
            (0,    120,  {"N": 600,  "S": 600,  "E": 600,  "W": 600}),
            (120,  400,  {"N": 900,  "S": 900,  "E": 900,  "W": 900}),
            (400,  700,  {"N": 1600, "S": 1600, "E": 1600, "W": 1600}),
            (700,  1020, {"N": 700,  "S": 700,  "E": 700,  "W": 700}),
        ],
    },
    "tv_switch": {
        "family": "time_varying",
        "description": "Directional reversal: dominant flow switches from "
                       "north-south to east-west within the control period",
        "flows": {"N": 1000, "S": 1000, "E": 1000, "W": 1000},
        "profile": [
            (0,    120,  {"N": 800,  "S": 800,  "E": 800,  "W": 800}),
            (120,  420,  {"N": 1600, "S": 1600, "E": 400,  "W": 400}),
            (420,  720,  {"N": 400,  "S": 400,  "E": 1600, "W": 1600}),
            (720,  1020, {"N": 1000, "S": 1000, "E": 1000, "W": 1000}),
        ],
    },
    "tv_surge": {
        "family": "time_varying",
        "description": "Short intense surge approaching saturation, followed "
                       "by recovery - tests robustness to demand spikes",
        "flows": {"N": 1044, "S": 1044, "E": 1044, "W": 1044},
        "profile": [
            (0,    120,  {"N": 700,  "S": 700,  "E": 700,  "W": 700}),
            (120,  420,  {"N": 800,  "S": 800,  "E": 800,  "W": 800}),
            (420,  620,  {"N": 1900, "S": 1900, "E": 1900, "W": 1900}),
            (620,  1020, {"N": 800,  "S": 800,  "E": 800,  "W": 800}),
        ],
    },
}

STEADY_SCENARIOS = [k for k, v in SCENARIOS.items() if v["family"] == "steady"]
TIMEVAR_SCENARIOS = [k for k, v in SCENARIOS.items() if v["family"] == "time_varying"]

# ==========================================================================
# Vehicle and emission model
# ==========================================================================
# HBEFA3 gasoline Euro-4 passenger car - the SUMO default passenger vehicle
# emission class, as cited in the Phase 1 report.
VEHICLE_TYPE = {
    "id": "car",
    "vClass": "passenger",
    "emissionClass": "HBEFA3/PC_G_EU4",
    "length": "4.5",
    "minGap": "2.5",
    "maxSpeed": "13.89",
    "accel": "2.6",
    "decel": "4.5",
    "sigma": "0.5",
    "tau": "1.0",
}

# ==========================================================================
# Fitness function
# ==========================================================================
# Metrics are normalised against the Fixed-Time (Webster) baseline for the
# SAME scenario and seed, which makes every term dimensionless, bounded in
# practice, and directly interpretable:
#     1.00 = identical to baseline, 0.85 = 15% better than baseline.
#
# Throughput is a maximisation objective and therefore enters with a negative
# sign. Weights sum to 1.0.
FITNESS_WEIGHTS = {
    "waiting_time": 0.30,
    "queue_length": 0.20,
    "travel_time": 0.15,
    "throughput": 0.10,   # applied negatively - higher is better
    "co2": 0.10,
    "stops": 0.15,
}

# ==========================================================================
# Optimisation algorithm parameters
# ==========================================================================
GA_PARAMS = {
    "population_size": 20,
    "generations": 50,
    "crossover_rate": 0.85,
    "mutation_rate": 1.0 / CHROMOSOME_BITS,   # ~1 bit flip per chromosome
    "tournament_size": 3,
    "elitism": 2,
}

QIGA_PARAMS = {
    "population_size": 20,
    "generations": 50,
    "rotation_angle": 0.025 * 3.141592653589793,  # 0.025*pi rad per Han & Kim
    "elitism": 1,
    "catastrophe_threshold": 12,   # generations without improvement before
                                   # partial re-initialisation of Q-bits
    "migration_period": 5,         # generations between global-best migrations
}

# ==========================================================================
# Experimental protocol
# ==========================================================================
N_RUNS = 10              # independent optimisation runs per (method x scenario)

# Train / test seed separation.
#
# A candidate timing plan is optimised against ONE traffic realisation
# (a training seed) and then evaluated on a set of HELD-OUT test seeds it has
# never seen. Without this separation the optimiser can overfit the exact
# arrival sequence it was tuned on, and the reported improvement would be
# optimistically biased. The gap between training and test performance is
# itself reported, as a measure of generalisation.
TRAIN_SEED_BASE = 1000
TEST_SEEDS = [90001, 90002, 90003, 90004, 90005]

METHODS = ["fixed_time", "ga", "qiga"]
