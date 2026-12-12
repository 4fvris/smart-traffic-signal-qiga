"""
Analytical delay model - Webster's delay equation.

Used as the fitness function for the ADAPTIVE controller. This matters for
practical credibility: a real adaptive traffic signal cannot run a
microsimulation to decide its next timing plan, because the decision has to be
made in the seconds between cycles. Real deployed systems optimise against a
closed-form delay model instead.

Using Webster's delay formula here means the adaptive controller performs a
full QIGA search in milliseconds rather than minutes, so the proposed method is
genuinely real-time deployable rather than only usable offline.

Webster's average delay per vehicle on an approach:

    d = C(1-L)^2 / (2(1 - Lx))            uniform delay
      + x^2 / (2q(1 - x))                 random / overflow delay
      - 0.65 (C/q^2)^(1/3) x^(2+5L)       empirical correction

where
    L = g / C     proportion of the cycle that is effective green
    x = q / (L s) degree of saturation
    q             arrival flow (veh/s)
    s             saturation flow (veh/s)
    C             cycle length (s)

Reference: Webster, F.V. (1958) "Traffic Signal Settings", Road Research
Technical Paper No. 39, HMSO, London.
"""

from typing import Dict, Sequence

from config import LOST_TIME, SATURATION_FLOW, TURN_SPLIT

# Degree of saturation is capped just below 1. Webster's formula diverges at
# x = 1 and is not defined beyond it; capping keeps the optimiser's objective
# finite under oversaturation while still strongly penalising it.
X_CAP = 0.95

# Weight on the oversaturation penalty. Chosen so that a phase served at twice
# its capacity accrues roughly one cycle of additional delay, which restores a
# steeply increasing cost beyond capacity.
OVERSATURATION_K = 1.0

SAT_FLOW_PER_SEC = SATURATION_FLOW / 3600.0

THROUGH_LANES = 2
RIGHT_LANES = 1
LEFT_LANES = 1


def approach_delay(q_vph: float, green: float, cycle: float) -> float:
    """Webster average delay per vehicle (s) for one critical movement."""
    if q_vph <= 0 or green <= 0 or cycle <= 0:
        return 0.0

    q = q_vph / 3600.0                      # veh/s
    lam = green / cycle
    if lam <= 0:
        return 1e6

    capacity = lam * SAT_FLOW_PER_SEC
    x_raw = (q / capacity) if capacity > 0 else 1e6
    x = min(x_raw, X_CAP)

    uniform = cycle * (1 - lam) ** 2 / (2 * (1 - lam * x))
    random_ = (x ** 2) / (2 * q * (1 - x)) if q > 0 and x < 1 else 0.0
    correction = 0.65 * ((cycle / (q ** 2)) ** (1.0 / 3.0)) * (x ** (2 + 5 * lam))
    delay = max(0.0, uniform + random_ - correction)

    # OVERSATURATION PENALTY.
    #
    # Webster's formula is only valid for x < 1. Capping x at 0.95 keeps it
    # finite, but that cap makes starving a high-flow phase look CHEAP: the
    # penalty stops growing exactly where the real cost starts exploding.
    # An optimiser will exploit that - observed directly, with QIGA allocating
    # 23 s to a left-turn phase and the 10 s minimum to a through phase
    # carrying four times the traffic.
    #
    # When demand exceeds capacity the queue grows without bound, and the
    # residual delay accumulated over one cycle is proportional to the
    # unserved excess. Adding that term restores a monotonically increasing
    # cost, so under-serving a heavy movement is correctly punished.
    if x_raw > 1.0:
        excess = x_raw - 1.0
        delay += OVERSATURATION_K * excess * cycle

    return delay


def phase_critical_flows(approach_vph: Dict[str, float]) -> Dict[str, float]:
    """
    Critical per-lane flow served by each of the four phases, given measured
    per-approach volumes. Mirrors the logic used to size the Webster baseline,
    but driven by observed rather than design demand.
    """
    def straight_right(a: str) -> float:
        return max(approach_vph.get(a, 0.0) * TURN_SPLIT["through"] / THROUGH_LANES,
                   approach_vph.get(a, 0.0) * TURN_SPLIT["right"] / RIGHT_LANES)

    def left(a: str) -> float:
        return approach_vph.get(a, 0.0) * TURN_SPLIT["left"] / LEFT_LANES

    return {
        "A": max(straight_right("N"), straight_right("S")),
        "B": max(left("N"), left("S")),
        "C": max(straight_right("E"), straight_right("W")),
        "D": max(left("E"), left("W")),
    }


def total_delay(greens: Sequence[float], approach_vph: Dict[str, float]) -> float:
    """
    Flow-weighted average delay per vehicle across the whole intersection,
    for a candidate green-time vector under measured demand.

    This is the objective the adaptive controller minimises.
    """
    cycle = sum(greens) + LOST_TIME
    q = phase_critical_flows(approach_vph)

    total_q = 0.0
    weighted = 0.0
    for green, key in zip(greens, ("A", "B", "C", "D")):
        qi = q[key]
        if qi <= 0:
            continue
        weighted += qi * approach_delay(qi, green, cycle)
        total_q += qi

    if total_q <= 0:
        return 0.0
    return weighted / total_q


def webster_optimal(approach_vph: Dict[str, float]):
    """
    Closed-form Webster timing for the measured demand - used as the
    'recompute analytically' adaptive mode and as a sanity reference.
    """
    from config import G_MIN, G_MAX, N_PHASES

    q = phase_critical_flows(approach_vph)
    y = {k: v / SATURATION_FLOW for k, v in q.items()}
    Y = sum(y.values())

    if Y <= 0:
        return [G_MIN] * N_PHASES
    if Y >= 0.95:
        C0 = float(G_MAX * N_PHASES + LOST_TIME)
    else:
        C0 = (1.5 * LOST_TIME + 5.0) / (1.0 - Y)

    eff = max(C0 - LOST_TIME, N_PHASES * G_MIN)
    return [int(round(max(G_MIN, min(G_MAX, (y[k] / Y) * eff))))
            for k in ("A", "B", "C", "D")]
