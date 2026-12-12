"""
Fixed-Time signal control baseline, sized using Webster's method.

This is deliberately a STRONG baseline rather than a naive equal-split plan.
Webster's method is the standard analytical procedure for fixed-time signal
design and remains in practical use, so beating it is a meaningful result.
Comparing an optimiser against an arbitrarily bad baseline inflates the
apparent improvement - a criticism this study levels at parts of the existing
literature, and which it therefore must not commit itself.

Webster's procedure
===================
For each signal phase i, the critical flow ratio is

    y_i = q_i / s

where q_i is the critical lane flow served by phase i (veh/h/lane) and s is
the saturation flow (veh/h/lane).

    Y  = sum(y_i)                      total flow ratio
    C0 = (1.5 L + 5) / (1 - Y)         optimum cycle length
    g_i = (y_i / Y) x (C0 - L)         effective green per phase

where L is the total lost time per cycle. Greens are then clamped to the
feasible range [G_MIN, G_MAX]; the clamping is itself informative, because it
is precisely where fixed-time control begins to fail under strongly
unbalanced demand.
"""

from typing import Dict, List

from config import (
    SCENARIOS, TURN_SPLIT, SATURATION_FLOW, LOST_TIME,
    G_MIN, G_MAX, N_PHASES,
)

# Lanes available to each movement group on one approach.
THROUGH_LANES = 2
RIGHT_LANES = 1
LEFT_LANES = 1


def critical_lane_flows(scenario: str) -> Dict[str, float]:
    """
    Critical (highest) per-lane demand served by each of the four phases.

    Phase A : N+S through and right   Phase B : N+S left
    Phase C : E+W through and right   Phase D : E+W left
    """
    v = SCENARIOS[scenario]["flows"]

    def straight_right(approach: str) -> float:
        through_per_lane = v[approach] * TURN_SPLIT["through"] / THROUGH_LANES
        right_per_lane = v[approach] * TURN_SPLIT["right"] / RIGHT_LANES
        return max(through_per_lane, right_per_lane)

    def left(approach: str) -> float:
        return v[approach] * TURN_SPLIT["left"] / LEFT_LANES

    return {
        "A": max(straight_right("N"), straight_right("S")),
        "B": max(left("N"), left("S")),
        "C": max(straight_right("E"), straight_right("W")),
        "D": max(left("E"), left("W")),
    }


def webster_timing(scenario: str, verbose: bool = False) -> List[int]:
    """Return the four Webster green times (seconds) for a scenario."""
    q = critical_lane_flows(scenario)
    y = {k: val / SATURATION_FLOW for k, val in q.items()}
    Y = sum(y.values())

    if Y >= 0.95:
        # Demand at or beyond capacity: Webster's formula diverges, so fall
        # back to the maximum practical cycle and split proportionally.
        C0 = float(G_MAX * N_PHASES + LOST_TIME)
    else:
        C0 = (1.5 * LOST_TIME + 5.0) / (1.0 - Y)

    effective_green = max(C0 - LOST_TIME, N_PHASES * G_MIN)
    raw = {k: (y[k] / Y) * effective_green for k in y}
    greens = [int(round(max(G_MIN, min(G_MAX, raw[k])))) for k in ("A", "B", "C", "D")]

    if verbose:
        print(f"  scenario         : {scenario}")
        print(f"  critical flows   : " +
              ", ".join(f"{k}={q[k]:.0f}" for k in "ABCD") + " veh/h/lane")
        print(f"  flow ratios y_i  : " +
              ", ".join(f"{k}={y[k]:.4f}" for k in "ABCD"))
        print(f"  Y                : {Y:.4f}")
        print(f"  Webster cycle C0 : {C0:.1f} s")
        print(f"  raw greens       : " +
              ", ".join(f"{k}={raw[k]:.1f}" for k in "ABCD"))
        print(f"  clamped greens   : {greens}  "
              f"(cycle = {sum(greens) + LOST_TIME} s)")
        clamped = [k for i, k in enumerate("ABCD")
                   if abs(raw[k] - greens[i]) > 0.51]
        if clamped:
            print(f"  NOTE: phases {clamped} were clamped to the feasible range")
    return greens


BASELINE_CACHE: Dict[str, List[int]] = {}


def get_baseline_timing(scenario: str) -> List[int]:
    if scenario not in BASELINE_CACHE:
        BASELINE_CACHE[scenario] = webster_timing(scenario)
    return BASELINE_CACHE[scenario]


if __name__ == "__main__":
    from simulation import run_simulation

    print("=" * 70)
    print("WEBSTER FIXED-TIME BASELINE")
    print("=" * 70)
    for scen in SCENARIOS:
        print()
        g = webster_timing(scen, verbose=True)
        m = run_simulation(scen, g, seed=1)
        print(f"  -> wait={m['waiting_time']:.2f}s  queue={m['queue_length']:.2f}  "
              f"travel={m['travel_time']:.2f}s  thru={m['throughput']:.0f}/h  "
              f"co2={m['co2']:.2f}g")
