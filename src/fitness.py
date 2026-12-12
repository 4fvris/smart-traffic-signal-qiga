"""
Binary encoding/decoding and the fitness evaluator shared by GA and QIGA.

Encoding
========
A candidate signal timing plan is encoded as a 24-bit binary string, six bits
per signal phase. Each 6-bit segment is decoded to a decimal value and mapped
linearly onto the feasible green-time range:

    d_j = sum_{k=0}^{b-1} x_{j,k} * 2^k
    g_j = G_MIN + (d_j / (2^b - 1)) * (G_MAX - G_MIN)

This is the encoding specified in the Phase 1 report, retained unchanged. It
guarantees every decoded plan satisfies the green-time constraints by
construction, so no infeasible solution is ever generated and no repair
operator is required.

Fitness
=======
Metrics are normalised against the Webster fixed-time baseline for the SAME
scenario and SAME traffic seed:

    F(X) = w1*(W/Wb) + w2*(Q/Qb) + w3*(T/Tb) - w4*(H/Hb) + w5*(C/Cb)
           + w6*(S/Sb)

Lower is better. Waiting time, queue length, travel time, CO2 and stops are
minimised; throughput is maximised and therefore enters negatively.

By construction the baseline itself scores exactly
    w1 + w2 + w3 - w4 + w5 + w6 = 0.80
so any solution scoring below 0.80 outperforms the fixed-time baseline on the
composite objective. This makes fitness values directly interpretable, which
running min-max normalisation would not.
"""

from typing import Dict, List, Sequence, Tuple

from config import (
    BITS_PER_PHASE, N_PHASES, G_MIN, G_MAX, FITNESS_WEIGHTS,
    EVAL_DURATION,
)
from fixed_time import get_baseline_timing
from simulation import run_simulation

# Metrics where a HIGHER value is better, and which therefore enter the
# weighted sum negatively.
MAXIMISE = {"throughput"}


def _signed(key: str, weight: float) -> float:
    return -weight if key in MAXIMISE else weight


# Score achieved by the baseline itself - the break-even line.
#
# Derived from FITNESS_WEIGHTS rather than written out term by term. An earlier
# hand-written version silently fell out of step when a metric was added to the
# configuration, so the optimiser was scoring five metrics while the analysis
# assumed six. Deriving both the constant and the composite from the same
# dictionary makes that class of bug impossible.
BASELINE_FITNESS = sum(_signed(k, w) for k, w in FITNESS_WEIGHTS.items())


def composite_from_metrics(m: Dict, b: Dict) -> float:
    """
    Weighted, baseline-normalised composite score. Lower is better.

    `m` is the candidate's metrics, `b` the baseline's metrics measured under
    identical conditions. Every metric named in FITNESS_WEIGHTS is included
    automatically.
    """
    total = 0.0
    for key, weight in FITNESS_WEIGHTS.items():
        ratio = m[key] / max(b[key], 1e-9)
        total += _signed(key, weight) * ratio
    return total


# --------------------------------------------------------------------------
# Encoding / decoding
# --------------------------------------------------------------------------
def decode(bits: Sequence[int]) -> List[int]:
    """Decode a 24-bit chromosome into four green times (seconds)."""
    greens = []
    span = G_MAX - G_MIN
    denom = (2 ** BITS_PER_PHASE) - 1
    for j in range(N_PHASES):
        seg = bits[j * BITS_PER_PHASE:(j + 1) * BITS_PER_PHASE]
        d = 0
        for k, bit in enumerate(seg):
            d += bit * (2 ** k)
        greens.append(int(round(G_MIN + (d / denom) * span)))
    return greens


def encode(greens: Sequence[float]) -> List[int]:
    """Inverse of decode - used to seed a population with a known plan."""
    bits = []
    span = G_MAX - G_MIN
    denom = (2 ** BITS_PER_PHASE) - 1
    for g in greens:
        g = max(G_MIN, min(G_MAX, g))
        d = int(round((g - G_MIN) / span * denom))
        for k in range(BITS_PER_PHASE):
            bits.append((d >> k) & 1)
    return bits


# --------------------------------------------------------------------------
# Fitness evaluator
# --------------------------------------------------------------------------
class FitnessEvaluator:
    """
    Evaluates candidate chromosomes for one (scenario, training seed) pair.

    Tracks both the number of fitness REQUESTS and the number of actual SUMO
    simulations performed. Identical chromosomes are cached, since both
    algorithms regenerate duplicates and re-simulating them would waste time.
    Caching is applied identically to GA and QIGA, so the search-efficiency
    comparison between them remains fair; the simulation count is the true
    computational cost and is what gets reported.
    """

    def __init__(self, scenario: str, seed: int, duration: int = EVAL_DURATION):
        self.scenario = scenario
        self.seed = seed
        self.duration = duration

        self.baseline_greens = get_baseline_timing(scenario)
        self.baseline = run_simulation(
            scenario, self.baseline_greens, seed=seed, duration=duration
        )

        self._cache: Dict[Tuple[int, ...], float] = {}
        self.n_requests = 0
        self.n_simulations = 1        # the baseline run itself

    # ---------------------------------------------------------------
    def composite(self, m: Dict) -> float:
        return composite_from_metrics(m, self.baseline)

    def evaluate_greens(self, greens: Sequence[int]) -> float:
        key = tuple(int(g) for g in greens)
        self.n_requests += 1
        if key in self._cache:
            return self._cache[key]
        m = run_simulation(
            self.scenario, list(key), seed=self.seed, duration=self.duration
        )
        self.n_simulations += 1
        f = self.composite(m)
        self._cache[key] = f
        return f

    def evaluate(self, bits: Sequence[int]) -> float:
        return self.evaluate_greens(decode(bits))

    # ---------------------------------------------------------------
    def improvement_vs_baseline(self, f: float) -> float:
        """Percentage improvement of a fitness value over the baseline."""
        return (BASELINE_FITNESS - f) / abs(BASELINE_FITNESS) * 100.0


def evaluate_plan_on_seeds(scenario: str, greens: Sequence[int],
                           seeds: Sequence[int],
                           duration: int = EVAL_DURATION) -> Dict:
    """
    Evaluate a fixed timing plan across several held-out traffic seeds and
    return the mean of each raw metric. Used for out-of-sample testing.
    """
    keys = list(FITNESS_WEIGHTS.keys())
    acc = {k: [] for k in keys}
    for s in seeds:
        m = run_simulation(scenario, list(greens), seed=s, duration=duration)
        for k in keys:
            acc[k].append(m[k])
    return {k: sum(v) / len(v) for k, v in acc.items()}
