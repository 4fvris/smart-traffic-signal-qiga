"""
Classical Genetic Algorithm - the classical optimisation benchmark.

Standard binary-coded GA:
    - tournament selection
    - two-point crossover
    - bit-flip mutation
    - elitism (best individuals carried forward unchanged)

The GA is deliberately implemented in conventional form rather than tuned for
advantage or handicap. It is the benchmark against which the proposed
quantum-inspired method is judged, so it must be a fair representative of
classical evolutionary optimisation.
"""

import random
from typing import Dict, List

from config import CHROMOSOME_BITS, GA_PARAMS
from fitness import FitnessEvaluator, decode


def _tournament(pop: List[List[int]], fits: List[float],
                k: int, rng: random.Random) -> List[int]:
    """Select one parent by k-way tournament (lower fitness is better)."""
    best_i = rng.randrange(len(pop))
    for _ in range(k - 1):
        i = rng.randrange(len(pop))
        if fits[i] < fits[best_i]:
            best_i = i
    return pop[best_i][:]


def _two_point_crossover(p1: List[int], p2: List[int],
                         rng: random.Random):
    n = len(p1)
    a, b = sorted(rng.sample(range(1, n), 2))
    c1 = p1[:a] + p2[a:b] + p1[b:]
    c2 = p2[:a] + p1[a:b] + p2[b:]
    return c1, c2


def _mutate(ind: List[int], rate: float, rng: random.Random) -> List[int]:
    return [(1 - b) if rng.random() < rate else b for b in ind]


def run_ga(evaluator: FitnessEvaluator, seed: int,
           params: Dict = None, verbose: bool = False,
           on_generation=None) -> Dict:
    """
    Run one GA optimisation.

    Returns a dict with the best plan found, its fitness, the per-generation
    convergence history, and the computational cost in simulation runs.
    """
    p = dict(GA_PARAMS)
    if params:
        p.update(params)

    rng = random.Random(seed)
    n = p["population_size"]

    population = [[rng.randint(0, 1) for _ in range(CHROMOSOME_BITS)]
                  for _ in range(n)]
    fits = [evaluator.evaluate(ind) for ind in population]

    best_i = min(range(n), key=lambda i: fits[i])
    best, best_fit = population[best_i][:], fits[best_i]

    history = [best_fit]
    sims_history = [evaluator.n_simulations]

    for gen in range(p["generations"]):
        # --- elitism: carry the best individuals forward untouched --------
        order = sorted(range(n), key=lambda i: fits[i])
        new_pop = [population[i][:] for i in order[:p["elitism"]]]

        # --- reproduce ----------------------------------------------------
        while len(new_pop) < n:
            par1 = _tournament(population, fits, p["tournament_size"], rng)
            par2 = _tournament(population, fits, p["tournament_size"], rng)
            if rng.random() < p["crossover_rate"]:
                ch1, ch2 = _two_point_crossover(par1, par2, rng)
            else:
                ch1, ch2 = par1, par2
            new_pop.append(_mutate(ch1, p["mutation_rate"], rng))
            if len(new_pop) < n:
                new_pop.append(_mutate(ch2, p["mutation_rate"], rng))

        population = new_pop
        fits = [evaluator.evaluate(ind) for ind in population]

        gen_best_i = min(range(n), key=lambda i: fits[i])
        if fits[gen_best_i] < best_fit:
            best_fit = fits[gen_best_i]
            best = population[gen_best_i][:]

        history.append(best_fit)
        sims_history.append(evaluator.n_simulations)

        if on_generation is not None:
            on_generation(gen + 1, p["generations"], best_fit, decode(best))
        if verbose:
            print(f"    GA gen {gen + 1:>3}: best={best_fit:.4f} "
                  f"plan={decode(best)} sims={evaluator.n_simulations}")

    return {
        "method": "ga",
        "best_bits": best,
        "best_greens": decode(best),
        "best_fitness": best_fit,
        "history": history,
        "sims_history": sims_history,
        "n_simulations": evaluator.n_simulations,
        "n_requests": evaluator.n_requests,
    }
