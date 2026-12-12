"""
Quantum-Inspired Genetic Algorithm (QIGA) - the proposed method.

Implements the quantum-inspired evolutionary algorithm of Han & Kim (2002),
which represents individuals as Q-bit strings and evolves them with a quantum
rotation gate rather than with crossover and mutation.

Representation
==============
A Q-bit holds a pair of probability amplitudes

    q_i = [alpha_i, beta_i]^T ,   |alpha_i|^2 + |beta_i|^2 = 1

where |alpha_i|^2 is the probability of observing 0 and |beta_i|^2 the
probability of observing 1. All Q-bits are initialised to
alpha = beta = 1/sqrt(2), an equal superposition representing complete
uncertainty over the whole 16.7-million-point search space.

Observation
===========
A Q-bit chromosome is collapsed to a classical binary string by drawing
r ~ U(0,1) per bit and setting

    x_i = 0  if r < |alpha_i|^2 ,   else  1

Unlike a GA chromosome, which is one fixed point in the search space, a Q-bit
chromosome encodes a probability DISTRIBUTION over solutions. This is the
structural difference between the two methods.

Rotation gate
=============
After evaluation, amplitudes are rotated toward the better-performing solution:

    [alpha']   [cos(theta)  -sin(theta)] [alpha]
    [beta' ] = [sin(theta)   cos(theta)] [beta ]

Writing alpha = cos(phi), beta = sin(phi), rotation by theta maps
phi -> phi + theta. To increase the probability of observing 1 the amplitude
angle must move toward the beta axis, and the required direction depends on
which quadrant the Q-bit currently occupies. This is captured exactly by

    toward 1 :  theta = +delta_theta * sign(alpha * beta)
    toward 0 :  theta = -delta_theta * sign(alpha * beta)

which can be verified to hold in all four quadrants. Xiong et al. (2018) show
that this direction-and-angle choice is the dominant factor in the
convergence behaviour of quantum-inspired evolutionary algorithms.

Amplitudes are clamped so that no observation probability falls outside
[0.01, 0.99]. Without this a Q-bit can collapse irreversibly to a single
value, destroying the probabilistic search that distinguishes QIGA from GA.

Population structure
====================
Following Han & Kim, each Q-individual retains its own LOCAL best solution and
rotates toward it, while a GLOBAL best is tracked across the population.
Periodic global migration replaces the local bests with the global best,
which propagates good structure through the population. A catastrophe
(partial re-initialisation to superposition) fires after prolonged stagnation
to escape a converged basin.
"""

import math
import random
from typing import Dict, List

from config import CHROMOSOME_BITS, QIGA_PARAMS
from fitness import FitnessEvaluator, decode

INV_SQRT2 = 1.0 / math.sqrt(2.0)

# Observation probabilities are held inside these bounds so a Q-bit can never
# collapse permanently onto one value.
P_MIN, P_MAX = 0.01, 0.99
AMP_MIN = math.sqrt(P_MIN)
AMP_MAX = math.sqrt(P_MAX)


class QIndividual:
    """One Q-bit chromosome with its own local best solution."""

    def __init__(self, n_bits: int):
        self.alpha = [INV_SQRT2] * n_bits
        self.beta = [INV_SQRT2] * n_bits
        self.best_bits: List[int] = None
        self.best_fit = float("inf")

    def observe(self, rng: random.Random) -> List[int]:
        """Collapse the Q-bit chromosome into a classical binary string."""
        return [
            0 if rng.random() < (a * a) else 1
            for a in self.alpha
        ]

    def rotate_toward(self, x: List[int], f_x: float,
                      b: List[int], f_b: float, delta: float) -> None:
        """
        Apply the rotation gate, moving each Q-bit toward the corresponding
        bit of the better solution b.

        Following Han & Kim's lookup table, rotation is applied only where the
        observed bit differs from the reference bit AND the reference solution
        is the better of the two. Where the observation is already at least as
        good, the Q-bit is left alone.
        """
        if f_x <= f_b:
            return                      # observation is better; nothing to learn

        for i in range(len(self.alpha)):
            if x[i] == b[i]:
                continue

            a, bt = self.alpha[i], self.beta[i]
            prod = a * bt
            s = 1.0 if prod == 0.0 else math.copysign(1.0, prod)
            theta = (delta * s) if b[i] == 1 else (-delta * s)

            c, sn = math.cos(theta), math.sin(theta)
            na = a * c - bt * sn
            nb = a * sn + bt * c

            # Renormalise, then clamp to preserve exploration
            norm = math.hypot(na, nb) or 1.0
            na, nb = na / norm, nb / norm

            mag = min(max(abs(na), AMP_MIN), AMP_MAX)
            na = math.copysign(mag, na if na != 0 else 1.0)
            nb = math.copysign(math.sqrt(max(0.0, 1.0 - mag * mag)),
                               nb if nb != 0 else 1.0)

            self.alpha[i], self.beta[i] = na, nb

    def reinitialise(self, rng: random.Random, fraction: float = 1.0) -> None:
        """Restore Q-bits to equal superposition (catastrophe operator)."""
        for i in range(len(self.alpha)):
            if rng.random() < fraction:
                self.alpha[i] = INV_SQRT2
                self.beta[i] = INV_SQRT2
        self.best_bits = None
        self.best_fit = float("inf")


def run_qiga(evaluator: FitnessEvaluator, seed: int,
             params: Dict = None, verbose: bool = False,
             on_generation=None) -> Dict:
    """
    Run one QIGA optimisation.

    Returns the best plan found, its fitness, the per-generation convergence
    history, and the computational cost in simulation runs.
    """
    p = dict(QIGA_PARAMS)
    if params:
        p.update(params)

    rng = random.Random(seed)
    n = p["population_size"]
    delta = p["rotation_angle"]
    migration_period = p.get("migration_period", 5)

    pop = [QIndividual(CHROMOSOME_BITS) for _ in range(n)]

    global_best_bits: List[int] = None
    global_best_fit = float("inf")

    history: List[float] = []
    sims_history: List[int] = []
    stagnation = 0

    for gen in range(p["generations"] + 1):
        # ---- observe and evaluate ------------------------------------
        observations = []
        for ind in pop:
            x = ind.observe(rng)
            f = evaluator.evaluate(x)
            observations.append((x, f))

            if f < ind.best_fit:
                ind.best_fit = f
                ind.best_bits = x[:]

        gen_best_x, gen_best_f = min(observations, key=lambda t: t[1])
        if gen_best_f < global_best_fit:
            global_best_fit = gen_best_f
            global_best_bits = gen_best_x[:]
            stagnation = 0
        else:
            stagnation += 1

        history.append(global_best_fit)
        sims_history.append(evaluator.n_simulations)

        if on_generation is not None:
            on_generation(gen, p["generations"], global_best_fit,
                          decode(global_best_bits))
        if verbose:
            print(f"    QIGA gen {gen:>3}: best={global_best_fit:.4f} "
                  f"plan={decode(global_best_bits)} "
                  f"sims={evaluator.n_simulations}")

        if gen == p["generations"]:
            break

        # ---- rotation gate update toward each individual's local best -
        for ind, (x, f) in zip(pop, observations):
            ref_bits = ind.best_bits if ind.best_bits is not None else global_best_bits
            ref_fit = ind.best_fit
            ind.rotate_toward(x, f, ref_bits, ref_fit, delta)

        # ---- global migration ----------------------------------------
        if migration_period and (gen + 1) % migration_period == 0:
            for ind in pop:
                if global_best_fit < ind.best_fit:
                    ind.best_bits = global_best_bits[:]
                    ind.best_fit = global_best_fit

        # ---- catastrophe on prolonged stagnation ---------------------
        if stagnation >= p["catastrophe_threshold"]:
            keep = p.get("elitism", 1)
            ranked = sorted(range(n), key=lambda i: pop[i].best_fit)
            for idx in ranked[keep:]:
                pop[idx].reinitialise(rng, fraction=0.5)
            stagnation = 0
            if verbose:
                print(f"    QIGA gen {gen:>3}: catastrophe triggered")

    return {
        "method": "qiga",
        "best_bits": global_best_bits,
        "best_greens": decode(global_best_bits),
        "best_fitness": global_best_fit,
        "history": history,
        "sims_history": sims_history,
        "n_simulations": evaluator.n_simulations,
        "n_requests": evaluator.n_requests,
    }
