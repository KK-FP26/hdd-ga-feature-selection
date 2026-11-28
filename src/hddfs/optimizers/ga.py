"""Genetic Algorithm for feature selection (the case-study paper's tier 1, Section 2.2).

Chromosome: one bit per feature (1 = keep). Initial population: random bit strings. One generation:

    1. pairing     shuffle the population into random parent pairs
    2. crossover   with probability `crossover_rate`, swap the fragment between two random cut points
    3. mutation    flip each bit with probability `mutation_rate` (default 1 / n_features)
    4. repair      an all-zero child gets one random bit switched on
    5. survival    parents + children are pooled and the `n_agents` with the smallest fitness survive

Step 5 is the paper's rule ("the first 100 chromosomes, which have the smallest fitness function values, are selected
to produce the next generation"), i.e. a (mu + lambda) truncation selection; it is elitist by construction.
The paper does not give crossover/mutation rates; 0.8 and 1/n_features are standard defaults (an assumption).
"""

from __future__ import annotations

import time

import numpy as np

from .base import DEFAULT_N_AGENTS, DEFAULT_N_ITERS, FitnessFn, OptimizeResult, repair_mask


class GeneticAlgorithm:
    name = "ga"

    def __init__(
        self,
        n_agents: int = DEFAULT_N_AGENTS,
        n_iters: int = DEFAULT_N_ITERS,
        crossover_rate: float = 0.8,
        mutation_rate: float | None = None,
        init_prob: float = 0.5,
    ) -> None:
        self.n_agents = n_agents
        self.n_iters = n_iters
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.init_prob = init_prob

    def _offspring(self, pop: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n, d = pop.shape
        p_mut = self.mutation_rate if self.mutation_rate is not None else 1.0 / d
        order = rng.permutation(n)
        children = []
        for k in range(0, n - 1, 2):
            a, b = pop[order[k]].copy(), pop[order[k + 1]].copy()
            if rng.random() < self.crossover_rate and d > 2:
                i, j = np.sort(rng.choice(np.arange(1, d), size=2, replace=False))
                a[i:j], b[i:j] = pop[order[k + 1], i:j], pop[order[k], i:j]
            children += [a, b]
        if n % 2:  # odd population: last one is only mutated
            children.append(pop[order[-1]].copy())
        children = np.array(children)
        children ^= rng.random(children.shape) < p_mut
        return np.array([repair_mask(c, rng) for c in children])

    def optimize(self, fitness_fn: FitnessFn, n_features: int, seed: int = 0) -> OptimizeResult:
        """Generation 0 evaluates the random population; each later one breeds n_agents children."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)

        pop = rng.random((self.n_agents, n_features)) < self.init_prob
        pop = np.array([repair_mask(m, rng) for m in pop])
        fits = np.array([fitness_fn(m) for m in pop], dtype=float)
        n_evals = self.n_agents
        history = [float(fits.min())]

        for _ in range(self.n_iters - 1):
            kids = self._offspring(pop, rng)
            kid_fits = np.array([fitness_fn(m) for m in kids], dtype=float)
            n_evals += len(kids)
            pool, pool_fits = np.vstack([pop, kids]), np.concatenate([fits, kid_fits])
            keep = np.argsort(pool_fits, kind="stable")[: self.n_agents]
            pop, fits = pool[keep], pool_fits[keep]
            history.append(float(fits[0]))

        return OptimizeResult(pop[0].copy(), float(fits[0]), history, n_evals, time.perf_counter() - t0)
