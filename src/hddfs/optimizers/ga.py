"""Genetic Algorithm feature selection (owner: Nabil). See docs/prd/nabil-ga-fitness.md."""

from __future__ import annotations

from .base import DEFAULT_N_AGENTS, DEFAULT_N_ITERS, FitnessFn, OptimizeResult


class GeneticAlgorithm:
    name = "ga"

    def __init__(self, n_agents: int = DEFAULT_N_AGENTS, n_iters: int = DEFAULT_N_ITERS, **hyperparams) -> None:
        self.n_agents = n_agents
        self.n_iters = n_iters
        self.hyperparams = hyperparams  # crossover/mutation rates etc.: take from the paper, document assumptions

    def optimize(self, fitness_fn: FitnessFn, n_features: int, seed: int = 0) -> OptimizeResult:
        """TODO(Nabil): binary-chromosome GA, population n_agents, n_iters generations."""
        raise NotImplementedError("TODO(Nabil): implement GeneticAlgorithm.optimize")
