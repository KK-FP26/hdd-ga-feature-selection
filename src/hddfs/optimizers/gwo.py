"""Grey Wolf Optimizer, binarized for feature selection (owner: Ray). See docs/prd/ray-gwo-experiments.md."""

from __future__ import annotations

from .base import DEFAULT_N_AGENTS, DEFAULT_N_ITERS, FitnessFn, OptimizeResult


class BinaryGWO:
    name = "gwo"

    def __init__(self, n_agents: int = DEFAULT_N_AGENTS, n_iters: int = DEFAULT_N_ITERS, **hyperparams) -> None:
        self.n_agents = n_agents
        self.n_iters = n_iters
        self.hyperparams = hyperparams

    def optimize(self, fitness_fn: FitnessFn, n_features: int, seed: int = 0) -> OptimizeResult:
        """TODO(Ray): GWO per Mirjalili et al. 2014 (eq. 3.1-3.7) + a transfer function to get a bool mask."""
        raise NotImplementedError("TODO(Ray): implement BinaryGWO.optimize")
