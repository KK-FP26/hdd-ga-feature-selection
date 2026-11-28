"""Binary Particle Swarm Optimization (owner: Nafi). See docs/prd/nafi-pso-integration.md."""

from __future__ import annotations

from .base import DEFAULT_N_AGENTS, DEFAULT_N_ITERS, FitnessFn, OptimizeResult


class BinaryPSO:
    name = "pso"

    def __init__(self, n_agents: int = DEFAULT_N_AGENTS, n_iters: int = DEFAULT_N_ITERS, **hyperparams) -> None:
        self.n_agents = n_agents
        self.n_iters = n_iters
        self.hyperparams = hyperparams  # w, c1, c2, v_max

    def optimize(self, fitness_fn: FitnessFn, n_features: int, seed: int = 0) -> OptimizeResult:
        """TODO(Nafi): binary PSO (sigmoid of velocity -> probability a bit is 1)."""
        raise NotImplementedError("TODO(Nafi): implement BinaryPSO.optimize")
