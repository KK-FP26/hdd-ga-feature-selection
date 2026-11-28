"""Reference optimizer and baseline: random search. Done; shows how to satisfy the contract."""

from __future__ import annotations

import time

import numpy as np

from .base import DEFAULT_N_AGENTS, DEFAULT_N_ITERS, FitnessFn, OptimizeResult, repair_mask


class RandomSearch:
    name = "random"

    def __init__(self, n_agents: int = DEFAULT_N_AGENTS, n_iters: int = DEFAULT_N_ITERS, **hyperparams) -> None:
        self.n_agents = n_agents
        self.n_iters = n_iters

    def optimize(self, fitness_fn: FitnessFn, n_features: int, seed: int = 0) -> OptimizeResult:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        best_mask = None
        best_fit = float("inf")
        history: list[float] = []
        n_evals = 0
        for _ in range(self.n_iters):
            for _ in range(self.n_agents):
                mask = repair_mask(rng.random(n_features) < 0.5, rng)
                fit = float(fitness_fn(mask))
                n_evals += 1
                if fit < best_fit or best_mask is None:
                    best_fit, best_mask = fit, mask
            history.append(best_fit)
        return OptimizeResult(
            best_mask=best_mask,
            best_fitness=best_fit,
            history=history,
            n_evals=n_evals,
            wall_time_s=time.perf_counter() - t0,
        )
