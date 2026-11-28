"""Binary Particle Swarm Optimization (Kennedy & Eberhart, 1997).

Each particle has a real-valued velocity per feature and a binary position (the mask). Per iteration:

    v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)      standard PSO velocity update
    v = clip(v, -v_max, v_max)                            keeps the sigmoid away from 0/1 saturation
    x_bit = 1 if rand < sigmoid(v) else 0                 velocity -> probability that the bit is 1

pbest is each particle's best mask so far, gbest the swarm's best mask so far.
"""

from __future__ import annotations

import time

import numpy as np

from .base import DEFAULT_N_AGENTS, DEFAULT_N_ITERS, FitnessFn, OptimizeResult, repair_mask


def sigmoid(v: np.ndarray) -> np.ndarray:
    """Logistic function 1 / (1 + exp(-v))."""
    return 1.0 / (1.0 + np.exp(-v))


class BinaryPSO:
    name = "pso"

    def __init__(
        self,
        n_agents: int = DEFAULT_N_AGENTS,
        n_iters: int = DEFAULT_N_ITERS,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        v_max: float = 4.0,
    ) -> None:
        self.n_agents = n_agents
        self.n_iters = n_iters
        self.w, self.c1, self.c2, self.v_max = w, c1, c2, v_max

    def optimize(self, fitness_fn: FitnessFn, n_features: int, seed: int = 0) -> OptimizeResult:
        """Run binary PSO; iteration 0 evaluates the random initial swarm."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        n, d = self.n_agents, n_features

        x = rng.random((n, d)) < 0.5
        x = np.array([repair_mask(m, rng) for m in x])
        v = rng.uniform(-self.v_max, self.v_max, size=(n, d))

        fits = np.array([fitness_fn(m) for m in x], dtype=float)
        n_evals = n
        pbest, pbest_fit = x.copy(), fits.copy()
        g = int(np.argmin(pbest_fit))
        gbest, gbest_fit = pbest[g].copy(), float(pbest_fit[g])
        history = [gbest_fit]

        for _ in range(self.n_iters - 1):
            xf = x.astype(float)
            r1, r2 = rng.random((n, d)), rng.random((n, d))
            v = self.w * v + self.c1 * r1 * (pbest - xf) + self.c2 * r2 * (gbest - xf)
            v = np.clip(v, -self.v_max, self.v_max)
            x = rng.random((n, d)) < sigmoid(v)
            x = np.array([repair_mask(m, rng) for m in x])

            fits = np.array([fitness_fn(m) for m in x], dtype=float)
            n_evals += n
            improved = fits < pbest_fit
            pbest[improved], pbest_fit[improved] = x[improved], fits[improved]
            g = int(np.argmin(pbest_fit))
            if pbest_fit[g] < gbest_fit:
                gbest, gbest_fit = pbest[g].copy(), float(pbest_fit[g])
            history.append(gbest_fit)

        return OptimizeResult(gbest, gbest_fit, history, n_evals, time.perf_counter() - t0)
