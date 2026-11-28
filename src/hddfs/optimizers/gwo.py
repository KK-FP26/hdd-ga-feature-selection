"""Grey Wolf Optimizer (Mirjalili, Mirjalili & Lewis, 2014), binarized for feature selection.

Continuous GWO (paper eq. 3.1-3.7), for every wolf X and every leader L in {alpha, beta, delta}:

    a   decreases linearly from 2 to 0 over the run
    A = 2*a*r1 - a,   C = 2*r2                   (r1, r2 ~ U[0, 1], fresh per wolf, leader and dimension)
    D_L = |C * X_L - X|
    X_L' = X_L - A * D_L
    X_new = (X_alpha' + X_beta' + X_delta') / 3

|A| > 1 pushes a wolf away from the leaders (exploration); |A| < 1 pulls it in (exploitation).

Binarization (in the spirit of Emary et al. 2016, bGWO2): positions stay continuous in [0, 1]; to evaluate a wolf
we take bit = 1 if sigmoid(10 * (x - 0.5)) >= rand. The continuous position is what moves; the mask is only what
gets scored. Leaders are the three wolves whose masks scored best in the current iteration.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from .base import DEFAULT_N_AGENTS, DEFAULT_N_ITERS, FitnessFn, OptimizeResult, repair_mask


def gwo_update(X: np.ndarray, leaders: np.ndarray, a: float, rng: np.random.Generator) -> np.ndarray:
    """One GWO position update. X: (n_wolves, dim); leaders: (3, dim) = alpha, beta, delta."""
    new = np.zeros_like(X)
    for L in leaders:
        A = 2 * a * rng.random(X.shape) - a
        C = 2 * rng.random(X.shape)
        D = np.abs(C * L - X)
        new += L - A * D
    return new / 3.0


def gwo_minimize(
    f: Callable[[np.ndarray], float],
    dim: int,
    lb: float,
    ub: float,
    n_agents: int = 30,
    n_iters: int = 500,
    seed: int = 0,
) -> tuple[np.ndarray, float, list[float]]:
    """Plain continuous GWO on a box [lb, ub]^dim. Used to validate the update rule (e.g. on Sphere)."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(lb, ub, size=(n_agents, dim))
    best_x, best_f, history = None, float("inf"), []
    for t in range(n_iters):
        fits = np.array([f(x) for x in X])
        order = np.argsort(fits)
        if fits[order[0]] < best_f:
            best_f, best_x = float(fits[order[0]]), X[order[0]].copy()
        history.append(best_f)
        a = 2.0 - 2.0 * t / n_iters
        X = np.clip(gwo_update(X, X[order[:3]], a, rng), lb, ub)
    return best_x, best_f, history


def sigmoid_transfer(x: np.ndarray) -> np.ndarray:
    """Transfer function used for binarization: sigmoid(10 * (x - 0.5))."""
    return 1.0 / (1.0 + np.exp(-10.0 * (x - 0.5)))


class BinaryGWO:
    name = "gwo"

    def __init__(self, n_agents: int = DEFAULT_N_AGENTS, n_iters: int = DEFAULT_N_ITERS) -> None:
        self.n_agents = n_agents
        self.n_iters = n_iters

    def optimize(self, fitness_fn: FitnessFn, n_features: int, seed: int = 0) -> OptimizeResult:
        """Binary GWO with continuous positions in [0, 1] and a sigmoid transfer to masks."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        X = rng.random((self.n_agents, n_features))
        best_mask, best_fit, history, n_evals = None, float("inf"), [], 0

        for t in range(self.n_iters):
            masks = rng.random(X.shape) <= sigmoid_transfer(X)
            masks = np.array([repair_mask(m, rng) for m in masks])
            fits = np.array([fitness_fn(m) for m in masks], dtype=float)
            n_evals += self.n_agents
            order = np.argsort(fits, kind="stable")
            if fits[order[0]] < best_fit or best_mask is None:
                best_fit, best_mask = float(fits[order[0]]), masks[order[0]].copy()
            history.append(best_fit)

            a = 2.0 - 2.0 * t / self.n_iters
            # leaders guide via their binary masks (as 0/1 positions), so wolves move toward what actually scored well
            leaders = masks[order[:3]].astype(float)
            X = np.clip(gwo_update(X, leaders, a, rng), 0.0, 1.0)

        return OptimizeResult(best_mask, best_fit, history, n_evals, time.perf_counter() - t0)
