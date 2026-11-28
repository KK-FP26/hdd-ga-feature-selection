"""The optimizer contract (owner: Nafi). Change only via a PR that also updates docs/01-interface-spec.md."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

FitnessFn = Callable[[np.ndarray], float]

DEFAULT_N_AGENTS = 100  # population size in the case-study paper
DEFAULT_N_ITERS = 80    # generation cap in the case-study paper


@dataclass
class OptimizeResult:
    best_mask: np.ndarray                 # bool, (n_features,), never all-False
    best_fitness: float
    history: list[float] = field(default_factory=list)  # best-so-far after each iteration, non-increasing
    n_evals: int = 0
    wall_time_s: float = 0.0


class Optimizer(Protocol):
    name: str

    def __init__(self, n_agents: int = DEFAULT_N_AGENTS, n_iters: int = DEFAULT_N_ITERS, **hyperparams) -> None: ...

    def optimize(self, fitness_fn: FitnessFn, n_features: int, seed: int = 0) -> OptimizeResult: ...


def repair_mask(mask: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Make sure at least one feature is on (an all-False mask is invalid)."""
    if not mask.any():
        mask = mask.copy()
        mask[rng.integers(0, mask.size)] = True
    return mask
