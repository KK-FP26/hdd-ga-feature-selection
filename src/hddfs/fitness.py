"""Fitness function from the case-study paper (owner: Nabil). LOWER IS BETTER."""

from __future__ import annotations

from typing import Callable

import numpy as np

FitnessFn = Callable[[np.ndarray], float]


def make_fitness(X: np.ndarray, y: np.ndarray) -> FitnessFn:
    """Return `fitness(mask) -> float`.

    Paper: average class compactness / average class separability, on the selected columns only.
    Rules (see docs/01-interface-spec.md): all-False mask -> float("inf"); deterministic; no mutation of X/y/mask.

    TODO(Nabil): implement. See docs/prd/nabil-ga-fitness.md.
    """
    raise NotImplementedError("TODO(Nabil): implement make_fitness")
