"""Fitness function from the case-study paper. LOWER IS BETTER.

fitness(mask) = average class compactness / class separability, on the selected columns only.

- Paper eq. (5)-(10). The paper does not mention any scaling. By default we z-score features once, using the whole
  X passed to `make_fitness` (so a huge counter such as power-on hours cannot dominate the distances); pass
  `standardize=False` for the raw, paper-literal version. Constant columns get std = 1 (no division by zero).
- Compactness of class k: mean Euclidean distance of the class-k samples to the class-k centroid.
  Average compactness: the plain mean over the two classes (each class counts equally, whatever its size).
- Separability: Euclidean distance between the two class centroids.

A small value means "classes are tight and far apart", which is what we want.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

FitnessFn = Callable[[np.ndarray], float]


def zscore(X: np.ndarray) -> np.ndarray:
    """Return a z-scored copy of X (column-wise). Constant columns become all zeros."""
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - mu) / sd


def compactness_separability(Z: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """(average class compactness, separability) of an already-selected, already-scaled matrix Z."""
    classes = np.unique(y)
    centroids = []
    compact = []
    for c in classes:
        Zc = Z[y == c]
        cen = Zc.mean(axis=0)
        centroids.append(cen)
        compact.append(np.linalg.norm(Zc - cen, axis=1).mean())
    separability = float(np.linalg.norm(centroids[1] - centroids[0]))
    return float(np.mean(compact)), separability


def make_fitness(X: np.ndarray, y: np.ndarray, standardize: bool = True) -> FitnessFn:
    """Return `fitness(mask) -> float` (lower is better).

    Rules (docs/01-interface-spec.md): all-False mask -> inf; deterministic; X, y and mask are never modified.
    If the selected columns cannot separate the centroids at all (separability 0) the value is inf.
    """
    if len(np.unique(y)) != 2:
        raise ValueError("fitness needs exactly two classes")
    X = np.asarray(X, dtype=np.float64)
    Z = zscore(X) if standardize else X.copy()  # precomputed once, outside the closure
    y = np.asarray(y).copy()

    def fitness(mask: np.ndarray) -> float:
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            return float("inf")
        compact, sep = compactness_separability(Z[:, mask], y)
        if sep == 0.0:
            return float("inf")
        return compact / sep

    return fitness
