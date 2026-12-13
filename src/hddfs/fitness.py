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
    y = np.asarray(y)
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("y must be a one-dimensional array with one value per row of X")
    if len(np.unique(y)) != 2:
        raise ValueError("fitness needs exactly two classes")
    if X.shape[1] == 0:
        raise ValueError("X must contain at least one feature")
    Z = zscore(X) if standardize else X.copy()  # precomputed once, outside the closure
    y = y.copy()
    n_features = X.shape[1]

    def fitness(mask: np.ndarray) -> float:
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim != 1 or mask.shape[0] != n_features:
            raise ValueError("mask must be a one-dimensional array with one value per feature")
        if not mask.any():
            return float("inf")
        compact, sep = compactness_separability(Z[:, mask], y)
        if sep == 0.0:
            return float("inf")
        return compact / sep

    return fitness


def make_wrapper_fitness(X: np.ndarray, y: np.ndarray, alpha: float = 0.99, n_splits: int = 3, seed: int = 0) -> FitnessFn:
    """Classifier-based fitness for the extension (the form used by Emary et al. 2016). LOWER IS BETTER.

        fitness(mask) = alpha * balanced_error + (1 - alpha) * (features kept / all features)

    balanced_error = 1 - (FDR + (1 - FPR)) / 2 of our Naive Bayes ("nb" in models.py), averaged over an inner stratified
    `n_splits`-fold CV on the X given. Balanced (not plain) error, because failed drives are the minority and plain error
    would reward a model that calls everything healthy.

    Speed trick: Naive Bayes scores each feature independently, so per fold we precompute, for every validation drive and
    every feature, log P(bin | failed) - log P(bin | healthy). The model's decision for any mask is then one matrix-vector
    product. It gives exactly the predictions of make_model("nb") trained on the fold (checked in tests/test_fitness.py).
    """
    from sklearn.model_selection import StratifiedKFold

    from .models import NB_BINS, make_model

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("y must be a one-dimensional array with one value per row of X")
    if len(np.unique(y)) != 2:
        raise ValueError("fitness needs exactly two classes")
    if X.shape[1] == 0:
        raise ValueError("X must contain at least one feature")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    d = X.shape[1]
    folds = []
    for tr, va in StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y):
        disc = make_model("nb").named_steps["bin"].fit(X[tr])  # same binning as the real model, fit on the fold's train part
        b_tr = disc.transform(X[tr]).astype(int)
        b_va = disc.transform(X[va]).astype(int)
        logp = np.empty((2, d, NB_BINS))
        for c in (0, 1):
            bc = b_tr[y[tr] == c]
            counts = np.stack([np.bincount(bc[:, j], minlength=NB_BINS) for j in range(d)])
            logp[c] = np.log((counts + 1.0) / (len(bc) + NB_BINS))  # Laplace smoothing, = CategoricalNB(alpha=1)
        cols = np.arange(d)
        llr = logp[1][cols, b_va] - logp[0][cols, b_va]  # (n_val, d): evidence for "failed", per feature
        prior = np.log(np.mean(y[tr] == 1)) - np.log(np.mean(y[tr] == 0))
        folds.append((llr, prior, y[va] == 1))

    def fitness(mask: np.ndarray) -> float:
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim != 1 or mask.shape[0] != d:
            raise ValueError("mask must be a one-dimensional array with one value per feature")
        if not mask.any():
            return float("inf")
        m = mask.astype(np.float64)
        errs = []
        for llr, prior, is_failed in folds:
            pred = llr @ m + prior > 0  # ties go to "healthy", as sklearn's argmax does
            fdr = pred[is_failed].mean()
            fpr = pred[~is_failed].mean()
            errs.append(1.0 - (fdr + 1.0 - fpr) / 2.0)
        return alpha * float(np.mean(errs)) + (1.0 - alpha) * mask.sum() / d

    return fitness
