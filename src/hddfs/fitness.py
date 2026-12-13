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


def make_rf_wrapper_fitness(
    X: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.99,
    n_estimators: int = 30,
    max_depth: int | None = 8,
    seed: int = 0,
) -> FitnessFn:
    """Random-Forest-based wrapper fitness using Out-of-Bag (OOB) balanced error. LOWER IS BETTER.

        fitness(mask) = alpha * balanced_error_oob + (1 - alpha) * (features kept / all features)

    Uses out-of-bag predictions (each tree predicts only drives omitted from its bootstrap sample) and
    caches evaluated masks by bitstring.
    """
    from sklearn.ensemble import RandomForestClassifier

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) != 2 or not np.array_equal(np.unique(y), np.array([0, 1])):
        raise ValueError("RF wrapper fitness needs labels 0 (healthy) and 1 (failed)")
    d = X.shape[1]
    is_failed = y == 1
    cache: dict[bytes, float] = {}

    def fitness(mask: np.ndarray) -> float:
        mask = np.asarray(mask, dtype=bool)
        if not mask.any():
            return float("inf")
        key = mask.tobytes()
        if key in cache:
            return cache[key]
        rf = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            oob_score=True,
            random_state=seed,
            n_jobs=1,
        ).fit(X[:, mask], y)
        prob = rf.oob_decision_function_[:, 1]
        valid = ~np.isnan(prob)
        pred = prob > 0.5
        f_valid = valid & is_failed
        h_valid = valid & (~is_failed)
        if not f_valid.any() or not h_valid.any():
            raise ValueError("RF OOB predictions must cover both classes")
        fdr = float(pred[f_valid].mean())
        fpr = float(pred[h_valid].mean())
        bal_err = 1.0 - (fdr + 1.0 - fpr) / 2.0
        val = alpha * bal_err + (1.0 - alpha) * float(mask.sum()) / d
        cache[key] = val
        return val

    return fitness
