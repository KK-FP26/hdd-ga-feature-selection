"""Stratified k-fold evaluation with accuracy / FPR / FDR."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from sklearn.metrics import confusion_matrix, silhouette_score
from sklearn.model_selection import RepeatedStratifiedKFold

from .fitness import zscore
from .models import make_model


def silhouette_index(X: np.ndarray, y: np.ndarray, mask: np.ndarray, standardize: bool = True) -> float:
    """Silhouette index of the selected features: mean (b - a) / max(a, b) over all drives.

    a = mean distance to the other drives of the same class, b = mean distance to the drives of the other
    class. Range [-1, 1]; higher means tighter, better separated clusters. Distances are Euclidean and, by
    default, computed after z-scoring the selected columns (raw SMART counters differ by orders of magnitude).
    Returns NaN for an empty mask or a single class (the index is undefined).
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return float("nan")
    Z = X[:, mask]
    if standardize:
        Z = zscore(Z)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(silhouette_score(Z, y, metric="euclidean"))


def rates(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """accuracy, FPR = FP/(FP+TN) over healthy (0), FDR = TP/(TP+FN) over failed (1)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": (tp + tn) / (tp + tn + fp + fn),
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "fdr": tp / (tp + fn) if tp + fn else 0.0,
    }


def cross_validate(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    n_splits: int = 3,
    seed: int = 0,
    select_inside_folds: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
    n_repeats: int = 1,
) -> dict:
    """Return {"accuracy","fpr","fdr"} (means over folds) and {"accuracy_std","fpr_std","fdr_std"}.

    If `select_inside_folds` is given, it is called on each TRAINING split to get that fold's mask (no leakage);
    otherwise `mask` is used for every fold (paper-style). Also returns "n_features" (mean over folds).
    `n_repeats` > 1 repeats the stratified k-fold with different shuffles (the paper: 3 folds x 10 iterations).
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("y must be a one-dimensional array with one value per row of X")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.ndim != 1 or mask.shape[0] != X.shape[1]:
            raise ValueError("mask must be a one-dimensional array with one value per feature")
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1")
    skf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    per_fold: dict[str, list[float]] = {"accuracy": [], "fpr": [], "fdr": [], "silhouette": [], "n_features": []}
    for tr, te in skf.split(X, y):
        m = select_inside_folds(X[tr], y[tr]) if select_inside_folds is not None else mask
        m = np.asarray(m, dtype=bool)
        model = make_model(model_name).fit(X[tr][:, m], y[tr])
        r = rates(y[te], model.predict(X[te][:, m]))
        for k, v in r.items():
            per_fold[k].append(float(v))
        per_fold["silhouette"].append(silhouette_index(X[te], y[te], m))
        per_fold["n_features"].append(int(m.sum()))
    out = {}
    for k in ("accuracy", "fpr", "fdr", "silhouette"):
        out[k] = float(np.mean(per_fold[k]))
        out[f"{k}_std"] = float(np.std(per_fold[k]))
    out["n_features"] = float(np.mean(per_fold["n_features"]))
    return out
