"""Stratified k-fold evaluation with accuracy / FPR / FDR."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import RepeatedStratifiedKFold

from .models import make_model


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
    skf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    per_fold: dict[str, list[float]] = {"accuracy": [], "fpr": [], "fdr": [], "n_features": []}
    for tr, te in skf.split(X, y):
        m = select_inside_folds(X[tr], y[tr]) if select_inside_folds is not None else mask
        m = np.asarray(m, dtype=bool)
        model = make_model(model_name).fit(X[tr][:, m], y[tr])
        r = rates(y[te], model.predict(X[te][:, m]))
        for k, v in r.items():
            per_fold[k].append(float(v))
        per_fold["n_features"].append(int(m.sum()))
    out = {}
    for k in ("accuracy", "fpr", "fdr"):
        out[k] = float(np.mean(per_fold[k]))
        out[f"{k}_std"] = float(np.std(per_fold[k]))
    out["n_features"] = float(np.mean(per_fold["n_features"]))
    return out
