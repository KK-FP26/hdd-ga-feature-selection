"""Stratified k-fold evaluation with accuracy / FPR / FDR (owner: Nazwar)."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np


def cross_validate(
    model_name: str,
    X: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    n_splits: int = 3,
    seed: int = 0,
    select_inside_folds: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> dict:
    """Return {"accuracy","fpr","fdr"} (means over folds) and {"accuracy_std","fpr_std","fdr_std"}.

    FPR = FP / (FP + TN) over healthy drives (label 0). FDR = TP / (TP + FN) over failed drives (label 1).
    If `select_inside_folds` is given, call it on each TRAINING split to get that fold's mask (no leakage);
    otherwise use `mask` for every fold (paper-style).

    TODO(Nazwar): implement.
    """
    raise NotImplementedError("TODO(Nazwar): implement cross_validate")
