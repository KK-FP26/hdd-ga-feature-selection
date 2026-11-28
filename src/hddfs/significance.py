"""Tier 2: significance scores and pruning.

For a selected feature j, the score is the fraction of failed-drive samples whose value of j is closer to the
failed-class mean than to the healthy-class mean:

    score_j = mean over failed samples i of  [ |x_ij - mu_failed_j| < |x_ij - mu_healthy_j| ]

A score near 1 means the feature alone puts almost every failed drive on the "failed" side; near 0.5 or below means
it barely helps. Per-feature distances do not change under scaling, so raw or standardized X give the same score.
"""

from __future__ import annotations

import numpy as np


def significance_scores(X: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Length n_features. Score in [0, 1] for selected features, np.nan for unselected."""
    mask = np.asarray(mask, dtype=bool)
    scores = np.full(X.shape[1], np.nan)
    Xs = X[:, mask]
    mu_f = Xs[y == 1].mean(axis=0)
    mu_h = Xs[y == 0].mean(axis=0)
    F = Xs[y == 1]
    closer = np.abs(F - mu_f) < np.abs(F - mu_h)
    scores[mask] = closer.mean(axis=0)
    return scores


def prune_by_significance(mask: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    """Return a new mask keeping only selected features with score >= threshold.

    Never returns an all-False mask: if nothing passes, the single best-scoring selected feature is kept.
    """
    mask = np.asarray(mask, dtype=bool)
    keep = mask & (np.nan_to_num(scores, nan=-np.inf) >= threshold)
    if not keep.any():
        keep = np.zeros_like(mask)
        keep[int(np.nanargmax(np.where(mask, scores, np.nan)))] = True
    return keep
