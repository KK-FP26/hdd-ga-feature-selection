"""Tier 2: significance scores and pruning (owner: Nazwar). See docs/prd/nazwar-tier2-classifiers.md."""

from __future__ import annotations

import numpy as np


def significance_scores(X: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Length n_features. Score in [0, 1] for selected features, np.nan for unselected.

    Paper: probability that a failed-drive sample lies closer to the failed-class mean than to the
    healthy-class mean (per feature).

    TODO(Nazwar): implement.
    """
    raise NotImplementedError("TODO(Nazwar): implement significance_scores")


def prune_by_significance(mask: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    """Return a new mask with low-score features switched off. Never returns an all-False mask.

    TODO(Nazwar): implement. Check the paper for the threshold it used.
    """
    raise NotImplementedError("TODO(Nazwar): implement prune_by_significance")
