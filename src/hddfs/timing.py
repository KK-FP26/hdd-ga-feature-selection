"""Inference-cost measurement: the thing the case-study paper never measured (owner: Ray)."""

from __future__ import annotations

import numpy as np


def measure_inference(model_name: str, X: np.ndarray, y: np.ndarray, mask: np.ndarray, repeats: int = 30) -> dict:
    """Fit once on all data, then time predict() over the whole X, `repeats` times (warm up first).

    Return {"us_per_sample": float (median), "model_bytes": int, "n_features": int}.

    TODO(Ray): implement. Pin and document measurement conditions (single thread, warm-up).
    """
    raise NotImplementedError("TODO(Ray): implement measure_inference")
