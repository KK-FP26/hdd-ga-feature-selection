"""Inference-cost measurement: the thing the case-study paper never measured.

Conditions: model fit once on all data; one warm-up predict(); then `repeats` timed predict() calls over the
whole X with BLAS/OpenMP limited to a single thread; we report the median. Model size = len(pickle.dumps(model)).
"""

from __future__ import annotations

import pickle
import time

import numpy as np
from threadpoolctl import threadpool_limits

from .models import make_model


def measure_inference(model_name: str, X: np.ndarray, y: np.ndarray, mask: np.ndarray, repeats: int = 30) -> dict:
    """Return {"us_per_sample": float (median), "model_bytes": int, "n_features": int}."""
    mask = np.asarray(mask, dtype=bool)
    Xm = np.ascontiguousarray(X[:, mask])
    model = make_model(model_name).fit(Xm, y)
    times = []
    with threadpool_limits(limits=1):
        model.predict(Xm)  # warm-up
        for _ in range(repeats):
            t0 = time.perf_counter()
            model.predict(Xm)
            times.append(time.perf_counter() - t0)
    return {
        "us_per_sample": float(np.median(times) / Xm.shape[0] * 1e6),
        "model_bytes": len(pickle.dumps(model)),
        "n_features": int(mask.sum()),
    }
