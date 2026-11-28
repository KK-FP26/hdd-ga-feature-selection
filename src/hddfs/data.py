"""Dataset container, loader (Bima), and a synthetic generator (done)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Dataset:
    X: np.ndarray                 # (n_samples, n_features), float64
    y: np.ndarray                 # (n_samples,), int, 1 = failed, 0 = healthy
    feature_names: list[str]
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        assert self.X.ndim == 2, "X must be 2-D"
        assert self.y.shape == (self.X.shape[0],), "y must match X rows"
        assert len(self.feature_names) == self.X.shape[1], "one name per column"


ID_COLUMNS = ["serial_number", "model", "date", "label"]


def load_dataset(path: str = "data/processed/drives.parquet") -> Dataset:
    """Load the one-row-per-drive table built by scripts/build_dataset.py.

    Every column that is not an id column (serial_number, model, date, label) is a SMART feature.
    The data card written next to it (`<path minus .parquet>.meta.json`) becomes `Dataset.meta`.
    """
    import json
    from pathlib import Path

    import pandas as pd

    df = pd.read_parquet(path)
    features = [c for c in df.columns if c not in ID_COLUMNS]
    meta_path = Path(path).with_suffix(".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.setdefault("source", str(path))
    X = df[features].to_numpy(dtype=np.float64)
    if np.isnan(X).any():
        raise ValueError(f"{path} contains NaNs; rebuild it with scripts/build_dataset.py")
    return Dataset(X=X, y=df["label"].to_numpy(dtype=int), feature_names=features, meta=meta)


def make_synthetic_dataset(
    n_samples: int = 600,
    n_features: int = 42,
    n_informative: int = 8,
    failed_fraction: float = 0.27,
    seed: int = 0,
) -> Dataset:
    """Fake SMART-like data so everyone can develop before the real table exists.

    The first `n_informative` columns carry a class signal; the rest are noise. Values are
    non-negative (like SMART counters) so MultinomialNB works. Not meant to look realistic.
    """
    rng = np.random.default_rng(seed)
    n_failed = int(round(n_samples * failed_fraction))
    y = np.zeros(n_samples, dtype=int)
    y[:n_failed] = 1
    rng.shuffle(y)

    X = rng.gamma(shape=2.0, scale=1.0, size=(n_samples, n_features))
    # informative columns: failed drives are shifted upward
    shift = rng.uniform(1.0, 2.5, size=n_informative)
    X[:, :n_informative] += y[:, None] * shift[None, :]

    names = [f"smart_{i}" for i in range(n_features)]
    meta = {
        "source": "synthetic",
        "n_informative": n_informative,
        "informative_columns": list(range(n_informative)),
        "seed": seed,
    }
    return Dataset(X=X.astype(np.float64), y=y, feature_names=names, meta=meta)


SMART_NAMES = {
    1: "Read Error Rate", 3: "Spin-Up Time", 4: "Start/Stop Count", 5: "Reallocated Sectors", 7: "Seek Error Rate",
    9: "Power-On Hours", 10: "Spin Retry Count", 12: "Power Cycle Count", 183: "SATA Downshift Errors",
    184: "End-to-End Error", 187: "Reported Uncorrectable", 188: "Command Timeout", 189: "High Fly Writes",
    190: "Airflow Temperature", 191: "G-Sense Error Rate", 192: "Power-off Retract Count", 193: "Load/Unload Cycles",
    194: "Temperature", 197: "Current Pending Sectors", 198: "Uncorrectable Sectors", 199: "UltraDMA CRC Errors",
    240: "Head Flying Hours", 241: "Total LBAs Written", 242: "Total LBAs Read",
}


def pretty_name(column: str) -> str:
    """'smart_187_raw' -> '#187 Reported Uncorrectable'. Synthetic columns ('smart_3') get only '#3', since their
    numbers are column indices, not SMART ids. Anything else is returned unchanged."""
    parts = column.split("_")
    if len(parts) >= 2 and parts[0] == "smart" and parts[1].isdigit():
        n = int(parts[1])
        real = len(parts) == 3 and parts[2] in ("raw", "normalized")
        return f"#{n} {SMART_NAMES.get(n, '')}".strip() if real else f"#{n}"
    return column
