"""Check whether the healthy-pool undersampling explains the failed replication.

The paper samples 1,500 healthy drives (random under-sampling) and keeps every eligible failed drive.
This script rebuilds the same table with larger healthy pools and re-scores the same feature masks,
so the claim "you cannot replicate because your dataset is undersampled" can be tested directly.

    python experiments/run_undersampling_check.py
    python experiments/run_undersampling_check.py --healthy 1500 5000 20000 --out results/undersampling_check.json

For each healthy-pool size it writes one row: dataset size, failed share, paper fitness for four masks,
and Naive Bayes 3-fold x 10 metrics for the 24-attribute baseline and the paper's own 9-feature list.
Temporary parquet files are removed unless --keep is given.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from hddfs.data import load_dataset
from hddfs.evaluate import cross_validate
from hddfs.fitness import make_fitness

PAPER_GA = [3, 4, 7, 10, 12, 187, 189, 193, 194, 197, 198, 199]  # paper Table 1
PAPER_FINAL = [4, 7, 12, 189, 193, 194, 197, 198, 199]            # paper Table 2
N_SPLITS = 3
N_REPEATS = 10


def build(raw: str, n_healthy: int, seed: int) -> Path:
    out = Path("data/processed") / f"_undersampling_{n_healthy}.parquet"
    subprocess.run(
        [sys.executable, "scripts/build_dataset.py", "--raw", raw, "--n-healthy", str(n_healthy),
         "--seed", str(seed), "--out", str(out)],
        check=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw", help="folder with 2015/*.csv or the cached 2015_q1q3.parquet")
    ap.add_argument("--healthy", nargs="+", type=int, default=[1500, 5000, 20000],
                    help="healthy-drive pool sizes to compare (paper uses 1500)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/undersampling_check.json")
    ap.add_argument("--keep", action="store_true", help="keep the temporary parquet files")
    args = ap.parse_args()

    variants = []
    for n_healthy in args.healthy:
        path = build(args.raw, n_healthy, args.seed)
        try:
            ds = load_dataset(path)
            X, y, names = ds.X, ds.y, ds.feature_names
            def mask(ids):
                return np.array([int(n.split("_")[1]) in ids for n in names])
            masks = {
                "all24": np.ones(X.shape[1], dtype=bool),
                "paper12": mask(PAPER_GA),
                "paper9": mask(PAPER_FINAL),
                "paper_feature_187": mask([187]),
            }
            fit = make_fitness(X, y, standardize=True)
            metrics = {}
            for label, m in masks.items():
                r = cross_validate("nb", X, y, m, n_splits=N_SPLITS, seed=args.seed, n_repeats=N_REPEATS)
                metrics[label] = {
                    "n_features": int(m.sum()),
                    "fitness": float(fit(m)),
                    "accuracy": float(r["accuracy"]),
                    "fpr": float(r["fpr"]),
                    "fdr": float(r["fdr"]),
                }
            variant = {
                "n_healthy": n_healthy,
                "n": int(len(y)),
                "n_failed": int(y.sum()),
                "n_healthy_actual": int((y == 0).sum()),
                "failed_share": float(y.mean()),
                "masks": metrics,
            }
            variants.append(variant)
            m9 = metrics["paper9"]
            print(f"{n_healthy:>6} sehat | {len(y):>6} drive | gagal {y.mean():5.1%} | "
                  f"NB paper-9 acc {m9['accuracy']:.4f} FDR {m9['fdr']:.4f} | "
                  f"fitness #187 {metrics['paper_feature_187']['fitness']:.4f}")
        finally:
            if not args.keep:
                path.unlink(missing_ok=True)
                path.with_name(path.stem + ".meta.json").unlink(missing_ok=True)

    out = {
        "source": "Backblaze 2015-01-01..2015-09-30, one row per drive, 24 SMART raw attributes",
        "command": "python experiments/run_undersampling_check.py",
        "seed": args.seed,
        "n_splits": N_SPLITS,
        "n_repeats": N_REPEATS,
        "variants": variants,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
