"""Replication of the case study: GA -> tier 2 significance -> NB/SVM/RF, 3-fold CV x 10 repeats.

    python experiments/run_replication.py --synthetic
    python experiments/run_replication.py                    # real Backblaze table
    python experiments/run_replication.py --raw-fitness      # paper-literal fitness (no z-scoring)
    python experiments/run_replication.py --data data/processed/drives_1000.parquet

Prints two tables (accuracy, FPR, FDR, and test-fold silhouette):
  - paper-style: features chosen once on ALL data, then cross-validated (what the paper reports; optimistic)
  - leakage-free: GA + tier 2 re-run inside every training fold, test fold never seen by the selection
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hddfs.data import load_dataset, make_synthetic_dataset
from hddfs.evaluate import cross_validate
from hddfs.fitness import make_fitness
from hddfs.models import MODEL_NAMES
from hddfs.optimizers import OPTIMIZERS
from hddfs.significance import prune_by_significance, significance_scores

# The paper drops features whose score is "lower than a certain value" without giving the number.
# 0.5 = "the feature puts failed drives on the failed side more often than not" (our assumption).
SIG_THRESHOLD = 0.5
N_REPEATS = 10  # paper Table 3: 3 folds, 10 test iterations
PAPER_GA_IDS = [3, 4, 7, 10, 12, 187, 189, 193, 194, 197, 198, 199]  # paper Table 1
PAPER_FINAL_IDS = [4, 7, 12, 189, 193, 194, 197, 198, 199]          # paper Table 2


def select(X, y, optimizer: str, seed: int, standardize: bool):
    """Tier 1 (optimizer on the fitness) then tier 2 (significance prune). Returns (tier1_mask, final_mask, scores)."""
    res = OPTIMIZERS[optimizer]().optimize(make_fitness(X, y, standardize), X.shape[1], seed=seed)
    scores = significance_scores(X, y, res.best_mask)
    return res.best_mask, prune_by_significance(res.best_mask, scores, SIG_THRESHOLD), scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="use fake data")
    ap.add_argument("--data", default=None, help="processed parquet path (default: data/processed/drives.parquet)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--optimizer", default="ga", choices=sorted(OPTIMIZERS))
    ap.add_argument("--raw-fitness", action="store_true", help="no z-scoring inside the fitness (paper-literal)")
    ap.add_argument("--no-leakage-free", action="store_true", help="skip the slower leakage-free table")
    args = ap.parse_args()
    std = not args.raw_fitness

    ds = make_synthetic_dataset(seed=args.seed) if args.synthetic else load_dataset(args.data or "data/processed/drives.parquet")
    X, y, names = ds.X, ds.y, ds.feature_names
    n = X.shape[1]
    print(f"data: {len(y)} drives ({int(y.sum())} failed, {int((y == 0).sum())} healthy), {n} features")

    tier1, final, scores = select(X, y, args.optimizer, args.seed, std)
    print(f"\n{args.optimizer} selected {int(tier1.sum())}: significance scores")
    for j in np.flatnonzero(tier1):
        print(f"  {names[j]:<28} {scores[j]:.3f}  {'keep' if final[j] else 'DROP'}")

    masks = {
        f"all ({n})": np.ones(n, dtype=bool),
        f"{args.optimizer} ({int(tier1.sum())})": tier1,
        f"{args.optimizer}+tier2 ({int(final.sum())})": final,
    }
    if not args.synthetic:  # the paper's own lists, applied to our data
        for label, ids in (("paper GA", PAPER_GA_IDS), ("paper final", PAPER_FINAL_IDS)):
            m = np.array([int(n.split("_")[1]) in ids for n in names])
            masks[f"{label} ({int(m.sum())})"] = m
    rows = []
    header = f"{'features':<20}{'model':<6}{'accuracy':>10}{'FPR':>8}{'FDR':>8}{'silhouette':>11}"
    print(f"\npaper-style (selection on all data), 3-fold x {N_REPEATS}\n{header}")
    for label, mask in masks.items():
        for model in MODEL_NAMES:
            r = cross_validate(model, X, y, mask, n_splits=3, seed=args.seed, n_repeats=N_REPEATS)
            rows.append({"protocol": "paper", "features": label, "model": model, **r})
            print(f"{label:<20}{model:<6}{r['accuracy']:>10.4f}{r['fpr']:>8.4f}{r['fdr']:>8.4f}{r['silhouette']:>11.4f}")

    if not args.no_leakage_free:
        print(f"\nleakage-free (selection inside each training fold), 3-fold x 1\n{header}")
        selectors = {
            args.optimizer: lambda Xt, yt: select(Xt, yt, args.optimizer, args.seed, std)[0],
            f"{args.optimizer}+tier2": lambda Xt, yt: select(Xt, yt, args.optimizer, args.seed, std)[1],
        }
        for label, fn in selectors.items():
            for model in MODEL_NAMES:
                r = cross_validate(model, X, y, None, n_splits=3, seed=args.seed, select_inside_folds=fn)
                rows.append({"protocol": "leakage_free", "features": label, "model": model, **r})
                lab = f"{label} (~{r['n_features']:.1f})"
                print(f"{lab:<20}{model:<6}{r['accuracy']:>10.4f}{r['fpr']:>8.4f}{r['fdr']:>8.4f}{r['silhouette']:>11.4f}")

    out = {
        "data": {"synthetic": args.synthetic, "path": args.data, "meta": ds.meta, "n": len(y), "n_failed": int(y.sum())},
        "optimizer": args.optimizer, "seed": args.seed, "fitness_standardized": std, "sig_threshold": SIG_THRESHOLD,
        "tier1": [names[j] for j in np.flatnonzero(tier1)],
        "final": [names[j] for j in np.flatnonzero(final)],
        "scores": {names[j]: float(scores[j]) for j in np.flatnonzero(tier1)},
        "rows": rows,
    }
    Path("results").mkdir(exist_ok=True)
    if args.synthetic:
        data_tag = "synthetic"
    elif not args.data or Path(args.data).name == "drives.parquet":
        data_tag = "real"
    else:
        data_tag = Path(args.data).stem
    tag = data_tag + ("_rawfit" if args.raw_fitness else "")
    out["data"]["tag"] = data_tag
    Path(f"results/replication_{args.optimizer}_{tag}.json").write_text(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
