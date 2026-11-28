"""Replication of the case study: GA -> tier 2 -> NB/SVM CV. Owner: Nafi (wires), others supply the pieces.

    python experiments/run_replication.py --synthetic
"""

from __future__ import annotations

import argparse

import numpy as np

from hddfs.data import load_dataset, make_synthetic_dataset
from hddfs.evaluate import cross_validate
from hddfs.fitness import make_fitness
from hddfs.optimizers import OPTIMIZERS
from hddfs.significance import prune_by_significance, significance_scores

SIG_THRESHOLD = 0.5  # TODO(Nazwar/Nafi): replace with the threshold the paper used


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true", help="use fake data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--optimizer", default="ga", choices=sorted(OPTIMIZERS))
    args = ap.parse_args()

    ds = make_synthetic_dataset(seed=args.seed) if args.synthetic else load_dataset()
    n_features = ds.X.shape[1]

    fitness = make_fitness(ds.X, ds.y)
    opt = OPTIMIZERS[args.optimizer]()
    res = opt.optimize(fitness, n_features, seed=args.seed)

    scores = significance_scores(ds.X, ds.y, res.best_mask)
    final_mask = prune_by_significance(res.best_mask, scores, SIG_THRESHOLD)

    masks = {
        f"all ({n_features})": np.ones(n_features, dtype=bool),
        f"{args.optimizer} ({int(res.best_mask.sum())})": res.best_mask,
        f"{args.optimizer}+tier2 ({int(final_mask.sum())})": final_mask,
    }
    print(f"{'features':<20}{'model':<6}{'accuracy':>10}{'FPR':>8}{'FDR':>8}")
    for label, mask in masks.items():
        for model in ("nb", "svm"):
            r = cross_validate(model, ds.X, ds.y, mask, n_splits=3, seed=args.seed)
            print(f"{label:<20}{model:<6}{r['accuracy']:>10.4f}{r['fpr']:>8.4f}{r['fdr']:>8.4f}")


if __name__ == "__main__":
    main()
