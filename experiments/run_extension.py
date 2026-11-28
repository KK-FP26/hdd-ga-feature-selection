"""Extension: every optimizer x 30 seeds, convergence + comparison + timing. Owner: Ray.

    python experiments/run_extension.py --synthetic

Writes results/extension.json and plots into results/.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from hddfs.data import load_dataset, make_synthetic_dataset
from hddfs.fitness import make_fitness
from hddfs.optimizers import OPTIMIZERS

N_SEEDS = 30


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--optimizers", nargs="+", default=sorted(OPTIMIZERS))
    ap.add_argument("--n-seeds", type=int, default=N_SEEDS)
    args = ap.parse_args()

    ds = make_synthetic_dataset() if args.synthetic else load_dataset()
    n_features = ds.X.shape[1]
    fitness = make_fitness(ds.X, ds.y)

    out: dict = {}
    for name in args.optimizers:
        runs = []
        for seed in range(args.n_seeds):
            res = OPTIMIZERS[name]().optimize(fitness, n_features, seed=seed)
            runs.append(
                {
                    "seed": seed,
                    "best_fitness": res.best_fitness,
                    "n_selected": int(res.best_mask.sum()),
                    "history": res.history,
                    "wall_time_s": res.wall_time_s,
                    "mask": res.best_mask.astype(int).tolist(),
                }
            )
        fits = np.array([r["best_fitness"] for r in runs])
        out[name] = {"runs": runs, "fitness_mean": float(fits.mean()), "fitness_std": float(fits.std())}
        print(f"{name:<8} fitness {fits.mean():.4f} +- {fits.std():.4f}")

    Path("results").mkdir(exist_ok=True)
    Path("results/extension.json").write_text(json.dumps(out))
    # TODO(Ray): convergence plot (mean history per optimizer), comparison boxplot, and
    # timing via hddfs.timing.measure_inference (all features vs each optimizer's mask).


if __name__ == "__main__":
    main()
