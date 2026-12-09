"""Extension: GA vs PSO vs GWO vs random search, 30 seeds each, on two fitness functions.

    python experiments/run_extension.py --synthetic     # fake data, quick
    python experiments/run_extension.py                 # real data (a few minutes on 4 cores)
    python experiments/run_extension.py --data data/processed/drives_1000.parquet

Protocol
  - One fixed stratified split (seed 0): 2/3 "selection" drives, 1/3 "test" drives. No optimizer ever sees a test drive.
  - Fitness "paper":      compactness / separability (fitness.make_fitness), the case-study paper's formula.
  - Fitness "classifier": 0.99 x balanced Naive Bayes error (inner 3-fold CV) + 0.01 x share of features kept
                          (fitness.make_wrapper_fitness, the form used by Emary et al. 2016).
  - Every optimizer x seeds 0..29, same budget: 100 agents x 80 iterations = 8,000 fitness evaluations.
  - Each run's mask: Naive Bayes, SVM and Random Forest trained on the selection drives, scored on the test
    drives, plus the silhouette index of the selected columns.
  - Mann-Whitney U test of each optimizer's 30 final fitness values against the GA's (two-sided).
  - Timing: the best mask of each optimizer (per fitness) vs all features (timing.measure_inference, all drives).
Writes results/extension.json (+ the plots, via experiments/make_plots.py).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from hddfs.data import load_dataset, make_synthetic_dataset
from hddfs.evaluate import rates, silhouette_index
from hddfs.fitness import make_fitness, make_wrapper_fitness
from hddfs.models import MODEL_NAMES, make_model
from hddfs.optimizers import OPTIMIZERS
from hddfs.timing import measure_inference

N_SEEDS = 30
SPLIT_SEED = 0
FITNESSES = ("paper", "classifier")
_STATE: dict = {}  # per-process data, filled by _init


def _init(synthetic: bool, data: str | None = None) -> None:
    """Load the data, make the split and both fitness functions (once per worker process)."""
    threadpool_limits(1)  # one BLAS/OpenMP thread per process; parallelism comes from the process pool
    ds = make_synthetic_dataset() if synthetic else load_dataset(data or "data/processed/drives.parquet")
    sel, test = train_test_split(np.arange(len(ds.y)), test_size=1 / 3, stratify=ds.y, random_state=SPLIT_SEED)
    Xs, ys = ds.X[sel], ds.y[sel]
    _STATE.update(
        ds=ds, Xs=Xs, ys=ys, Xt=ds.X[test], yt=ds.y[test],
        fitness={"paper": make_fitness(Xs, ys), "classifier": make_wrapper_fitness(Xs, ys)},
    )


def holdout_scores(mask: np.ndarray) -> dict:
    """Train every model on the selection drives with `mask`, score on the test drives, and add silhouette."""
    s = _STATE
    out = {}
    for model in MODEL_NAMES:
        pred = make_model(model).fit(s["Xs"][:, mask], s["ys"]).predict(s["Xt"][:, mask])
        out[model] = {k: float(v) for k, v in rates(s["yt"], pred).items()}
    out["silhouette"] = silhouette_index(s["Xt"], s["yt"], mask)
    return out


def _run(job: tuple[str, str, int, int]) -> dict:
    kind, name, seed, n_iters = job
    s = _STATE
    res = OPTIMIZERS[name](n_iters=n_iters).optimize(s["fitness"][kind], s["Xs"].shape[1], seed=seed)
    reached = next(i for i, h in enumerate(res.history) if h == res.best_fitness)
    return {
        "fitness": kind, "optimizer": name, "seed": seed,
        "best_fitness": res.best_fitness, "n_selected": int(res.best_mask.sum()),
        "reached_at_iter": reached, "n_evals": res.n_evals, "wall_time_s": res.wall_time_s,
        "history": res.history, "mask": res.best_mask.astype(int).tolist(),
        "test": holdout_scores(res.best_mask),
    }


def _mean_std(values) -> dict:
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std()), "min": float(a.min()), "max": float(a.max())}


def summarize(runs: list[dict], names: list[str], optimizers: list[str]) -> dict:
    """Per fitness and optimizer: fitness, size, speed, test metrics, selection frequency, best mask, U-test vs GA."""
    out: dict = {}
    for kind in FITNESSES:
        out[kind] = {}
        for name in optimizers:
            rs = sorted((r for r in runs if r["fitness"] == kind and r["optimizer"] == name), key=lambda r: r["seed"])
            if not rs:
                continue
            best = min(rs, key=lambda r: (r["best_fitness"], r["seed"]))
            masks = np.array([r["mask"] for r in rs])
            out[kind][name] = {
                "n_runs": len(rs),
                "fitness": _mean_std([r["best_fitness"] for r in rs]),
                "n_selected": _mean_std([r["n_selected"] for r in rs]),
                "reached_at_iter": _mean_std([r["reached_at_iter"] for r in rs]),
                "wall_time_s": _mean_std([r["wall_time_s"] for r in rs]),
                "test": {
                    **{
                        m: {k: _mean_std([r["test"][m][k] for r in rs]) for k in ("accuracy", "fpr", "fdr")}
                        for m in MODEL_NAMES
                    },
                    "silhouette": _mean_std([r["test"]["silhouette"] for r in rs]),
                },
                "mean_history": np.mean([r["history"] for r in rs], axis=0).tolist(),
                "q25_history": np.percentile([r["history"] for r in rs], 25, axis=0).tolist(),
                "q75_history": np.percentile([r["history"] for r in rs], 75, axis=0).tolist(),
                "selection_frequency": dict(zip(names, masks.mean(axis=0).round(4).tolist())),
                "best_run": {"seed": best["seed"], "fitness": best["best_fitness"],
                             "features": [names[j] for j in np.flatnonzero(best["mask"])]},
                "n_distinct_masks": len({tuple(m) for m in masks}),
            }
        if "ga" in out[kind]:
            ga = [r["best_fitness"] for r in runs if r["fitness"] == kind and r["optimizer"] == "ga"]
            for name, summ in out[kind].items():
                other = [r["best_fitness"] for r in runs if r["fitness"] == kind and r["optimizer"] == name]
                same = np.allclose(sorted(ga), sorted(other)) if len(ga) == len(other) else False
                summ["mannwhitney_p_vs_ga"] = 1.0 if name == "ga" or same else float(
                    mannwhitneyu(other, ga, alternative="two-sided").pvalue
                )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--data", default=None, help="processed parquet path (default: data/processed/drives.parquet)")
    ap.add_argument("--optimizers", nargs="+", default=["ga", "pso", "gwo", "random"], choices=sorted(OPTIMIZERS))
    ap.add_argument("--fitness", nargs="+", default=list(FITNESSES), choices=FITNESSES)
    ap.add_argument("--n-seeds", type=int, default=N_SEEDS)
    ap.add_argument("--n-iters", type=int, default=80, help="only lower this for quick smoke tests")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    jobs = [(k, o, s, args.n_iters) for k in args.fitness for o in args.optimizers for s in range(args.n_seeds)]
    print(f"{len(jobs)} runs ({len(args.fitness)} fitness x {len(args.optimizers)} optimizers x {args.n_seeds} seeds), "
          f"{args.jobs} processes")
    t0 = time.perf_counter()
    _init(args.synthetic, args.data)
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args.synthetic, args.data)) as pool:
            runs = list(pool.map(_run, jobs))
    else:
        runs = [_run(j) for j in jobs]
    print(f"optimizer runs done in {time.perf_counter() - t0:.0f}s")

    ds = _STATE["ds"]
    names = ds.feature_names
    summary = summarize(runs, names, args.optimizers)
    all_mask = np.ones(len(names), dtype=bool)

    timing = {"all": {m: measure_inference(m, ds.X, ds.y, all_mask) for m in MODEL_NAMES}}
    for kind, per_opt in summary.items():
        for name, summ in per_opt.items():
            mask = np.isin(names, summ["best_run"]["features"])
            timing[f"{kind}/{name}"] = {m: measure_inference(m, ds.X, ds.y, mask) for m in MODEL_NAMES}

    out = {
        "config": {
            "synthetic": args.synthetic, "n_seeds": args.n_seeds, "n_agents": 100, "n_iters": args.n_iters,
            "split_seed": SPLIT_SEED, "n_selection": len(_STATE["ys"]), "n_test": len(_STATE["yt"]),
            "n_features": len(names), "features": names, "jobs": args.jobs,
            "data": args.data, "data_meta": ds.meta,
        },
        "baseline_all_features_test": holdout_scores(all_mask),
        "summary": summary,
        "timing": timing,
        "runs": runs,
    }
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        tag = "synthetic"
    elif not args.data or Path(args.data).name == "drives.parquet":
        tag = "real"
    else:
        tag = Path(args.data).stem
    out["config"]["tag"] = tag
    path = outdir / (f"extension_{tag}.json" if tag != "real" else "extension.json")
    path.write_text(json.dumps(out))
    print(f"wrote {path}")

    base = out["baseline_all_features_test"]
    print(f"\nall {len(names)} features on test drives: "
          f"NB acc {base['nb']['accuracy']:.3f} FDR {base['nb']['fdr']:.3f} | "
          f"RF acc {base['rf']['accuracy']:.3f} FDR {base['rf']['fdr']:.3f} | "
          f"silhouette {base['silhouette']:.3f}")
    for kind, per_opt in summary.items():
        print(f"\nfitness = {kind}")
        print(f"{'optimizer':<9}{'fitness mean+-std':>22}{'#feat':>7}{'iter':>6}{'p vs GA':>9}"
              f"{'NB acc':>8}{'NB FDR':>8}{'RF acc':>8}{'RF FDR':>8}{'sil':>7}{'distinct':>9}")
        for name, s in per_opt.items():
            t, rf, sil = s["test"]["nb"], s["test"]["rf"], s["test"]["silhouette"]
            print(f"{name:<9}{s['fitness']['mean']:>13.4f} +- {s['fitness']['std']:.4f}{s['n_selected']['mean']:>7.1f}"
                  f"{s['reached_at_iter']['mean']:>6.1f}{s['mannwhitney_p_vs_ga']:>9.3f}{t['accuracy']['mean']:>8.3f}"
                  f"{t['fdr']['mean']:>8.3f}{rf['accuracy']['mean']:>8.3f}{rf['fdr']['mean']:>8.3f}"
                  f"{sil['mean']:>7.3f}{s['n_distinct_masks']:>9}")

    if not args.no_plots:
        sys.path.insert(0, str(Path(__file__).parent))
        from make_plots import make_all

        for p in make_all(path, outdir):
            print(f"wrote {p}")


if __name__ == "__main__":
    main()
