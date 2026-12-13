"""Test Random-Forest-based wrapper fitness (`make_rf_wrapper_fitness`) with GA, GWO, and PSO.

    python experiments/run_rf_wrapper.py --synthetic --n-seeds 2 --n-agents 10 --n-iters 5 --jobs 1
    python experiments/run_rf_wrapper.py
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from hddfs.data import load_dataset, make_synthetic_dataset
from hddfs.evaluate import cross_validate, rates, silhouette_index
from hddfs.fitness import make_rf_wrapper_fitness
from hddfs.models import MODEL_NAMES, make_model
from hddfs.optimizers import OPTIMIZERS

_STATE: dict = {}
GA_CONFIG_NAME = "pairwise_scattered_p3"
GA_PARAMS = {"replacement": "pairwise", "crossover_type": "scattered", "patience": 3}


def _init(synthetic: bool, data: str | None, n_estimators: int, max_depth: int) -> None:
    threadpool_limits(1)
    ds = make_synthetic_dataset(seed=0) if synthetic else load_dataset(data or "data/processed/drives.parquet")
    sel, test = train_test_split(np.arange(len(ds.y)), test_size=1 / 3, stratify=ds.y, random_state=0)
    Xs, ys = ds.X[sel], ds.y[sel]
    _STATE.update(
        ds=ds, Xs=Xs, ys=ys, Xt=ds.X[test], yt=ds.y[test],
        fitness=make_rf_wrapper_fitness(Xs, ys, n_estimators=n_estimators, max_depth=max_depth, seed=0),
    )


def _holdout_scores(mask: np.ndarray) -> dict:
    s = _STATE
    out = {}
    for model in MODEL_NAMES:
        pred = make_model(model).fit(s["Xs"][:, mask], s["ys"]).predict(s["Xt"][:, mask])
        out[model] = {k: float(v) for k, v in rates(s["yt"], pred).items()}
    out["silhouette"] = silhouette_index(s["Xt"], s["yt"], mask)
    return out


def _run_one(job: tuple[str, int, int, int]) -> dict:
    name, seed, n_agents, n_iters = job
    s = _STATE
    params = GA_PARAMS if name == "ga" else {}
    res = OPTIMIZERS[name](n_agents=n_agents, n_iters=n_iters, **params).optimize(
        s["fitness"], s["Xs"].shape[1], seed=seed
    )
    return {
        "optimizer": name,
        "seed": seed,
        "best_fitness": res.best_fitness,
        "n_selected": int(res.best_mask.sum()),
        "n_evals": res.n_evals,
        "wall_time_s": res.wall_time_s,
        "mask": res.best_mask.astype(int).tolist(),
        "test": _holdout_scores(res.best_mask),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--data", default=None)
    ap.add_argument("--optimizers", nargs="+", default=["ga"], choices=sorted(OPTIMIZERS))
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--n-agents", type=int, default=100)
    ap.add_argument("--n-iters", type=int, default=80)
    ap.add_argument("--n-estimators", type=int, default=30)
    ap.add_argument("--max-depth", type=int, default=8)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    _init(args.synthetic, args.data, args.n_estimators, args.max_depth)
    ds = _STATE["ds"]
    names = ds.feature_names
    all_mask = np.ones(len(names), dtype=bool)
    base_ho = _holdout_scores(all_mask)
    base_cv = cross_validate("rf", ds.X, ds.y, all_mask, n_splits=3, seed=0, n_repeats=10)

    jobs = [(o, s, args.n_agents, args.n_iters) for o in args.optimizers for s in range(args.n_seeds)]
    print(f"RF wrapper ({args.n_estimators} trees, depth={args.max_depth}); "
          f"GA config={GA_CONFIG_NAME}: "
          f"{len(jobs)} runs ({len(args.optimizers)} opts x {args.n_seeds} seeds), {args.n_agents}x{args.n_iters}")
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs, initializer=_init,
                                 initargs=(args.synthetic, args.data, args.n_estimators, args.max_depth)) as pool:
            runs = list(pool.map(_run_one, jobs))
    else:
        runs = [_run_one(j) for j in jobs]
    print(f"done in {time.perf_counter() - t0:.1f}s")

    print(f"\nBaseline all {len(names)} features:")
    print(f"  Held-out (687): RF acc={base_ho['rf']['accuracy']:.4f} fpr={base_ho['rf']['fpr']:.4f} "
          f"fdr={base_ho['rf']['fdr']:.4f} | NB acc={base_ho['nb']['accuracy']:.4f}")
    print(f"  3-fold CV x 10: RF acc={base_cv['accuracy']:.4f} fpr={base_cv['fpr']:.4f} fdr={base_cv['fdr']:.4f}")

    summary = {}
    for name in args.optimizers:
        rs = [r for r in runs if r["optimizer"] == name]
        best = min(rs, key=lambda r: (r["best_fitness"], r["seed"]))
        summary[name] = {
            "n_selected_mean": float(np.mean([r["n_selected"] for r in rs])),
            "fitness_mean": float(np.mean([r["best_fitness"] for r in rs])),
            "rf_heldout_mean": {
                k: float(np.mean([r["test"]["rf"][k] for r in rs])) for k in ("accuracy", "fpr", "fdr")
            },
            "nb_heldout_mean": {
                k: float(np.mean([r["test"]["nb"][k] for r in rs])) for k in ("accuracy", "fpr", "fdr")
            },
            "best_run": {
                "seed": best["seed"],
                "fitness": best["best_fitness"],
                "n_selected": best["n_selected"],
                "features": [names[j] for j in np.flatnonzero(best["mask"])],
                "heldout": best["test"],
            },
        }
        s = summary[name]
        br = s["best_run"]
        print(f"\n{name.upper()} (mean k={s['n_selected_mean']:.1f}, fit={s['fitness_mean']:.4f}):")
        print(f"  Held-out mean : RF acc={s['rf_heldout_mean']['accuracy']:.4f} fpr={s['rf_heldout_mean']['fpr']:.4f} "
              f"fdr={s['rf_heldout_mean']['fdr']:.4f} | NB acc={s['nb_heldout_mean']['accuracy']:.4f}")
        print(f"  Best mask (k={br['n_selected']}, seed={br['seed']}): {br['features']}")
        print(f"    Held-out RF : acc={br['heldout']['rf']['accuracy']:.4f} fpr={br['heldout']['rf']['fpr']:.4f} "
              f"fdr={br['heldout']['rf']['fdr']:.4f}")

    out_path = Path(args.out) if args.out else Path("results") / (
        "rf_wrapper_pairwise_scattered_p3_synthetic.json"
        if args.synthetic else "rf_wrapper_pairwise_scattered_p3.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "config": {"synthetic": args.synthetic, "n_seeds": args.n_seeds, "n_agents": args.n_agents,
                   "n_iters": args.n_iters, "ga_config": GA_CONFIG_NAME, "ga_params": GA_PARAMS,
                   "n_estimators": args.n_estimators, "max_depth": args.max_depth},
        "baseline": {"heldout": base_ho, "rf_cv_3x10": base_cv},
        "summary": summary,
        "runs": runs,
    }, indent=1))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
