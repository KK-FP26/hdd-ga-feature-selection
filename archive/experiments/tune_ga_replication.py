"""Sweep GA tuning options on the paper's fitness function to test convergence near ~12 features.

    python experiments/tune_ga_replication.py --synthetic --n-seeds 3
    python experiments/tune_ga_replication.py
    python experiments/tune_ga_replication.py --raw-fitness
    python experiments/tune_ga_replication.py --data data/processed/drives_42.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from hddfs.data import load_dataset, make_synthetic_dataset
from hddfs.evaluate import cross_validate
from hddfs.fitness import make_fitness
from hddfs.optimizers.ga import GeneticAlgorithm
from hddfs.significance import prune_by_significance, significance_scores

_STATE: dict = {}


def build_configs(n_features: int) -> list[dict]:
    """Curated GA parameter grid covering early stopping, selection, replacement, crossover, and mutation."""
    inv_d = 1.0 / n_features
    configs: list[tuple[str, dict]] = [
        ("baseline", {}),
        ("patience_1", {"patience": 1}),
        ("patience_2", {"patience": 2}),
        ("patience_3", {"patience": 3}),
        ("patience_5", {"patience": 5}),
        ("patience_2_tol1e-2", {"patience": 2, "tol": 1e-2}),
        ("patience_3_tol1e-2", {"patience": 3, "tol": 1e-2}),
        ("patience_3_tol1e-3", {"patience": 3, "tol": 1e-3}),
        ("pairwise_uniform_p3", {"replacement": "pairwise", "patience": 3}),
        ("pairwise_uniform_full", {"replacement": "pairwise"}),
        ("pairwise_lowmut_p3", {"replacement": "pairwise", "mutation_rate": 0.005, "patience": 3}),
        ("pairwise_nomut_p3", {"replacement": "pairwise", "mutation_rate": 0.0, "patience": 3}),
        ("pairwise_onept_p3", {"replacement": "pairwise", "crossover_type": "one_point", "patience": 3}),
        ("pairwise_scattered_p3", {"replacement": "pairwise", "crossover_type": "scattered", "patience": 3}),
        ("roulette_mu_full", {"selection": "roulette"}),
        ("roulette_mu_p3", {"selection": "roulette", "patience": 3}),
        ("roulette_pairwise_p3", {"selection": "roulette", "replacement": "pairwise", "patience": 3}),
        ("roulette_scattered_lowmut", {
            "selection": "roulette", "crossover_type": "scattered", "mutation_rate": 0.01, "patience": 5,
        }),
        ("tournament_mu_full", {"selection": "tournament", "tournament_k": 3}),
        ("tournament_k5_lowmut_p3", {
            "selection": "tournament", "tournament_k": 5, "mutation_rate": 0.005, "patience": 3,
        }),
        ("tournament_pairwise_p3", {"selection": "tournament", "replacement": "pairwise", "patience": 3}),
        ("rank_pairwise_p3", {"selection": "rank", "replacement": "pairwise", "patience": 3}),
        ("generational_tourn_p5", {"selection": "tournament", "replacement": "generational", "patience": 5}),
        ("generational_roulette_p5", {"selection": "roulette", "replacement": "generational", "patience": 5}),
        ("generational_lowmut_p5", {
            "selection": "tournament", "replacement": "generational", "mutation_rate": 0.005, "patience": 5,
        }),
        ("lowcr_0.5_lowmut_p3", {"crossover_rate": 0.5, "mutation_rate": 0.005, "patience": 3}),
        ("lowcr_0.4_nomut_p3", {"crossover_rate": 0.4, "mutation_rate": 0.0, "patience": 3}),
        ("init0.3_pairwise_p3", {"init_prob": 0.3, "replacement": "pairwise", "patience": 3}),
        ("init0.3_lowmut_p3", {"init_prob": 0.3, "mutation_rate": 0.005, "patience": 3}),
        ("default_mut_lowcr", {"crossover_rate": 0.5, "mutation_rate": inv_d, "patience": 2, "tol": 1e-2}),
    ]
    return [{"name": name, "params": params} for name, params in configs]


def _init(synthetic: bool, data: str | None, standardize: bool) -> None:
    threadpool_limits(1)
    ds = make_synthetic_dataset(seed=0) if synthetic else load_dataset(data or "data/processed/drives.parquet")
    _STATE.update(ds=ds, fitness=make_fitness(ds.X, ds.y, standardize=standardize))


def _run_one(job: tuple[str, dict, int]) -> dict:
    name, params, seed = job
    ds = _STATE["ds"]
    res = GeneticAlgorithm(**params).optimize(_STATE["fitness"], ds.X.shape[1], seed=seed)
    return {
        "name": name,
        "seed": seed,
        "best_fitness": res.best_fitness,
        "n_selected": int(res.best_mask.sum()),
        "n_evals": res.n_evals,
        "mask": res.best_mask.astype(int).tolist(),
    }


def _eval_mask(X: np.ndarray, y: np.ndarray, mask: np.ndarray, n_repeats: int) -> dict:
    scores = significance_scores(X, y, mask)
    out = {
        "ga_only": {
            m: cross_validate(m, X, y, mask, n_splits=3, seed=0, n_repeats=n_repeats)
            for m in ("nb", "svm")
        }
    }
    for thr in (0.15, 0.25, 0.5):
        pruned = prune_by_significance(mask, scores, thr)
        out[f"tier2_thr_{thr}"] = {
            "n_features": int(pruned.sum()),
            "nb": cross_validate("nb", X, y, pruned, n_splits=3, seed=0, n_repeats=n_repeats),
            "svm": cross_validate("svm", X, y, pruned, n_splits=3, seed=0, n_repeats=n_repeats),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--data", default=None)
    ap.add_argument("--raw-fitness", action="store_true")
    ap.add_argument("--n-seeds", type=int, default=10)
    ap.add_argument("--cv-repeats", type=int, default=10)
    ap.add_argument("--target-features", type=int, default=12)
    ap.add_argument("--top-eval", type=int, default=6, help="evaluate downstream NB/SVM on top-N closest configs")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    std = not args.raw_fitness
    t0 = time.perf_counter()
    _init(args.synthetic, args.data, std)
    ds = _STATE["ds"]
    names = ds.feature_names
    configs = build_configs(len(names))
    jobs = [(cfg["name"], cfg["params"], seed) for cfg in configs for seed in range(args.n_seeds)]

    print(f"data: {len(ds.y)} drives ({int(ds.y.sum())} failed), {len(names)} features, standardize={std}")
    print(f"running {len(configs)} GA configs x {args.n_seeds} seeds = {len(jobs)} runs on {args.jobs} processes")
    if args.jobs > 1:
        with ProcessPoolExecutor(args.jobs, initializer=_init, initargs=(args.synthetic, args.data, std)) as pool:
            runs = list(pool.map(_run_one, jobs))
    else:
        runs = [_run_one(j) for j in jobs]
    print(f"sweep done in {time.perf_counter() - t0:.1f}s")

    summaries = []
    for cfg in configs:
        rs = [r for r in runs if r["name"] == cfg["name"]]
        n_sel = np.array([r["n_selected"] for r in rs], dtype=float)
        fits = np.array([r["best_fitness"] for r in rs], dtype=float)
        evals = np.array([r["n_evals"] for r in rs], dtype=float)
        masks = np.array([r["mask"] for r in rs])
        rep = min(rs, key=lambda r: (abs(r["n_selected"] - args.target_features), r["best_fitness"], r["seed"]))
        summaries.append({
            "name": cfg["name"],
            "params": cfg["params"],
            "n_selected_mean": float(n_sel.mean()),
            "n_selected_std": float(n_sel.std()),
            "n_selected_min": int(n_sel.min()),
            "n_selected_max": int(n_sel.max()),
            "n_selected_per_seed": [int(x) for x in n_sel],
            "fitness_mean": float(fits.mean()),
            "fitness_std": float(fits.std()),
            "n_evals_mean": float(evals.mean()),
            "rep_seed": rep["seed"],
            "rep_n_selected": rep["n_selected"],
            "rep_features": [names[j] for j in np.flatnonzero(rep["mask"])],
            "rep_mask": rep["mask"],
            "selection_freq": {names[j]: round(float(masks[:, j].mean()), 3) for j in range(len(names)) if masks[:, j].mean() > 0},
        })

    summaries.sort(key=lambda s: (abs(s["n_selected_mean"] - args.target_features), s["fitness_mean"]))
    print(f"\n{'config':<28}{'n_sel mean+-std':>16}{'min..max':>10}{'fitness':>10}{'evals':>8}")
    for s in summaries:
        rng_str = f"{s['n_selected_min']}..{s['n_selected_max']}"
        print(f"{s['name']:<28}{s['n_selected_mean']:>8.2f} +- {s['n_selected_std']:<5.2f}{rng_str:>10}"
              f"{s['fitness_mean']:>10.4f}{s['n_evals_mean']:>8.0f}")

    # Evaluate downstream classifiers on top-N configs closest to target_features (plus baseline)
    to_eval = summaries[: args.top_eval]
    if not any(s["name"] == "baseline" for s in to_eval):
        to_eval.append(next(s for s in summaries if s["name"] == "baseline"))

    print(f"\nDownstream 3-fold CV x {args.cv_repeats} (representative seed closest to {args.target_features} features):")
    print(f"{'config':<28}{'stage':<15}{'k':>4}{'NB acc':>8}{'NB FPR':>8}{'NB FDR':>8}{'SVM acc':>9}")
    for s in to_eval:
        mask = np.array(s["rep_mask"], dtype=bool)
        ev = _eval_mask(ds.X, ds.y, mask, args.cv_repeats)
        s["downstream"] = ev
        g = ev["ga_only"]
        print(f"{s['name']:<28}{'GA only':<15}{s['rep_n_selected']:>4}"
              f"{g['nb']['accuracy']:>8.4f}{g['nb']['fpr']:>8.4f}{g['nb']['fdr']:>8.4f}{g['svm']['accuracy']:>9.4f}")
        for thr in (0.15, 0.25, 0.5):
            t = ev[f"tier2_thr_{thr}"]
            print(f"{'':<28}{f'tier2>={thr}':<15}{t['n_features']:>4}"
                  f"{t['nb']['accuracy']:>8.4f}{t['nb']['fpr']:>8.4f}{t['nb']['fdr']:>8.4f}{t['svm']['accuracy']:>9.4f}")

    out_path = Path(args.out) if args.out else Path("results") / (
        "tune_ga_synthetic.json" if args.synthetic else ("tune_ga_rawfit.json" if args.raw_fitness else "tune_ga.json")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for s in summaries:
        s.pop("rep_mask", None)
    out_path.write_text(json.dumps({
        "data": {"synthetic": args.synthetic, "path": args.data, "n": len(ds.y), "n_failed": int(ds.y.sum()),
                 "n_features": len(names), "features": names},
        "fitness_standardized": std,
        "n_seeds": args.n_seeds,
        "target_features": args.target_features,
        "summaries": summaries,
    }, indent=1))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
