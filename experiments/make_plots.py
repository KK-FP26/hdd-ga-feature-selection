"""Plots for the extension, drawn from results/extension.json (no re-running needed).

    python experiments/make_plots.py results/extension.json

Writes into the same folder:
  convergence.png          mean best-so-far fitness per iteration (band = 25th-75th percentile over seeds)
  comparison.png           every seed as a dot: final fitness, #features, test-set FDR and FPR (line = median)
  selection_frequency.png  how often each optimizer kept each SMART attribute (share of seeds)
  timing.png               prediction time per drive: all features vs each optimizer's best mask

Colors are fixed per optimizer in every chart (GA blue, PSO orange, GWO aqua, random search gray), and every series is
also named in text, so color is never the only cue.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from hddfs.data import pretty_name  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"ga": "#257de0", "pso": "#f47230", "gwo": "#00b894", "random": "#9c9c9c"}
LABELS = {"ga": "GA", "pso": "PSO", "gwo": "GWO", "random": "Random search"}
TICKS = {**LABELS, "random": "Random\nsearch"}  # two lines where columns are narrow
FIT_TITLES = {
    "paper": "Paper fitness: compactness / separability",
    "classifier": "Classifier fitness: 0.99 x NB balanced error + 0.01 x size",
}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f7fbff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)


def _style() -> None:
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 200,
        "savefig.bbox": "tight", "figure.facecolor": "white",
    })


def _spread(targets: list[float], gap: float) -> list[float]:
    """Push label positions (axes fraction, sorted ascending) apart so neighbours are at least `gap` apart."""
    out = list(targets)
    for i in range(1, len(out)):
        out[i] = max(out[i], out[i - 1] + gap)
    shift = max(0.0, out[-1] - 1.0) if out else 0.0
    return [v - shift for v in out]


def _end_labels(ax, ends: dict[str, float]) -> None:
    """Direct labels at the right end of each line, de-collided, joined to the line by a short colored leader."""
    y0, y1 = ax.get_ylim()
    items = sorted(ends.items(), key=lambda kv: kv[1])
    true = [(v - y0) / (y1 - y0) for _, v in items]
    placed = _spread(true, 0.075)
    for (name, _), t, p in zip(items, true, placed):
        ax.plot([1.012, 1.035], [t, p], transform=ax.transAxes, color="#b3b3b3", lw=0.8, clip_on=False)
        ax.plot([1.04], [p], transform=ax.transAxes, marker="o", ms=5, color=COLORS[name], clip_on=False)
        ax.text(1.055, p, LABELS[name], transform=ax.transAxes, va="center", color=INK, fontsize=9)


def _kinds(res: dict) -> list[str]:
    return [k for k in FIT_TITLES if res["summary"].get(k)]


def plot_convergence(res: dict, path: Path) -> Path:
    kinds = _kinds(res)
    fig, axes = plt.subplots(1, len(kinds), figsize=(6.2 * len(kinds), 4.2), squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        ends = {}
        for name, s in res["summary"][kind].items():
            it = np.arange(1, len(s["mean_history"]) + 1)
            ax.fill_between(it, s["q25_history"], s["q75_history"], color=COLORS[name], alpha=0.12, lw=0)
            ax.plot(it, s["mean_history"], color=COLORS[name], lw=1.75, label=LABELS[name])
            ends[name] = s["mean_history"][-1]
        ax.set_xlim(1, it[-1])
        ax.set_title(FIT_TITLES[kind])
        ax.set_xlabel("iteration (100 evaluations each)")
        ax.set_ylabel("best fitness so far (lower is better)")
        _end_labels(ax, ends)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.06))
    fig.text(0.0, -0.04, f"Line: mean over {res['config']['n_seeds']} seeds. Band: 25th-75th percentile.",
             color=INK2, fontsize=9)
    fig.tight_layout(w_pad=6)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_comparison(res: dict, path: Path) -> Path:
    kinds = _kinds(res)
    metrics = [
        ("best_fitness", "final fitness (lower is better)", lambda r: r["best_fitness"]),
        ("n_selected", "features selected", lambda r: r["n_selected"]),
        ("fdr", "test FDR, Naive Bayes (higher is better)", lambda r: r["test"]["nb"]["fdr"]),
        ("fpr", "test FPR, Naive Bayes (lower is better)", lambda r: r["test"]["nb"]["fpr"]),
        ("rf_fdr", "test FDR, Random Forest (higher is better)", lambda r: r["test"]["rf"]["fdr"]),
        ("silhouette", "test silhouette (higher is better)", lambda r: r["test"]["silhouette"]),
    ]
    fig, axes = plt.subplots(len(kinds), len(metrics), figsize=(18, 3.6 * len(kinds)), squeeze=False)
    rng = np.random.default_rng(0)
    for row, kind in zip(axes, kinds):
        names = list(res["summary"][kind])
        for ax, (_, ylabel, get) in zip(row, metrics):
            for i, name in enumerate(names):
                vals = np.array([get(r) for r in res["runs"] if r["fitness"] == kind and r["optimizer"] == name])
                x = i + rng.uniform(-0.2, 0.2, size=len(vals))
                ax.scatter(x, vals, s=22, color=COLORS[name], edgecolor="white", linewidth=0.6, zorder=3)
                ax.plot([i - 0.3, i + 0.3], [np.median(vals)] * 2, color=INK, lw=1.5, zorder=4)
            ax.set_xticks(range(len(names)), [TICKS[n] for n in names])
            ax.set_xlim(-0.6, len(names) - 0.4)
            ax.grid(axis="x", visible=False)
            ax.set_ylabel(ylabel, fontsize=9)
        row[0].set_title(FIT_TITLES[kind], loc="left", x=0.0)
    base = res["baseline_all_features_test"]["nb"]
    fig.text(0.0, -0.02, f"Each dot is one seed; black line = median. Test set = {res['config']['n_test']} drives no "
             f"optimizer saw. All {res['config']['n_features']} features, Naive Bayes: FDR {base['fdr']:.2f}, "
             f"FPR {base['fpr']:.2f}. Silhouette is mask-level (z-scored selected columns, Euclidean); "
             f"higher = tighter and better separated.", color=INK2, fontsize=9)
    fig.tight_layout(h_pad=3)
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_selection_frequency(res: dict, path: Path) -> Path:
    kinds = _kinds(res)
    features = res["config"]["features"]
    fig, axes = plt.subplots(1, len(kinds), figsize=(4.2 * len(kinds) + 2.5, 0.3 * len(features) + 1.6),
                             squeeze=False, sharey=True)
    for ax, kind in zip(axes[0], kinds):
        names = list(res["summary"][kind])
        M = np.array([[res["summary"][kind][n]["selection_frequency"][f] for n in names] for f in features])
        ax.pcolormesh(M, cmap=BLUES, vmin=0, vmax=1, edgecolors="white", linewidth=1.5)
        ax.set_xlim(0, len(names))
        ax.set_ylim(len(features), 0)
        for (i, j), v in np.ndenumerate(M):
            if v > 0:
                ax.text(j + 0.5, i + 0.5, f"{v:.0%}", ha="center", va="center", fontsize=8, color="white" if v > 0.55 else INK)
        ax.set_xticks(np.arange(len(names)) + 0.5, [TICKS[n] for n in names])
        ax.xaxis.tick_top()
        ax.set_yticks(np.arange(len(features)) + 0.5, [pretty_name(f) for f in features])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(FIT_TITLES[kind].split(":")[0], pad=30)
    note = f"Share of the {res['config']['n_seeds']} seeds whose best mask kept the attribute."
    if not res["config"]["synthetic"]:
        note += " #190 = #194 and #197 = #198 in this data (identical columns); #3 and #10 are always 0."
    fig.text(0.0, -0.01, note, color=INK2, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_timing(res: dict, path: Path) -> Path:
    timing = res["timing"]
    rows = [("all", f"All {res['config']['n_features']} features", INK2)]
    for kind in _kinds(res):
        rows.append((None, "", None))
        for name in res["summary"][kind]:
            key = f"{kind}/{name}"
            rows.append((key, f"{LABELS[name]}, {kind} fitness ({timing[key]['nb']['n_features']})", COLORS[name]))
    fig, axes = plt.subplots(1, 3, figsize=(16, 0.34 * len(rows) + 1.4), sharey=True)
    for ax, model, title in zip(axes, ("nb", "svm", "rf"), ("Naive Bayes", "SVM", "Random Forest")):
        ys = np.arange(len(rows))[::-1]
        for y, (key, _, color) in zip(ys, rows):
            if key is None:
                continue
            v = timing[key][model]["us_per_sample"]
            ax.barh(y, v, height=0.7, color=color)
            ax.text(v, y, f"  {v:.2f}" if v < 10 else f"  {v:.1f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(ys, [r[1] for r in rows])
        ax.set_title(title)
        ax.set_xlabel("prediction time per drive (microseconds)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
        ax.margins(x=0.15)
    fig.text(0.0, -0.02, "Model fit once on all drives; median of 30 predict() calls over all drives, single thread, "
             "after a warm-up call. Number in brackets = features in that optimizer's best mask.", color=INK2, fontsize=9)
    fig.tight_layout(w_pad=3)
    fig.savefig(path)
    plt.close(fig)
    return path


def make_all(json_path: str | Path, outdir: str | Path | None = None) -> list[Path]:
    """Draw every plot from an extension JSON; returns the written paths."""
    _style()
    json_path = Path(json_path)
    res = json.loads(json_path.read_text())
    outdir = Path(outdir) if outdir else json_path.parent
    tag = res["config"].get("tag") or ("synthetic" if res["config"]["synthetic"] else "real")
    suffix = "" if tag == "real" else f"_{tag}"
    return [
        plot_convergence(res, outdir / f"convergence{suffix}.png"),
        plot_comparison(res, outdir / f"comparison{suffix}.png"),
        plot_selection_frequency(res, outdir / f"selection_frequency{suffix}.png"),
        plot_timing(res, outdir / f"timing{suffix}.png"),
    ]


if __name__ == "__main__":
    for p in make_all(sys.argv[1] if len(sys.argv) > 1 else "results/extension.json"):
        print(f"wrote {p}")
