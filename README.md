# HDD Failure Prediction: GA Feature Selection (+ GWO / PSO extension)

Computational Intelligence final project, group 6.

We replicate a published method that uses a **Genetic Algorithm** to choose which hard-drive health readings
(**SMART attributes**) predict failure, on the same public **Backblaze** data the paper used. The replication is
the graded core. As an extension, we swap the GA for **Grey Wolf Optimizer (GWO)** and **Particle Swarm
Optimization (PSO)** on the exact same problem, to test whether the optimizer or the fitness function is what
actually matters.

> **TL;DR.** The paper's fitness function, implemented exactly, collapses to a single feature (#187 Reported
> Uncorrectable Errors) and cannot reproduce its 99% accuracy. Swapping in a classifier-based fitness makes every
> optimizer find ~7-feature subsets that beat using all 24 attributes on drives they never saw **with Naive Bayes, the
> model the fitness optimizes**. Random Forest is the strongest model overall with all 24 attributes; the selected
> subsets do not improve it. **The choice of fitness matters far more than the choice of optimizer.**

## Pipeline

```mermaid
flowchart LR
    csv["Backblaze daily CSVs<br/>Jan–Sep 2015"] --> build["build_dataset.py<br/>one row per drive"]
    build --> data["Dataset<br/>2,061 drives × 24 SMART features"]
    data --> select["Tier 1 · optimizer<br/>GA / PSO / GWO / random<br/>searches a boolean mask"]
    select --> prune["Tier 2 · significance<br/>drop weak features"]
    prune --> model["Naive Bayes / SVM / Random Forest"]
    model --> eval["3-fold CV<br/>accuracy · FPR · FDR · silhouette"]
```

A **mask** is a boolean array of length 24: `True` = keep that attribute. Every optimizer only searches this mask
space; the fitness function scores a mask (lower is better). That is why GA, PSO, and GWO can be swapped in without
touching anything else.

## Results at a glance

Held-out test drives (687 drives no optimizer ever saw):

| Model | Features | Accuracy | FPR (false alarms) | FDR (failures caught) |
|---|---|---|---|---|
| NB | all 24 attributes | 82.5% | 10.4% | 63.6% |
| NB | our ~7-feature masks (GA / PSO / GWO) | **87.4%** | **~5.0%** | **~67%** |
| NB | paper's reported 9-feature result (not reproduced) | 99.0% | 0.24% | 98.4% |
| RF | all 24 attributes | **91.9%** | **1.4%** | **73.8%** |
| RF | our ~7-feature masks (GA / PSO / GWO) | 87.9–89.7% | 2.5–5.2% | 69.0–70.1% |

The classifier fitness improves Naive Bayes but not Random Forest; RF with all features is the strongest model in the
project. Silhouette (also reported) is highest for the degenerate one-feature mask, so it measures class geometry, not
failures caught.

The replication itself, the one-feature collapse, the optimizer comparison, and every difference from the paper are
in [`docs/05-findings.md`](docs/05-findings.md).

## Quickstart (no data download)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest                                             # 32 tests, ~30 seconds

python experiments/run_replication.py --synthetic  # fake data: GA + tier 2 + NB/SVM/RF
python experiments/run_extension.py --synthetic    # fake data: GA vs PSO vs GWO vs random
```

## Submission configuration

The replication configuration is GA on raw SMART features with `make_fitness(..., standardize=True)`, followed by
significance pruning at 0.5 and 3-fold cross-validation repeated 10 times. The extension uses the same GA budget
with `make_wrapper_fitness(..., alpha=0.99, n_splits=3, seed=0)` for comparison across GA, PSO, GWO, and random search.

## Real Backblaze data

Needs ~850 MB of download and ~4 GB of disk:

```bash
pip install -e ".[dev,data]"
# 1. download and build the one-row-per-drive table (exact commands in docs/04-data.md)
python scripts/build_dataset.py
# 2. run the experiments
python experiments/run_replication.py
python experiments/run_extension.py                # 240 runs, ~1.5 min on 4 cores

# optional: keep 1,000 failed drives instead of the paper-literal 561
python scripts/build_dataset.py --missing median --max-power-on-hours 0 \
    --n-failed 1000 --out data/processed/drives_1000.parquet
python experiments/run_replication.py --data data/processed/drives_1000.parquet
python experiments/run_extension.py --data data/processed/drives_1000.parquet
```

The real-result JSON is committed under `results/`; the plots are committed under `docs/figures/`.

## Layout

```
docs/              explanations — start here
src/hddfs/         the library
  data.py            Dataset container, real-data loader, synthetic generator
  fitness.py         the two fitness functions (paper + classifier)
  optimizers/        ga.py, pso.py, gwo.py, random_search.py, base.py
  significance.py    tier 2: per-feature significance score and pruning
  models.py          Naive Bayes, SVM and Random Forest pipelines
  evaluate.py        stratified k-fold CV -> accuracy, FPR, FDR, silhouette
  timing.py          inference time and model size
experiments/       scripts that produce results/ (replication, extension, plots)
scripts/           build_dataset.py: Backblaze CSVs -> one row per drive
tests/             pytest suite
papers/            paper PDFs, local only (gitignored; see papers/README.md)
data/              raw/ + processed/, local only (gitignored)
results/           real-result JSON committed; synthetic outputs and PNGs ignored
docs/figures/      plots committed for the docs
docs/slides/       presentation deck (Indonesian) and the team/task split
```

Presentation deck (Indonesian): [`docs/slides/hdd-ga-slides.pptx`](docs/slides/hdd-ga-slides.pptx), rebuilt with
`python scripts/build_slides.py` from `configs/slides.yaml` and the result JSON.

## Docs

| Doc | What it answers |
|---|---|
| [`docs/00-overview.md`](docs/00-overview.md) | The assignment, what the paper does, what we add |
| [`docs/01-interface-spec.md`](docs/01-interface-spec.md) | Function signatures every module follows (for whoever edits the code) |
| [`docs/02-paper-notes.md`](docs/02-paper-notes.md) | What the paper actually says, with section and equation numbers |
| [`docs/03-how-it-works.md`](docs/03-how-it-works.md) | Every step of the pipeline in plain words: fitness, GA, PSO, GWO, significance, classifiers, evaluation |
| [`docs/04-data.md`](docs/04-data.md) | Where the data comes from, how we built the 2,061-drive table, and the 1,000-failure variant |
| [`docs/05-findings.md`](docs/05-findings.md) | Results, where we differ from the paper and why, silhouette/RF analysis, every assumption we made |
| [`docs/06-slide-content.md`](docs/06-slide-content.md) | Materi wajib slide: dataset, tujuan, penyebab non-replikasi, uji undersampling, keputusan desain |

In a hurry? `00` → `05` is the story, `02` → `03` is the math, `04` is the data, `01` is the code contract.
`docs/archive/` holds the original five-person work plan, kept for history only.

## Status

| Phase | State |
|---|---|
| 1. Algorithms (fitness, GA, PSO, GWO, significance, NB/SVM, CV, timing) | done, tested |
| 2. Real data (Backblaze Jan–Sep 2015 → 2,061 drives) | done |
| 3. Replication on real data | done; results and the key finding in `docs/05-findings.md` |
| 4. Extension (2 fitness functions × 4 optimizers × 30 seeds, plots, timing) | done; `docs/05-findings.md` sections 4–5 |
| 5. Slides | done — [`docs/slides/hdd-ga-slides.pptx`](docs/slides/hdd-ga-slides.pptx) |
| 6. Evaluation extension | silhouette index, Random Forest, and the 1,000-failure dataset; see `docs/05-findings.md` §6–8 |

## References

- Case-study paper (replicated): Ahmad, Khan, Kim & Kim, *Feature Selection for Improving Failure Detection in
  Hard Disk Drives Using a Genetic Algorithm and Significance Scores*, Applied Sciences 2020, 10(9), 3200.
  <https://www.mdpi.com/2076-3417/10/9/3200>
- GWO: Mirjalili, Mirjalili & Lewis, *Grey Wolf Optimizer*, Advances in Engineering Software 69 (2014) 46–61.
- Binary GWO for feature selection: Emary, Zawbaa & Hassanien, Neurocomputing 172 (2016) 371–381.
- Binary PSO: Kennedy & Eberhart, *A discrete binary version of the particle swarm algorithm*, IEEE SMC 1997.
- Data: Backblaze Drive Stats, <https://www.backblaze.com/drivestats> (free to use; Backblaze asks to be cited).

## License

MIT — see [`LICENSE`](LICENSE). The license covers the code only; the Backblaze data and the paper PDFs are not
distributed with this repository.
