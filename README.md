# HDD Failure Prediction: GA Feature Selection (+ GWO / PSO extension)

Machine Learning (Pembelajaran Mesin) final project, group 6.

**In one sentence:** we re-implement a published method that uses a Genetic Algorithm to choose which hard-disk
health readings (SMART attributes) predict drive failure, test it on the same public Backblaze data the paper used,
and then compare the GA against two other metaheuristics (Grey Wolf Optimizer and Particle Swarm Optimization).

- Case-study paper (replicated): Ahmad, Khan, Kim & Kim, *Feature Selection for Improving Failure Detection in Hard
  Disk Drives Using a Genetic Algorithm and Significance Scores*, Applied Sciences 2020, 10(9), 3200.
  https://www.mdpi.com/2076-3417/10/9/3200
- GWO: Mirjalili, Mirjalili & Lewis, *Grey Wolf Optimizer*, Advances in Engineering Software 69 (2014) 46-61.
- Binary GWO for feature selection: Emary, Zawbaa & Hassanien, Neurocomputing 172 (2016) 371-381.
- Binary PSO: Kennedy & Eberhart, *A discrete binary version of the particle swarm algorithm*, IEEE SMC 1997.
- Data: Backblaze Drive Stats, https://www.backblaze.com/drivestats (free to use; Backblaze asks to be cited).

## Read the docs, not the code

| Doc | What it answers |
|---|---|
| [`docs/00-overview.md`](docs/00-overview.md) | What the assignment is, what the paper does, what we add |
| [`docs/03-how-it-works.md`](docs/03-how-it-works.md) | Every step of the pipeline in plain words: fitness, GA, PSO, GWO, significance, classifiers, evaluation |
| [`docs/04-data.md`](docs/04-data.md) | Where the data comes from, how we built the 2,061-drive table, and why |
| [`docs/05-findings.md`](docs/05-findings.md) | Results so far, where we differ from the paper and why, every assumption we made |
| [`docs/02-paper-notes.md`](docs/02-paper-notes.md) | What the paper actually says (checked against the PDF), with section/equation numbers |
| [`docs/01-interface-spec.md`](docs/01-interface-spec.md) | Function signatures every module follows (for whoever edits the code) |

`docs/archive/` holds the original five-person work plan. It is kept for history and is no longer how the work is split.

## Status

| Phase | State |
|---|---|
| 1. Algorithms (fitness, GA, PSO, GWO, significance, NB/SVM, CV, timing) | done, tested |
| 2. Real data (Backblaze Jan-Sep 2015 -> 2,061 drives) | done |
| 3. Replication on real data | done; results and the key finding in `docs/05-findings.md` |
| 4. Extension (2 fitness functions x 4 optimizers x 30 seeds, plots, timing) | done; `docs/05-findings.md` sections 4-5 |
| 5. Slides | later |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,data]"
pytest                                             # 26 tests, ~10 seconds

python experiments/run_replication.py --synthetic  # fake data, no download needed
python experiments/run_replication.py              # real data (build it first, see docs/04-data.md)
python experiments/run_extension.py --synthetic
python experiments/run_extension.py              # real data, 240 runs, ~1.5 min on 4 cores
```

Building the real table needs ~850 MB download and ~4 GB disk; the exact commands are in `docs/04-data.md`.

## Layout

```
docs/            explanations (start here)
src/hddfs/       the library
  data.py          Dataset container, real-data loader, synthetic generator
  fitness.py       the paper's fitness: class compactness / class separability
  optimizers/      ga.py, pso.py, gwo.py, random_search.py (baseline), base.py (shared contract)
  significance.py  tier 2: per-feature significance score and pruning
  models.py        Naive Bayes and SVM
  evaluate.py      stratified k-fold CV -> accuracy, FPR, FDR
  timing.py        inference time and model size
experiments/     scripts that produce results/ (replication, extension)
scripts/         build_dataset.py (Backblaze CSVs -> one row per drive)
tests/           pytest suite
papers/          PDFs, local only (copyrighted, gitignored)
data/            raw/ and processed/, local only (gitignored)
results/         experiment outputs, local only (gitignored)
```
