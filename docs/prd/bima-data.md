# PRD - Bima: data pipeline

**Why this matters:** everything real depends on your table. Until it lands, the others use the synthetic dataset,
so you are not blocking anyone, but the final results come from your data.

## Goal

Turn Backblaze Drive Stats CSVs into **one row per drive**: a feature matrix of SMART attributes plus a 0/1 failure label,
matching the case-study paper's sampling (all failed drives + a random sample of healthy drives).

## You own

`src/hddfs/data.py` (`load_dataset`), `scripts/build_dataset.py`, `tests/test_data.py`, `docs/slides/bima.md`.
(`make_synthetic_dataset` is already written; do not change its behavior.)

## Deliverables

1. `scripts/build_dataset.py`: downloads or reads Backblaze CSVs from `data/raw/`, builds the table, writes
   `data/processed/drives.parquet`. Parameters: which quarter(s), number of healthy drives to sample (default 1,500),
   seed, which value type to use (normalized or raw) for the SMART columns.
2. `load_dataset(path)` in `data.py`: reads the parquet and returns a `Dataset` (see `docs/01-interface-spec.md`).
3. A short **data card** in `meta` and in your slides: which quarters, how many drives total, how many failed vs. healthy,
   which model families, which SMART attributes, missing-value handling.

## Details and decisions you must make (and write down)

- **Source:** https://www.backblaze.com/drivestats. The paper used Q1-Q3 2015 data; you may use that or a different
  period if it is easier to get. Cite Backblaze.
- **Size:** daily files are big. Process file by file (or use DuckDB: `pip install -e ".[data]"`) and keep only the columns
  you need. Do not commit data (it is gitignored).
- **One row per drive.** Failed drives: use the row on the failure day (`failure == 1`). Healthy drives: pick one random
  day per drive. Write down the rule; it changes how hard the problem is.
- **Attributes.** The paper says 42. Backblaze exposes raw and normalized values for many SMART stats, and the columns
  change per quarter. Pick a consistent set that exists for all kept drives, document it, and do not worry if you
  do not get exactly 42. The code uses `X.shape[1]`.
- **Missing values:** many drives lack some attributes. Choose drop-drive, drop-attribute, or fill, and document it. Do not
  silently fill with 0 without saying so.
- **Drive models:** the paper mixes models. Decide whether to mix or restrict to one family (mixing is closer to the paper).
- Labels: 1 = failed, 0 = healthy.

## Acceptance criteria

- `load_dataset()` returns a `Dataset` with `X` float64, `y` in {0,1}, no NaNs, `len(feature_names) == X.shape[1]`.
- Number of failed drives and healthy drives printed and recorded in `meta`.
- `pytest tests/test_data.py` passes (shape/dtype/label checks; works without the big raw data by testing on a tiny fixture).
- Re-running the script with the same seed gives the same table.

## Not your job

Fitness, optimizers, classifiers. If you want to sanity check your data, fit a quick sklearn model in a notebook, but do not
commit it into `src/`.

## Slides section (`docs/slides/bima.md`)

Data source and license, sampling rule, attribute list, class counts, the decisions above and why. One slide of numbers, one of caveats.
