# HDD Failure Prediction: GA Feature Selection (+ GWO / PSO extension)

Machine Learning (Pembelajaran Mesin) final project, group 6.

We replicate a published case study that uses a **Genetic Algorithm (GA)** to pick which SMART attributes
matter for predicting hard disk drive failure, then **extend** it by swapping in **GWO** and **PSO** as
optimizers and by measuring inference cost (time and model size), which the original paper never did.

- Case-study paper (replicate): *Feature Selection for Improving Failure Detection in Hard Disk Drives Using a
  Genetic Algorithm and Significance Scores*, Applied Sciences 2020, 10(9), 3200.
  https://www.mdpi.com/2076-3417/10/9/3200
- Algorithm paper (extension): Mirjalili, Mirjalili & Lewis, *Grey Wolf Optimizer*, Advances in Engineering
  Software 69 (2014) 46-61. DOI 10.1016/j.advengsoft.2013.12.007
- Binary GWO bridge: Emary, Zawbaa & Hassanien, *Binary grey wolf optimization approaches for feature
  selection*, Neurocomputing 172 (2016) 371-381. DOI 10.1016/j.neucom.2015.06.083
- Data: Backblaze Drive Stats, https://www.backblaze.com/drivestats (free to use, **cite Backblaze**).

## Start here

1. Read `docs/00-overview.md` (what and why), then `docs/01-interface-spec.md` (the contracts everyone codes to).
2. Read **your** PRD in `docs/prd/`.
3. Work on your own branch, open a PR into `main`, Nafi reviews and merges.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Right now `pytest` passes for the reference optimizer (random search) and skips the unfinished ones; the experiment
scripts will run end to end once each owner replaces their `NotImplementedError` stub.

Everything runs on a **synthetic dataset** (`hddfs.data.make_synthetic_dataset`) until the real Backblaze
table exists, so nobody is blocked waiting for the data pipeline.

## Who owns what

| Owner | Area | PRD |
|---|---|---|
| Bima | Data pipeline (Backblaze to one row per drive) | `docs/prd/bima-data.md` |
| Nabil | GA (tier 1) + fitness function | `docs/prd/nabil-ga-fitness.md` |
| Nazwar | Significance scores (tier 2), classifiers, CV metrics | `docs/prd/nazwar-tier2-classifiers.md` |
| Ray | GWO + experiments, plots, timing | `docs/prd/ray-gwo-experiments.md` |
| Nafi | PSO, interface/repo integration, slides assembly | `docs/prd/nafi-pso-integration.md` |

Each person also writes their own slides section in `docs/slides/<name>.md`.

## Layout

```
docs/            overview, interface spec, PRDs, slide sections
src/hddfs/       the library (data, fitness, optimizers, significance, models, evaluate, timing)
experiments/     runnable scripts that produce results/
scripts/         one-off data build script
tests/           contract tests (optimizers + data must conform to the interface)
papers/          put the PDFs here locally (not committed)
data/            raw/ and processed/ are gitignored
results/         experiment outputs (json, png)
```
