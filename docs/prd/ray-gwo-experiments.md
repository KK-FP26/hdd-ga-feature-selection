# PRD - Ray: GWO, experiments, plots, timing

**Why this matters:** this is our extension: the part that goes beyond the paper (GWO vs GA vs PSO, with variance and
inference cost). It is only valuable if the replication works first, so build against the interface and the synthetic data.

## Goal

Implement binary-capable GWO from the Mirjalili 2014 paper, then run every optimizer across 30 seeds, plot convergence and
comparisons, and measure inference time and model size.

## You own

`src/hddfs/optimizers/gwo.py`, `src/hddfs/timing.py`, `experiments/run_extension.py`, `tests/test_gwo.py`, `tests/test_timing.py`,
`docs/slides/ray.md`.

## Deliverables

1. `BinaryGWO` in `optimizers/gwo.py`, registered as `"gwo"`.
2. `measure_inference(...)` in `timing.py` (contract in the interface spec).
3. `experiments/run_extension.py`: fill in the skeleton so it runs all registered optimizers x seeds 0..29 and writes
   `results/extension.json` plus plots (`results/convergence.png`, `results/comparison.png`, `results/timing.png`).

## GWO

Implement exactly as in the paper (notes in `docs/02-paper-notes.md`, equations 3.1-3.7):
- Rank wolves each iteration; the best three are alpha, beta, delta.
- `a` decreases linearly 2 -> 0 over `n_iters`; `A = 2*a*r1 - a`; `C = 2*r2`.
- Each wolf's new position is the mean of the three leader-guided positions.
- Positions are continuous. To evaluate, convert to a mask with a transfer function (sigmoid + random threshold is the usual
  choice; Emary et al. 2016 has two binary variants, read it and pick one, or implement both and report both). Never evaluate an all-False mask:
  repair by switching on the highest-valued feature.
- Defaults: `n_agents=100`, `n_iters=80` (same budget as the others).

**Validate before applying it.** In `tests/test_gwo.py`, run your continuous update rule on the Sphere function (f1 in the paper:
sum of squares, 30 dimensions, bounds +-100) and check it converges toward 0 and beats random sampling. This proves the update
equations are right before we blame the data.

## Timing

`measure_inference(model_name, X, y, mask, repeats)` fits once on all data, then times `predict` over the full `X`, `repeats` times,
and returns median microseconds per sample, model size in bytes (`len(pickle.dumps(model))` is fine), and the feature count. Compare
all-features vs. each optimizer's selected features for both NB and SVM. Pin the measurement conditions (single thread, warm-up call
first) and write them in the slides. Note that Naive Bayes is cheap, so differences may be tiny; report honestly.

## Experiments

- 30 seeds per optimizer; report mean +- std of the best fitness, number of selected features, and convergence curves (mean history).
- Include the `"random"` baseline.
- Optional extra: evaluate each optimizer's best mask with `cross_validate` (Nazwar) to show F1-like metrics, not only fitness.

## Acceptance criteria

- GWO satisfies the `Optimizer` protocol and passes the contract test.
- Sphere validation test passes with a fixed seed.
- `python experiments/run_extension.py --synthetic` produces the JSON and plots.
- Same seed gives the same result.

## Not your job

The GA (Nabil), PSO (Nafi), data (Bima), significance and classifiers (Nazwar).

## Slides section (`docs/slides/ray.md`)

GWO in plain words (wolf hierarchy, shrinking `a`), the binarization choice, the 30-run comparison table and plots, the timing results
with their limits.
