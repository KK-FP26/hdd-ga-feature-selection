# PRD - Nabil: GA (tier 1) + fitness function

**Why this matters:** this *is* the paper replication. The GA and its fitness function are the heart of what the
lecturer will grade.

## Goal

Implement the paper's feature-selection GA and its fitness function so that, given a dataset, it returns a mask of
selected SMART attributes (the paper went from 42 to 12).

## You own

`src/hddfs/fitness.py`, `src/hddfs/optimizers/ga.py`, `tests/test_fitness.py`, `tests/test_ga.py`, `docs/slides/nabil.md`.

## Deliverables

1. `make_fitness(X, y) -> FitnessFn` in `fitness.py` (contract in `docs/01-interface-spec.md`).
2. `GeneticAlgorithm` in `optimizers/ga.py`, registered as `"ga"`.

## Fitness function

From the paper: **average class compactness / average class separability, lower is better**.
- Compactness: mean distance of samples to their own class centroid (averaged over the classes).
- Separability: distance between the class centroids.
- Computed on the selected columns only. Standardize features first (z-score using the whole dataset; document it) so large-scale
  attributes do not dominate.
- Read the paper's fitness section for the exact formula, then implement it. Where the paper is unclear, pick the simplest
  sensible reading and write it under "Assumptions".
- All-`False` mask returns `float("inf")`. Deterministic. Vectorize with NumPy (it is called thousands of times).
- Pre-compute anything that does not depend on the mask outside the returned closure.

## GA

- Binary chromosome, one bit per feature. **Population 100, up to 80 generations** (defaults in the interface spec).
- Crossover, mutation, selection: check the paper. If not specified, use something standard (tournament selection,
  one- or two-point crossover, small bit-flip mutation, a little elitism) and document it as an assumption.
- Must satisfy the `Optimizer` protocol in `optimizers/base.py`: `optimize(fitness_fn, n_features, seed) -> OptimizeResult`.
  `history` has one entry per generation (best-so-far), `n_evals` counts fitness calls, never return an all-False mask.
- Seeded and reproducible: use `np.random.default_rng(seed)`.

## Acceptance criteria

- On `make_synthetic_dataset(seed=0)`, the GA finds a mask whose fitness is clearly better than the all-features mask and
  better than `RandomSearch` at the same budget (write this as a test with a fixed seed).
- Fitness: a hand-computable 2-class toy example is tested against a pencil-and-paper value.
- Same seed, same result.
- `pytest` passes.

## Not your job

Tier 2 pruning and classifiers (Nazwar), GWO/PSO (Ray, Nafi), real data (Bima).

## Slides section (`docs/slides/nabil.md`)

How the GA works in plain words with a diagram of one generation, the fitness formula, the hyperparameters you chose and which
were from the paper vs. your assumptions, and a convergence curve.
