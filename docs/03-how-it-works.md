# 03 - How it works (plain words)

The whole pipeline, one step at a time. Each section says what the step does, why, and which file does it.

```
Backblaze daily CSVs
   -> build_dataset.py      one row per drive: 24 SMART attributes + label (1 failed, 0 healthy)
   -> tier 1: optimizer     GA (paper) / PSO / GWO / random search choose a subset of attributes
                            by minimizing the fitness function
   -> tier 2: significance  drop chosen attributes that individually say little about failure
   -> classifier            Naive Bayes (paper's choice), SVM (paper's comparison), Random Forest (extension)
   -> evaluation            3-fold cross-validation, repeated 10x -> accuracy, FPR, FDR, silhouette
```

## The words you need

- **SMART attribute**: a counter every hard disk keeps about itself, e.g. #5 reallocated sectors, #9 power-on hours,
  #194 temperature, #187 reported uncorrectable errors. Backblaze publishes them daily for every drive.
- **Feature / attribute / column**: same thing here, one SMART attribute.
- **Mask**: a row of True/False, one per feature. True = "use this feature". Every optimizer outputs a mask.
- **Fitness**: a score for a mask. **Lower is better** everywhere in this project.
- **FDR** (failure detection rate) = of the drives that really failed, how many did we flag. Also called TPR or recall.
- **FPR** (false positive rate) = of the healthy drives, how many did we wrongly flag. Also called FAR (false alarm rate).

## Tier 1: the fitness function (`src/hddfs/fitness.py`)

Paper, Section 2.2, equations 5-10. Picture every drive as a point; each selected feature is one axis.

- **Compactness of a class** = average distance from each drive of that class to the class's centre (centroid).
  Small = the class forms a tight cluster.
- **Separability** = distance between the healthy centre and the failed centre. Big = clusters far apart.
- **Fitness = average compactness / separability.** Small = tight clusters far apart = easy to classify.

Distances are Euclidean. By default we z-score every feature first (subtract mean, divide by standard deviation) so a
counter in the billions does not drown out temperature; the paper does not mention scaling, so `standardize=False`
gives the literal version. An empty mask gets fitness infinity.

## Extension: the classifier fitness (`make_wrapper_fitness` in `src/hddfs/fitness.py`)

The paper's fitness turns out to prefer a single feature (see `05-findings.md`), so for the optimizer comparison we add a
second fitness that asks the question we actually care about, "how well does Naive Bayes detect failures with these features?":

`fitness = 0.99 x balanced error + 0.01 x (features kept / all features)`

- **balanced error** = 1 - (FDR + (1 - FPR)) / 2 of our Naive Bayes, measured with an inner 3-fold cross-validation on
  the drives the optimizer is allowed to see. "Balanced" because only ~27% of drives failed: plain error would reward a
  model that calls every drive healthy.
- the small **size term** breaks ties in favour of fewer features. This weighting (0.99 / 0.01) is the one used by
  Emary et al. 2016 for binary GWO feature selection.

It is fast because Naive Bayes treats features independently: we precompute every drive's per-feature evidence once, and
scoring a mask is one matrix multiplication. A test checks it gives exactly the same predictions as the real model.

For RF-targeted selection, `make_rf_wrapper_fitness` instead scores masks with Random-Forest out-of-bag balanced error
plus the same feature-count penalty. `experiments/run_rf_wrapper.py` applies the tuned `pairwise_scattered_p3` GA
settings (pairwise replacement, scattered crossover, patience 3) to that RF fitness. It optimizes on a stratified
two-thirds selection split and reports performance on the untouched one-third test split; it does not apply tier 2,
whose scores are not RF-based. The search fitness uses a smaller, configurable RF (30 trees, depth 8 by default) for
runtime, while final evaluation uses the project's 200-tree RF, so the held-out results determine whether selection
actually helps the target model.

## Tier 1: the optimizers (`src/hddfs/optimizers/`)

All four get the same budget: **100 candidates x 80 iterations** (the paper's GA settings), the same fitness, and a
seed. All return the best mask found, its fitness, and the best-so-far fitness after every iteration (for plots).

### Genetic Algorithm (`ga.py`), the paper's method

A candidate ("chromosome") is a mask written as bits, 1 = keep. Start with 100 random chromosomes. Each generation:

1. Pair the chromosomes up at random.
2. **Crossover** (probability 0.8): pick two cut points and swap the middle piece between the two parents.
3. **Mutation**: flip each bit with probability 1/(number of features).
4. **Survival**: put parents and children together (200) and keep the 100 with the lowest fitness.

Step 4 is the paper's rule ("the first 100 chromosomes with the smallest fitness are selected"). It means the best
solution can never be lost. The crossover and mutation rates are not in the paper; ours are textbook defaults.

### Binary PSO (`pso.py`), extension

A swarm of 100 particles. Each particle has a mask (position) and, per feature, a velocity. It remembers its own best
mask (pbest), and the swarm shares the overall best (gbest). Each iteration:

- `velocity = 0.7*velocity + 1.5*r1*(pbest - mask) + 1.5*r2*(gbest - mask)`  (r1, r2 random in [0,1])
- velocity is clipped to [-4, 4]
- each bit becomes 1 with probability `sigmoid(velocity)`

So a feature that the good solutions use gets a high velocity and is likely to be switched on. This is Kennedy &
Eberhart's 1997 binary PSO.

### Binary GWO (`gwo.py`), extension

A pack of 100 wolves. The three best are **alpha, beta, delta**; the rest follow them. Each wolf moves to the average
of three points, one guided by each leader: `X_new = mean over leaders L of (X_L - A*|C*X_L - X|)`, with
`A = 2a*r1 - a`, `C = 2*r2`, and `a` shrinking from 2 to 0 over the run. Early on |A| is often above 1 and wolves
overshoot the leaders (explore); later |A| < 1 and they close in (exploit).

GWO moves in continuous space, so wolf positions are numbers in [0, 1]. To score a wolf we turn its position into a
mask: bit = 1 if `sigmoid(10*(x - 0.5))` beats a random number (the transfer function from Emary et al. 2016). We checked
the update equations on the Sphere function from the GWO paper (30 dimensions): it reaches below 1e-10, as the paper reports.

### Random search (`random_search.py`), baseline

8,000 random masks, keep the best. Any real optimizer must beat this at the same budget.

## Tier 2: significance scores (`src/hddfs/significance.py`)

Paper, Section 2.3, equation 11. The GA judges features as a group; tier 2 judges each one alone. For one feature:

- compute its mean over failed drives and its mean over healthy drives
- **score = share of failed drives whose value is closer to the failed mean than to the healthy mean**

Then drop features with a score below a threshold. The paper does not give the threshold; we use **0.5** ("better than
a coin flip"). If every feature would be dropped, the best-scoring one is kept.

## Classifiers (`src/hddfs/models.py`)

- **Naive Bayes** (the paper's choice). The paper uses MATLAB's "multivariate multinomial" option, which treats each
  feature as categories. Our closest equivalent: cut each feature into 10 equal-count bins, then a categorical Naive Bayes.
- **SVM** (the paper's comparison): standardize, then an RBF-kernel SVM with default settings.
- **Random Forest** (extension): 200 trees, fixed seed, one job. It makes no independence assumption and needs no
  scaling, so it is a useful check that the selected features help a nonlinear tabular model, not only NB.

Binning and scaling are learned on the training part of each fold only, so the test fold never leaks into them.

## Evaluation (`src/hddfs/evaluate.py`)

Stratified 3-fold cross-validation (each fold keeps the failed/healthy ratio), repeated 10 times with different shuffles,
as in the paper's Table 3. We report the mean accuracy, FPR, and FDR.

Two protocols:
- **paper-style**: choose the features once using all drives, then cross-validate. This is what the paper reports.
  It is optimistic, because the feature choice has already seen the test drives.
- **leakage-free**: re-run the whole selection inside every training fold. Honest, slower.

## Silhouette index (`silhouette_index` in `src/hddfs/evaluate.py`)

A bounded, distance-based measure of how well the two classes separate in the selected feature space. For drive i:

- `a(i)` = mean Euclidean distance to the other drives of the same class;
- `b(i)` = mean Euclidean distance to the drives of the other class;
- `s(i) = (b(i) - a(i)) / max(a(i), b(i))`; the index is the mean over all drives.

Range **[-1, 1]**, higher is better. We z-score the selected columns first, for the same reason as the paper fitness:
raw SMART counters differ by orders of magnitude (#9 power-on hours vs #194 temperature). The index is reported on
each test fold and for each optimizer's final mask. It is a *metric*, not a fitness: computing it costs O(n^2) per
mask, too much for 8,000 fitness evaluations per run. It complements accuracy because it looks at the geometry of the
classes rather than at a classifier's decisions.

## Timing (`src/hddfs/timing.py`)

The paper says fewer features means faster models but never measures it. We fit a model once, then time `predict` 30
times on all drives (single thread, after a warm-up call) and report the median microseconds per drive plus the model's
size in bytes.

## Scripts

- `scripts/build_dataset.py`: Backblaze CSVs -> `data/processed/drives.parquet` + a data card. See `04-data.md`.
- `experiments/run_replication.py`: GA -> tier 2 -> NB/SVM/RF, both protocols; prints tables (including silhouette),
  saves `results/*.json`.
- `experiments/run_extension.py`: both fitness functions x every optimizer x 30 seeds. Drives are split once into 2/3
  "selection" drives (the only ones optimizers see) and 1/3 "test" drives; each run's mask is scored on the test drives
  with NB, SVM and RF, plus silhouette. Saves `results/extension.json` and the plots. With `--data PATH` it reads a
  different processed table and writes a tagged result file.
- `experiments/make_plots.py`: redraws the plots from `results/extension.json` without re-running anything.

## Dataset variants (`scripts/build_dataset.py`)

The default table is the paper-literal one: rows with any blank kept attribute are dropped and power-on hours above
10 years are removed, leaving 561 failed + 1,500 healthy drives. For experiments that need more failures, the builder
can fill blanks with the column median and lift the hours cap. The 1,000-failure table is built with:

```bash
python scripts/build_dataset.py --missing median --max-power-on-hours 0 \
    --n-failed 1000 --out data/processed/drives_1000.parquet
```

That keeps the failure-day row (the natural detection snapshot) and caps the 1,146 eligible failed drives at 1,000 with
a seeded sample. `--preserve-failures` keeps all 1,146; `docs/04-data.md` lists every variant and why the default stays
paper-literal.
