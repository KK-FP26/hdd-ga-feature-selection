# 01 - Interface spec (the contract)

The function signatures every module follows. If you change one, update this file in the same commit.

Conventions: `X` is `np.ndarray` of shape `(n_samples, n_features)`, `float64`. `y` is `np.ndarray` of shape
`(n_samples,)`, `int`, **1 = failed drive, 0 = healthy drive**. A **mask** is a `np.ndarray` of dtype `bool` and shape
`(n_features,)`; `True` means the feature is kept. Never hardcode the feature count; use `X.shape[1]`.
All randomness takes an integer `seed`.

## data.py

```python
@dataclass
class Dataset:
    X: np.ndarray            # (n_samples, n_features)
    y: np.ndarray            # (n_samples,) 0/1
    feature_names: list[str] # len == n_features
    meta: dict               # free-form: quarter(s) used, sampling choices, row-selection rule, etc.

def load_dataset(path: str = "data/processed/drives.parquet") -> Dataset: ...
def make_synthetic_dataset(n_samples: int = 600, n_features: int = 42, n_informative: int = 8,
                           failed_fraction: float = 0.27, seed: int = 0) -> Dataset: ...   # already implemented
```

`make_synthetic_dataset` gives fake data for tests and quick runs. `load_dataset` reads the table built by
`scripts/build_dataset.py` and its data card (`drives.meta.json`) into `meta`.

## fitness.py

```python
FitnessFn = Callable[[np.ndarray], float]    # mask -> scalar, LOWER IS BETTER

def make_fitness(X: np.ndarray, y: np.ndarray, standardize: bool = True) -> FitnessFn: ...           # paper
def make_wrapper_fitness(X, y, alpha: float = 0.99, n_splits: int = 3, seed: int = 0) -> FitnessFn: ...  # extension (NB)
def make_rf_wrapper_fitness(X, y, alpha: float = 0.99, n_estimators: int = 30,
                            max_depth: int | None = 8, seed: int = 0) -> FitnessFn: ...                  # extension (RF OOB)
```

Rules for all returned fitness functions: an all-`False` mask returns `float("inf")`; evaluations are deterministic
and do not mutate `X`, `y`, or the mask. `make_fitness` returns the paper's compactness/separability ratio and can
z-score features first. `make_wrapper_fitness` returns balanced cross-validated NB error plus a feature-count penalty.
`make_rf_wrapper_fitness` returns balanced RF out-of-bag error plus a feature-count penalty.

## optimizers/

```python
@dataclass
class OptimizeResult:
    best_mask: np.ndarray        # bool, (n_features,)
    best_fitness: float
    history: list[float]         # best-so-far fitness after each iteration; len == n_iters
    n_evals: int                 # number of fitness_fn calls made
    wall_time_s: float

class Optimizer(Protocol):
    name: str
    def __init__(self, n_agents: int = 100, n_iters: int = 80, **hyperparams): ...
    def optimize(self, fitness_fn: FitnessFn, n_features: int, seed: int = 0) -> OptimizeResult: ...
```

Rules:
- Same **budget** for every optimizer: `n_agents=100`, `n_iters=80` by default (the GA paper's population and generation cap).
- Minimize `fitness_fn`. `best_mask` must never be all-`False`.
- `history` is monotonically non-increasing (best-so-far).
- Register your class in `optimizers/__init__.py` under the keys `"ga"`, `"gwo"`, `"pso"`, `"random"`.
- GWO and PSO are continuous algorithms. Keep positions continuous internally and convert to a mask with a
  transfer function (e.g. sigmoid then a random threshold) when calling `fitness_fn`. Document the choice.

## significance.py

```python
def significance_scores(X: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Length n_features. Score in [0, 1] for selected features, np.nan for unselected."""

def prune_by_significance(mask: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    """Return a new mask with low-score features switched off. Never returns an all-False mask."""
```

## models.py

```python
MODEL_NAMES = ("nb", "svm", "rf")

def make_model(name: str):   # name in MODEL_NAMES; returns an unfitted sklearn estimator (or Pipeline)
```

- `nb`: quantile bins + `CategoricalNB` (the paper's MVMN approximation).
- `svm`: `StandardScaler` + RBF `SVC` (the paper's comparison).
- `rf`: `RandomForestClassifier(n_estimators=200, random_state=0, n_jobs=1)`; nonlinear, scale-free,
  no feature-independence assumption. Fixed seed and one job keep results and timing reproducible.

## evaluate.py

```python
def silhouette_index(X, y, mask, standardize: bool = True) -> float:
    """Mean silhouette of the drives on the selected columns (Euclidean, z-scored by default).
    Range [-1, 1], higher is better. NaN for an all-False mask or a single class."""

def cross_validate(model_name: str, X, y, mask, n_splits: int = 3, seed: int = 0,
                   select_inside_folds=None, n_repeats: int = 1) -> dict:
    """Stratified k-fold. Returns {"accuracy","fpr","fdr","silhouette"} (means) and their "_std" values.
    FPR = FP / (FP + TN) over healthy drives. FDR = TP / (TP + FN) over failed drives.
    Silhouette is computed on each test fold with that fold's mask (no training rows).
    `select_inside_folds`: optional callable (X_train, y_train) -> mask used instead of `mask`, so
    selection can be re-run on each training split to avoid leakage. `n_repeats`: repeated k-fold (paper: 10).
    Also returns "n_features" (mean selected features over folds)."""
```

## timing.py

```python
def measure_inference(model_name: str, X, y, mask, repeats: int = 30) -> dict:
    """Fit once on all data, then time predict() on the whole X, `repeats` times.
    Returns {"us_per_sample": float, "model_bytes": int, "n_features": int}."""
```

## experiments/

- `run_replication.py`: GA -> significance prune -> NB/SVM/RF CV; prints a table: all features vs GA vs GA+tier 2,
  plus each mask's test-fold silhouette.
- `run_extension.py`: every optimizer x 30 seeds; writes `results/extension.json` (or
  `extension_<dataset>.json` when `--data` points to a non-default table), convergence + comparison plots, and timing.

Both accept `--synthetic` for fake data and `--data PATH` to choose a processed table, e.g.
`data/processed/drives_1000.parquet`.

## Hyperparameter defaults (from the case-study paper unless stated)

| Item | Value |
|---|---|
| Population / agents | 100 |
| Iterations / generations | 80 |
| CV folds | 3, stratified |
| Seeds for the extension | 30 (0..29) |
| Random Forest | 200 trees, `random_state=0`, `n_jobs=1` |
| Silhouette | z-scored selected columns, Euclidean distance |

## Dataset variants (`scripts/build_dataset.py`)

Defaults reproduce the paper-literal table: 561 failed + 1,500 healthy. The failure-preservation flags are
independent and are all recorded in `drives.meta.json`:

```bash
# exactly 1,000 failed drives (median fill, no 10-year cap, seeded cap)
python scripts/build_dataset.py --missing median --max-power-on-hours 0 \
    --n-failed 1000 --out data/processed/drives_1000.parquet

# all 1,146 eligible failed drives
python scripts/build_dataset.py --preserve-failures --out data/processed/drives_preserved.parquet
```

`--missing drop|zero|median`, `--max-power-on-hours N` (0 disables), `--failed-row failure-day|last-usable`,
`--n-failed N`, and the `--preserve-failures` preset are documented in `docs/04-data.md`.
