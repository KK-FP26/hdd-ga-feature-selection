# 01 - Interface spec (the contract)

If this document and a PRD disagree, this document wins. Changes go through Nafi.

Conventions: `X` is `np.ndarray` of shape `(n_samples, n_features)`, `float64`. `y` is `np.ndarray` of shape
`(n_samples,)`, `int`, **1 = failed drive, 0 = healthy drive**. A **mask** is a `np.ndarray` of dtype `bool` and shape
`(n_features,)`; `True` means the feature is kept. Never hardcode the feature count; use `X.shape[1]`.
All randomness takes an integer `seed`.

## data.py (owner: Bima)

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

`make_synthetic_dataset` exists so everyone can develop before the real data lands. The real `load_dataset` must
return the same `Dataset` shape.

## fitness.py (owner: Nabil)

```python
FitnessFn = Callable[[np.ndarray], float]    # mask -> scalar, LOWER IS BETTER

def make_fitness(X: np.ndarray, y: np.ndarray) -> FitnessFn: ...
```

Rules for the returned function: an all-`False` mask returns `float("inf")`. It is deterministic (no randomness).
It must not mutate `X`, `y`, or the mask. The value is the paper's ratio: average class compactness divided by average
class separability, computed on the selected columns only (after feature standardization; document the choice).

## optimizers/ (owners: Nabil GA, Ray GWO, Nafi PSO; RandomSearch is already done)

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

## significance.py (owner: Nazwar)

```python
def significance_scores(X: np.ndarray, y: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Length n_features. Score in [0, 1] for selected features, np.nan for unselected."""

def prune_by_significance(mask: np.ndarray, scores: np.ndarray, threshold: float) -> np.ndarray:
    """Return a new mask with low-score features switched off. Never returns an all-False mask."""
```

## models.py (owner: Nazwar)

```python
def make_model(name: str):   # name in {"nb", "svm"}; returns an unfitted sklearn estimator (or Pipeline)
```

## evaluate.py (owner: Nazwar)

```python
def cross_validate(model_name: str, X, y, mask, n_splits: int = 3, seed: int = 0,
                   select_inside_folds=None) -> dict:
    """Stratified k-fold. Returns {"accuracy","fpr","fdr"} (means) and {"accuracy_std","fpr_std","fdr_std"}.
    FPR = FP / (FP + TN) over healthy drives. FDR = TP / (TP + FN) over failed drives.
    `select_inside_folds`: optional callable (X_train, y_train) -> mask used instead of `mask`, so
    selection can be re-run on each training split to avoid leakage."""
```

## timing.py (owner: Ray)

```python
def measure_inference(model_name: str, X, y, mask, repeats: int = 30) -> dict:
    """Fit once on all data, then time predict() on the whole X, `repeats` times.
    Returns {"us_per_sample": float, "model_bytes": int, "n_features": int}."""
```

## experiments/ (owners: Nafi wires, Ray extends)

- `run_replication.py`: GA -> significance prune -> NB/SVM CV; prints a table: all features vs GA vs GA+tier 2.
- `run_extension.py`: every optimizer x 30 seeds; writes `results/extension.json`, convergence + comparison plots,
  and timing.

Both accept `--synthetic` to run on fake data.

## Hyperparameter defaults (from the case-study paper unless stated)

| Item | Value |
|---|---|
| Population / agents | 100 |
| Iterations / generations | 80 |
| CV folds | 3, stratified |
| Seeds for the extension | 30 (0..29) |
