# PRD - Nazwar: tier 2 significance, classifiers, evaluation

**Why this matters:** this turns "a set of selected features" into the numbers the paper reports (accuracy, FPR, FDR) and
keeps the evaluation honest.

## Goal

Implement the paper's second pruning step, the Naive Bayes and SVM classifiers, and a 3-fold cross-validation routine
that reports accuracy, false positive rate, and failure detection rate.

## You own

`src/hddfs/significance.py`, `src/hddfs/models.py`, `src/hddfs/evaluate.py`, `tests/test_significance.py`,
`tests/test_evaluate.py`, `docs/slides/nazwar.md`.

## Deliverables

1. `significance_scores(X, y, mask)` and `prune_by_significance(mask, scores, threshold)` (contract in the interface spec).
2. `make_model("nb" | "svm")`.
3. `cross_validate(model_name, X, y, mask, n_splits=3, seed=0, select_inside_folds=None)`.

## Significance score

From the paper: for each selected feature, the probability that a failed-drive sample lies closer to the **failed-class mean**
than to the **healthy-class mean**, measured along that feature. Read the paper for the exact definition and for the
threshold it used to drop features (it dropped 3 of 12). Unselected features get `np.nan`. Pruning must never return an all-False mask
(keep at least the best feature).

## Models

- **Naive Bayes:** the paper describes a multivariate multinomial model. sklearn's `MultinomialNB` needs non-negative inputs; SMART
  values are non-negative but check, and scale if you must (e.g. MinMax into [0, 1] inside a `Pipeline` so scaling is fit on training folds only).
  If the paper's description does not map cleanly, use the closest sklearn model and document it.
- **SVM:** the paper's comparison model. Use `SVC` with a scaler in a `Pipeline`; keep the kernel and C simple and documented.

## Cross-validation

- `StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)`.
- Per fold compute accuracy, FPR = FP/(FP+TN) over healthy drives, FDR = TP/(TP+FN) over failed drives. Return the mean across folds,
  plus `*_std`.
- **Leakage guard:** `select_inside_folds` is an optional callable `(X_train, y_train) -> mask`. When given, call it **on each training
  split** and evaluate with that fold's mask. When `None`, use the provided `mask` for all folds (this is the paper-style protocol).
  Expose both so we can show the difference in the slides.
- Only use columns where the mask is True.

## Acceptance criteria

- Tests on a tiny hand-made confusion-matrix case confirm FPR/FDR formulas.
- Tests confirm scaling is fit on training folds only (no leakage from the test fold).
- `cross_validate("nb", X, y, all_true_mask)` runs on the synthetic dataset and returns all six keys.
- `pytest` passes.

## Not your job

Choosing features (optimizers), data loading, timing.

## Slides section (`docs/slides/nazwar.md`)

The significance-score idea in one picture, the classifier choices and assumptions, the paper-style vs leakage-free comparison, and the
metrics table.
