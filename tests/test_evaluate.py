import numpy as np
import pytest

from hddfs.data import make_synthetic_dataset
from hddfs.evaluate import cross_validate, rates, silhouette_index
from hddfs.fitness import zscore
from hddfs.models import MODEL_NAMES, make_model
from hddfs.significance import prune_by_significance, significance_scores
from hddfs.timing import measure_inference


def test_rates_hand_made():
    # healthy: 4 samples, 1 flagged (FP=1, TN=3). failed: 5 samples, 4 caught (TP=4, FN=1).
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1])
    y_pred = np.array([1, 0, 0, 0, 1, 1, 1, 1, 0])
    r = rates(y_true, y_pred)
    assert r["fpr"] == pytest.approx(1 / 4)
    assert r["fdr"] == pytest.approx(4 / 5)
    assert r["accuracy"] == pytest.approx(7 / 9)


@pytest.mark.parametrize("model", MODEL_NAMES)
def test_cross_validate_keys(model):
    ds = make_synthetic_dataset(seed=0)
    r = cross_validate(model, ds.X, ds.y, np.ones(ds.X.shape[1], dtype=bool))
    for k in ("accuracy", "fpr", "fdr", "silhouette", "accuracy_std", "fpr_std", "fdr_std", "silhouette_std"):
        assert k in r and 0.0 <= r[k] <= 1.0


def test_scaling_fit_on_training_only():
    # the scaler inside the pipeline must only see training rows
    X = np.arange(20, dtype=float).reshape(-1, 1)
    m = make_model("svm").fit(X[:10], np.array([0] * 5 + [1] * 5))
    assert m.named_steps["scale"].mean_[0] == pytest.approx(X[:10].mean())


def test_select_inside_folds_is_called_on_train_only():
    ds = make_synthetic_dataset(seed=0)
    seen = []

    def selector(Xtr, ytr):
        seen.append(len(ytr))
        m = np.zeros(ds.X.shape[1], dtype=bool)
        m[:8] = True
        return m

    cross_validate("nb", ds.X, ds.y, None, n_splits=3, select_inside_folds=selector)
    assert len(seen) == 3 and all(s == 400 for s in seen)


def test_significance_and_prune():
    X = np.array([[0.0, 5.0], [1.0, 5.0], [10.0, 5.0], [9.0, 6.0]])
    y = np.array([0, 0, 1, 1])
    s = significance_scores(X, y, np.array([True, True]))
    assert s[0] == pytest.approx(1.0)  # both failed samples sit near the failed mean
    s2 = significance_scores(X, y, np.array([True, False]))
    assert np.isnan(s2[1])
    pruned = prune_by_significance(np.array([True, True]), s, threshold=0.99)
    assert pruned.tolist() == [True, False]
    # nothing passes -> best feature still kept
    assert prune_by_significance(np.array([True, True]), s, threshold=2.0).tolist() == [True, False]


def test_measure_inference():
    ds = make_synthetic_dataset(seed=0)
    m = np.zeros(ds.X.shape[1], dtype=bool)
    m[:5] = True
    r = measure_inference("nb", ds.X, ds.y, m, repeats=3)
    assert r["n_features"] == 5 and r["us_per_sample"] > 0 and r["model_bytes"] > 0


def test_silhouette_matches_sklearn_and_order():
    from sklearn.metrics import silhouette_score

    X = np.array([[0.0], [2.0], [10.0], [12.0]])
    y = np.array([0, 0, 1, 1])
    mask = np.array([True])
    assert silhouette_index(X, y, mask) == pytest.approx(silhouette_score(zscore(X), y))
    assert np.isnan(silhouette_index(X, y, np.array([False])))
    close = np.array([[0.0], [1.0], [0.2], [1.2]])
    far = np.array([[0.0], [1.0], [10.0], [11.0]])
    assert silhouette_index(far, y, mask) > silhouette_index(close, y, mask)
