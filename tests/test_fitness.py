import numpy as np
import pytest

from hddfs.data import make_synthetic_dataset
from hddfs.fitness import compactness_separability, make_fitness


def test_toy_pencil_and_paper():
    # 1-D, already-scaled values. class 0: {0, 2}, centroid 1, compactness 1.
    # class 1: {9, 11}, centroid 10, compactness 1. separability |10 - 1| = 9. ratio = 1 / 9.
    Z = np.array([[0.0], [2.0], [9.0], [11.0]])
    y = np.array([0, 0, 1, 1])
    compact, sep = compactness_separability(Z, y)
    assert compact == pytest.approx(1.0)
    assert sep == pytest.approx(9.0)


def test_toy_through_make_fitness_is_scale_invariant():
    X = np.array([[0.0], [2.0], [9.0], [11.0]])
    y = np.array([0, 0, 1, 1])
    f = make_fitness(X, y)
    g = make_fitness(X * 1000 + 7, y)  # z-scoring removes scale and offset
    assert f(np.array([True])) == pytest.approx(1 / 9)
    assert g(np.array([True])) == pytest.approx(1 / 9)


def test_rules():
    ds = make_synthetic_dataset(seed=0)
    X0, y0 = ds.X.copy(), ds.y.copy()
    f = make_fitness(ds.X, ds.y)
    mask = np.zeros(ds.X.shape[1], dtype=bool)
    assert f(mask) == float("inf")
    mask[:3] = True
    m0 = mask.copy()
    assert f(mask) == f(mask)  # deterministic
    assert np.array_equal(ds.X, X0) and np.array_equal(ds.y, y0) and np.array_equal(mask, m0)


def test_informative_beats_all_and_noise():
    ds = make_synthetic_dataset(seed=0)
    f = make_fitness(ds.X, ds.y)
    n = ds.X.shape[1]
    informative = np.zeros(n, dtype=bool)
    informative[: ds.meta["n_informative"]] = True
    noise = ~informative
    assert f(informative) < f(np.ones(n, dtype=bool)) < f(noise)


def test_wrapper_matches_sklearn_naive_bayes():
    from sklearn.model_selection import StratifiedKFold

    from hddfs.fitness import make_wrapper_fitness
    from hddfs.models import make_model

    ds = make_synthetic_dataset(seed=2)
    X, y = ds.X, ds.y
    rng = np.random.default_rng(0)
    f = make_wrapper_fitness(X, y, alpha=1.0)  # alpha = 1: pure balanced error, no size penalty
    for _ in range(5):
        mask = rng.random(X.shape[1]) < 0.4
        errs = []
        for tr, va in StratifiedKFold(3, shuffle=True, random_state=0).split(X, y):
            pred = make_model("nb").fit(X[tr][:, mask], y[tr]).predict(X[va][:, mask])
            fdr = pred[y[va] == 1].mean()
            fpr = pred[y[va] == 0].mean()
            errs.append(1 - (fdr + 1 - fpr) / 2)
        assert f(mask) == pytest.approx(np.mean(errs), abs=1e-12)


def test_wrapper_rules():
    from hddfs.fitness import make_wrapper_fitness

    ds = make_synthetic_dataset(seed=0)
    X0 = ds.X.copy()
    f = make_wrapper_fitness(ds.X, ds.y)
    n = ds.X.shape[1]
    assert f(np.zeros(n, dtype=bool)) == float("inf")
    informative = np.zeros(n, dtype=bool)
    informative[: ds.meta["n_informative"]] = True
    assert f(informative) < f(~informative)
    assert f(informative) < f(np.ones(n, dtype=bool))  # size penalty + noise features
    assert f(informative) == f(informative)
    assert np.array_equal(ds.X, X0)


def test_rf_wrapper_rules():
    from hddfs.fitness import make_rf_wrapper_fitness
    from sklearn.ensemble import RandomForestClassifier

    ds = make_synthetic_dataset(n_samples=200, n_features=12, n_informative=4, seed=0)
    X0 = ds.X.copy()
    f = make_rf_wrapper_fitness(ds.X, ds.y, n_estimators=40, max_depth=6, seed=0)
    n = ds.X.shape[1]
    assert f(np.zeros(n, dtype=bool)) == float("inf")
    informative = np.zeros(n, dtype=bool)
    informative[:4] = True
    assert f(informative) < f(~informative)
    assert f(informative) == f(informative)
    assert np.array_equal(ds.X, X0)

    rf = RandomForestClassifier(
        n_estimators=40, max_depth=6, oob_score=True, random_state=0, n_jobs=1
    ).fit(ds.X[:, informative], ds.y)
    prob = rf.oob_decision_function_[:, 1]
    valid = ~np.isnan(prob)
    pred = prob > 0.5
    failed, healthy = (ds.y == 1) & valid, (ds.y == 0) & valid
    expected_error = 1 - (pred[failed].mean() + 1 - pred[healthy].mean()) / 2
    expected = 0.99 * expected_error + 0.01 * informative.sum() / ds.X.shape[1]
    assert f(informative) == pytest.approx(expected)


def test_rf_wrapper_requires_binary_failure_labels():
    from hddfs.fitness import make_rf_wrapper_fitness

    with pytest.raises(ValueError, match="labels 0 .* and 1"):
        make_rf_wrapper_fitness(np.ones((4, 2)), np.array([0, 0, 0, 2]))
