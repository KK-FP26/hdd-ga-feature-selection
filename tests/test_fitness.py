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
