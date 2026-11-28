"""Every registered optimizer must satisfy the contract. Stubs are skipped until implemented."""

import numpy as np
import pytest

from hddfs.data import make_synthetic_dataset
from hddfs.optimizers import OPTIMIZERS


def toy_fitness(mask: np.ndarray) -> float:
    """Lower is better: want exactly the first 5 features on, nothing else."""
    if not mask.any():
        return float("inf")
    target = np.zeros(mask.size, dtype=bool)
    target[:5] = True
    return float((mask != target).sum())


def test_synthetic_dataset_shape():
    ds = make_synthetic_dataset(seed=1)
    assert ds.X.shape == (600, 42)
    assert set(np.unique(ds.y)) == {0, 1}
    assert len(ds.feature_names) == 42
    assert (ds.X >= 0).all()  # SMART-like, non-negative


@pytest.mark.parametrize("name", sorted(OPTIMIZERS))
def test_optimizer_contract(name):
    n_features = 20
    opt = OPTIMIZERS[name](n_agents=20, n_iters=15)
    try:
        res = opt.optimize(toy_fitness, n_features, seed=0)
    except NotImplementedError:
        pytest.skip(f"{name} not implemented yet")

    assert res.best_mask.dtype == bool and res.best_mask.shape == (n_features,)
    assert res.best_mask.any(), "best_mask must never be all-False"
    assert len(res.history) == 15
    assert all(b <= a + 1e-12 for a, b in zip(res.history, res.history[1:])), "history must be non-increasing"
    assert res.n_evals > 0
    assert res.wall_time_s >= 0
    assert res.best_fitness == pytest.approx(toy_fitness(res.best_mask))

    # reproducible
    res2 = OPTIMIZERS[name](n_agents=20, n_iters=15).optimize(toy_fitness, n_features, seed=0)
    assert np.array_equal(res.best_mask, res2.best_mask)
    assert res.best_fitness == res2.best_fitness


def test_random_search_improves_over_nothing():
    res = OPTIMIZERS["random"](n_agents=20, n_iters=15).optimize(toy_fitness, 20, seed=3)
    assert res.best_fitness < toy_fitness(np.ones(20, dtype=bool))
