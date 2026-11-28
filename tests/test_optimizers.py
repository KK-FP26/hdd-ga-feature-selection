"""Each real optimizer must beat random search at the same budget on the synthetic data (fixed seed)."""

import numpy as np
import pytest

from hddfs.data import make_synthetic_dataset
from hddfs.fitness import make_fitness
from hddfs.optimizers import OPTIMIZERS
from hddfs.optimizers.gwo import gwo_minimize


@pytest.fixture(scope="module")
def problem():
    ds = make_synthetic_dataset(seed=0)
    return make_fitness(ds.X, ds.y), ds.X.shape[1]


@pytest.fixture(scope="module")
def random_result(problem):
    f, n = problem
    return OPTIMIZERS["random"](n_agents=30, n_iters=30).optimize(f, n, seed=0)


@pytest.mark.parametrize("name", ["ga", "pso", "gwo"])
def test_beats_random_and_all_features(name, problem, random_result):
    f, n = problem
    res = OPTIMIZERS[name](n_agents=30, n_iters=30).optimize(f, n, seed=0)
    assert res.best_fitness < random_result.best_fitness
    assert res.best_fitness < f(np.ones(n, dtype=bool))
    assert res.n_evals <= 30 * 30


def test_gwo_sphere():
    """Validates the GWO update equations on f1 (Sphere, 30-D, bounds +-100) from the GWO paper."""
    sphere = lambda x: float(np.sum(x**2))  # noqa: E731
    _, best, hist = gwo_minimize(sphere, dim=30, lb=-100, ub=100, n_agents=30, n_iters=500, seed=0)
    rng = np.random.default_rng(0)
    random_best = min(sphere(rng.uniform(-100, 100, 30)) for _ in range(30 * 500))
    assert best < 1e-10
    assert best < random_best
    assert all(b <= a for a, b in zip(hist, hist[1:]))
