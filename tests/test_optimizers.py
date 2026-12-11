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


@pytest.mark.parametrize("selection", ["uniform", "tournament", "rank", "roulette"])
@pytest.mark.parametrize("crossover_type", ["two_point", "one_point", "scattered"])
@pytest.mark.parametrize("replacement", ["mu_plus_lambda", "pairwise", "generational"])
def test_ga_variants_contract(problem, selection, crossover_type, replacement):
    f, n = problem
    opt = OPTIMIZERS["ga"](
        n_agents=20,
        n_iters=15,
        selection=selection,
        crossover_type=crossover_type,
        replacement=replacement,
        patience=5,
        tol=1e-6,
    )
    res = opt.optimize(f, n, seed=0)
    assert res.best_mask.dtype == bool and res.best_mask.shape == (n,)
    assert res.best_mask.any()
    assert len(res.history) == 15
    assert all(b <= a + 1e-12 for a, b in zip(res.history, res.history[1:]))
    assert res.best_fitness == pytest.approx(f(res.best_mask))


def test_ga_early_stopping_reduces_evals(problem):
    f, n = problem
    full = OPTIMIZERS["ga"](n_agents=20, n_iters=40, patience=None).optimize(f, n, seed=0)
    early = OPTIMIZERS["ga"](n_agents=20, n_iters=40, patience=2, tol=1e-2).optimize(f, n, seed=0)
    assert len(early.history) == 40
    assert early.n_evals <= full.n_evals
    assert early.n_evals < 20 * 40
