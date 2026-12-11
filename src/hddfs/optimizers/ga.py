"""Genetic Algorithm for feature selection (the case-study paper's tier 1, Section 2.2).

Chromosome: one bit per feature (1 = keep). Initial population: random bit strings. One generation:

    1. selection   pick parent pairs (uniform random, tournament, rank, or roulette)
    2. crossover   with probability `crossover_rate`, recombine via two_point, one_point, or scattered
    3. mutation    flip each bit with probability `mutation_rate` (default 1 / n_features)
    4. repair      an all-zero child gets one random bit switched on
    5. survival    mu_plus_lambda (pool 200 -> top 100), pairwise (replace parent if better), or generational

Default settings preserve the original replication baseline (uniform pairing, two-point crossover 0.8,
mutation 1/n_features, mu_plus_lambda survival, fixed n_iters without early stopping). Optional parameters
(`patience`, `tol`, `selection`, `replacement`, `crossover_type`) model the unstated GA choices in the paper.
"""

from __future__ import annotations

import time

import numpy as np

from .base import DEFAULT_N_AGENTS, DEFAULT_N_ITERS, FitnessFn, OptimizeResult, repair_mask

SELECTION_MODES = ("uniform", "tournament", "rank", "roulette")
CROSSOVER_TYPES = ("two_point", "one_point", "scattered")
REPLACEMENT_MODES = ("mu_plus_lambda", "pairwise", "generational")


class GeneticAlgorithm:
    name = "ga"

    def __init__(
        self,
        n_agents: int = DEFAULT_N_AGENTS,
        n_iters: int = DEFAULT_N_ITERS,
        crossover_rate: float = 0.8,
        mutation_rate: float | None = None,
        init_prob: float = 0.5,
        selection: str = "uniform",
        crossover_type: str = "two_point",
        replacement: str = "mu_plus_lambda",
        tournament_k: int = 3,
        patience: int | None = None,
        tol: float = 0.0,
    ) -> None:
        if selection not in SELECTION_MODES:
            raise ValueError(f"unknown selection {selection!r}; expected one of {SELECTION_MODES}")
        if crossover_type not in CROSSOVER_TYPES:
            raise ValueError(f"unknown crossover_type {crossover_type!r}; expected one of {CROSSOVER_TYPES}")
        if replacement not in REPLACEMENT_MODES:
            raise ValueError(f"unknown replacement {replacement!r}; expected one of {REPLACEMENT_MODES}")
        if patience is not None and patience < 1:
            raise ValueError("patience must be >= 1 when set")
        self.n_agents = n_agents
        self.n_iters = n_iters
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.init_prob = init_prob
        self.selection = selection
        self.crossover_type = crossover_type
        self.replacement = replacement
        self.tournament_k = tournament_k
        self.patience = patience
        self.tol = tol

    def _select_parents(self, fits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Return indices of `n_agents` parents ordered into consecutive pairs."""
        n = len(fits)
        if self.selection == "uniform":
            return rng.permutation(n)
        if self.selection == "tournament":
            k = min(self.tournament_k, n)
            cands = rng.integers(0, n, size=(n, k))
            winners = np.argmin(fits[cands], axis=1)
            return cands[np.arange(n), winners]
        if self.selection == "rank":
            ranks = np.empty(n, dtype=float)
            ranks[np.argsort(fits, kind="stable")] = np.arange(n, 0, -1, dtype=float)
            probs = ranks / ranks.sum()
            return rng.choice(n, size=n, replace=True, p=probs)
        # roulette: shift/invert finite fitness values (smaller fitness -> larger weight)
        finite = np.isfinite(fits)
        if not finite.any():
            return rng.integers(0, n, size=n)
        max_fin = float(fits[finite].max())
        weights = np.where(finite, max_fin - fits, 0.0)
        weights = weights + (weights.max() * 1e-6 if weights.max() > 0 else 1.0)
        probs = weights / weights.sum()
        return rng.choice(n, size=n, replace=True, p=probs)

    def _crossover_pair(
        self, p1: np.ndarray, p2: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        a, b = p1.copy(), p2.copy()
        d = a.size
        if rng.random() >= self.crossover_rate or d < 2:
            return a, b
        if self.crossover_type == "one_point":
            cut = int(rng.integers(1, d))
            a[cut:], b[cut:] = p2[cut:], p1[cut:]
        elif self.crossover_type == "two_point" and d > 2:
            i, j = np.sort(rng.choice(np.arange(1, d), size=2, replace=False))
            a[i:j], b[i:j] = p2[i:j], p1[i:j]
        else:  # scattered (uniform) or two_point fallback when d == 2
            swap = rng.random(d) < 0.5
            a[swap], b[swap] = p2[swap], p1[swap]
        return a, b

    def _offspring(self, pop: np.ndarray, order: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        n, d = pop.shape
        p_mut = self.mutation_rate if self.mutation_rate is not None else 1.0 / d
        children = []
        for k in range(0, n - 1, 2):
            a, b = self._crossover_pair(pop[order[k]], pop[order[k + 1]], rng)
            children += [a, b]
        if n % 2:  # odd population: last one is only mutated
            children.append(pop[order[-1]].copy())
        children_arr = np.array(children)
        children_arr ^= rng.random(children_arr.shape) < p_mut
        return np.array([repair_mask(c, rng) for c in children_arr])

    def _survive(
        self,
        pop: np.ndarray,
        fits: np.ndarray,
        kids: np.ndarray,
        kid_fits: np.ndarray,
        order: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.replacement == "mu_plus_lambda":
            pool, pool_fits = np.vstack([pop, kids]), np.concatenate([fits, kid_fits])
            keep = np.argsort(pool_fits, kind="stable")[: self.n_agents]
            return pool[keep], pool_fits[keep]
        if self.replacement == "pairwise":
            # Replace parent only when child improves; use parent slots when uniform (1-to-1) else row-wise
            slots = order if self.selection == "uniform" else np.arange(self.n_agents)
            new_pop, new_fits = pop.copy(), fits.copy()
            better = kid_fits < new_fits[slots]
            new_pop[slots[better]] = kids[better]
            new_fits[slots[better]] = kid_fits[better]
            return new_pop, new_fits
        # generational: keep single best elite + n_agents - 1 best children
        elite_idx = int(np.argmin(fits))
        kid_order = np.argsort(kid_fits, kind="stable")[: self.n_agents - 1]
        new_pop = np.vstack([pop[elite_idx : elite_idx + 1], kids[kid_order]])
        new_fits = np.concatenate([fits[elite_idx : elite_idx + 1], kid_fits[kid_order]])
        return new_pop, new_fits

    def optimize(self, fitness_fn: FitnessFn, n_features: int, seed: int = 0) -> OptimizeResult:
        """Generation 0 evaluates the random population; each later one breeds n_agents children."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)

        pop = rng.random((self.n_agents, n_features)) < self.init_prob
        pop = np.array([repair_mask(m, rng) for m in pop])
        fits = np.array([fitness_fn(m) for m in pop], dtype=float)
        n_evals = self.n_agents

        best_idx = int(np.argmin(fits))
        best_mask, best_fit = pop[best_idx].copy(), float(fits[best_idx])
        history = [best_fit]
        stall = 0

        for _ in range(self.n_iters - 1):
            order = self._select_parents(fits, rng)
            kids = self._offspring(pop, order, rng)
            kid_fits = np.array([fitness_fn(m) for m in kids], dtype=float)
            n_evals += len(kids)
            pop, fits = self._survive(pop, fits, kids, kid_fits, order)

            gen_best_idx = int(np.argmin(fits))
            gen_best_fit = float(fits[gen_best_idx])
            improved = (best_fit - gen_best_fit) > self.tol
            if gen_best_fit < best_fit:
                best_fit = gen_best_fit
                best_mask = pop[gen_best_idx].copy()
            history.append(best_fit)

            stall = 0 if improved else stall + 1
            if self.patience is not None and stall >= self.patience:
                history.extend([best_fit] * (self.n_iters - len(history)))
                break

        return OptimizeResult(best_mask, best_fit, history, n_evals, time.perf_counter() - t0)
