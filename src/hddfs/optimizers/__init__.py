"""Registry of optimizers. Keys are used by experiments and the contract test."""

from .base import OptimizeResult, Optimizer
from .ga import GeneticAlgorithm
from .gwo import BinaryGWO
from .pso import BinaryPSO
from .random_search import RandomSearch

OPTIMIZERS = {
    "random": RandomSearch,
    "ga": GeneticAlgorithm,
    "gwo": BinaryGWO,
    "pso": BinaryPSO,
}

__all__ = ["OPTIMIZERS", "OptimizeResult", "Optimizer"]
