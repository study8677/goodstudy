"""Bounded optimization with NumPy."""

from .benchmarks import (
    BENCHMARKS,
    Benchmark,
    ackley,
    get_benchmark,
    list_benchmarks,
    rastrigin,
    rosenbrock,
    sphere,
    sum_objective,
)
from .ga import GAConfig, GeneticAlgorithm, run_ga
from .pso import ParticleSwarmOptimizer, PSOConfig, run_pso
from .types import Bounds, Direction, HistoryEntry, ObjectiveFn, OptimizationResult, Vector

__version__ = "0.1.0"

__all__ = [
    "BENCHMARKS",
    "Benchmark",
    "Bounds",
    "Direction",
    "GAConfig",
    "GeneticAlgorithm",
    "HistoryEntry",
    "ObjectiveFn",
    "OptimizationResult",
    "PSOConfig",
    "ParticleSwarmOptimizer",
    "Vector",
    "__version__",
    "ackley",
    "get_benchmark",
    "list_benchmarks",
    "rastrigin",
    "rosenbrock",
    "run_ga",
    "run_pso",
    "sphere",
    "sum_objective",
]
