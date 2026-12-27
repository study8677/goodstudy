"""N-dimensional benchmark objectives and their recommended search domains."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
from numpy.typing import ArrayLike

from .types import Bounds, Direction, ObjectiveFn, Vector, finite, integer, vector


def _point(x: ArrayLike, min_dim: int = 1) -> Vector:
    point = vector(x, min_dim)
    if np.any(np.abs(point) > 1e50):
        raise ValueError("benchmark coordinate magnitude exceeds 1e50")
    return point


def sphere(x: ArrayLike) -> float:
    point = _point(x)
    return float(point @ point)


def rosenbrock(x: ArrayLike, a: float = 1.0, b: float = 100.0) -> float:
    point = _point(x, 2)
    finite("a", a, -1e50, 1e50)
    finite("b", b, 0, 1e50)
    left = point[:-1]
    return float(np.sum((a - left) ** 2 + b * (point[1:] - left**2) ** 2))


def rastrigin(x: ArrayLike, a: float = 10.0) -> float:
    point = _point(x)
    finite("a", a, 0, 1e50)
    return float(np.sum(point**2 + a * (1 - np.cos(2 * np.pi * point))))


def ackley(x: ArrayLike) -> float:
    point = _point(x)
    radius = math.sqrt(float(np.mean(point**2)))
    cosine = float(np.mean(np.cos(2 * np.pi * point)))
    return -20 * math.expm1(-0.2 * radius) - math.e * math.expm1(cosine - 1)


def sum_objective(x: ArrayLike) -> float:
    return float(np.sum(_point(x)))


@dataclass(frozen=True, slots=True)
class Benchmark:
    name: str
    function: ObjectiveFn
    default_bounds: Bounds
    min_dim: int
    optimum_fitness: float | None
    description: str
    direction: Direction = "minimize"

    def __call__(self, x: Vector) -> float:
        return self.function(x)

    def optimum(self, dim: int) -> float:
        integer("dim", dim, self.min_dim, 10_000)
        return float(dim) if self.optimum_fitness is None else self.optimum_fitness


BENCHMARKS: Mapping[str, Benchmark] = MappingProxyType(
    {
        spec.name: spec
        for spec in (
            Benchmark("sphere", sphere, Bounds(-5.12, 5.12), 1, 0, "Sum of squares"),
            Benchmark("rosenbrock", rosenbrock, Bounds(-2, 2), 2, 0, "Curved valley"),
            Benchmark("rastrigin", rastrigin, Bounds(-5.12, 5.12), 1, 0, "Periodic landscape"),
            Benchmark("ackley", ackley, Bounds(-32.768, 32.768), 1, 0, "Multimodal exponential"),
            Benchmark("sum", sum_objective, Bounds(0, 1), 1, None, "Sum of genes", "maximize"),
        )
    }
)


def get_benchmark(name: str) -> Benchmark:
    try:
        return BENCHMARKS[name.lower()]
    except KeyError as error:
        raise ValueError(f"unknown benchmark: {name}") from error


def list_benchmarks() -> tuple[str, ...]:
    return tuple(BENCHMARKS)
