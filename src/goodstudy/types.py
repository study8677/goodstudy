"""Shared contracts and validation for bounded searches."""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, TypeAlias, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray

Direction: TypeAlias = Literal["minimize", "maximize"]
Vector: TypeAlias = NDArray[np.float64]
ObjectiveFn: TypeAlias = Callable[[Vector], float]
Seed: TypeAlias = int | np.random.Generator | None
_MAX_DIM = 10_000
_MAX_EVALUATIONS = 10_000_000


def integer(name: str, value: int, minimum: int, maximum: int) -> None:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")


def finite(name: str, value: object, minimum: float = -math.inf, maximum: float = math.inf) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not minimum <= value <= maximum
        or abs(value) > sys.float_info.max
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be finite and in [{minimum}, {maximum}]")


def vector(value: ArrayLike, min_dim: int = 1) -> Vector:
    array = np.asarray(value)
    if array.ndim != 1 or array.size < min_dim or array.dtype.kind not in "iuf":
        raise ValueError(f"expected a real vector with dimension >= {min_dim}")
    with np.errstate(over="ignore"):
        result = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError("coordinates must be finite")
    return result


def _endpoint(value: ArrayLike) -> float | tuple[float, ...]:
    array = np.asarray(value)
    if array.ndim > 1 or array.size > _MAX_DIM:
        raise ValueError("bounds must be scalars or vectors of at most 10000 elements")
    numbers = vector(np.atleast_1d(array))
    # Leave room for velocity calculations and fourth powers in Rosenbrock.
    if np.any(np.abs(numbers) > 1e50):
        raise ValueError("bound magnitude exceeds 1e50")
    return float(numbers[0]) if array.ndim == 0 else tuple(map(float, numbers))


@dataclass(frozen=True, slots=True, init=False)
class Bounds:
    lower: float | tuple[float, ...]
    upper: float | tuple[float, ...]

    def __init__(self, lower: ArrayLike, upper: ArrayLike) -> None:
        object.__setattr__(self, "lower", _endpoint(lower))
        object.__setattr__(self, "upper", _endpoint(upper))
        self.arrays(max(np.size(self.lower), np.size(self.upper)))

    def arrays(self, dim: int) -> tuple[Vector, Vector]:
        integer("dim", dim, 1, _MAX_DIM)
        for endpoint in (self.lower, self.upper):
            if isinstance(endpoint, tuple) and len(endpoint) != dim:
                raise ValueError("bounds length must equal dim")
        low = np.broadcast_to(np.asarray(self.lower, dtype=float), (dim,))
        high = np.broadcast_to(np.asarray(self.upper, dtype=float), (dim,))
        if np.any(low >= high):
            raise ValueError("each lower bound must be less than its upper bound")
        return low, high


BoundsLike: TypeAlias = Bounds | tuple[ArrayLike, ArrayLike]


def _bounds(value: object) -> Bounds:
    if isinstance(value, Bounds):
        return value
    if not isinstance(value, tuple) or len(value) != 2:
        raise ValueError("bounds must be a (lower, upper) pair")
    return Bounds(*value)


class SearchOptions(TypedDict, total=False):
    dim: int
    bounds: BoundsLike
    direction: Direction
    seed: Seed
    max_evaluations: int
    target_fitness: float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchConfig:
    dim: int = 2
    bounds: BoundsLike = Bounds(-5, 5)
    direction: Direction = "minimize"
    seed: Seed = None
    max_evaluations: int = 1_000_000
    target_fitness: float | None = None

    def limits(self) -> tuple[Vector, Vector]:
        return _bounds(self.bounds).arrays(self.dim)

    def validate_search(self, size: int, steps: int) -> None:
        object.__setattr__(self, "bounds", _bounds(self.bounds))
        self.limits()
        if self.direction not in ("minimize", "maximize"):
            raise ValueError("direction must be minimize or maximize")
        if self.seed is not None and not isinstance(self.seed, np.random.Generator):
            integer("seed", self.seed, 0, 2**128 - 1)
        if self.target_fitness is not None:
            finite("target_fitness", self.target_fitness)
        integer("max_evaluations", self.max_evaluations, 1, _MAX_EVALUATIONS)
        evaluations = size * (steps + 1)
        if evaluations > self.max_evaluations:
            raise ValueError("search exceeds max_evaluations")
        if size * self.dim > 1_000_000 or evaluations * self.dim > 100_000_000:
            raise ValueError("search exceeds coordinate budget")


def _check_fitness(value: object) -> None:
    # Infinite penalties are meaningful until the first finite evaluation.
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise ValueError("best_fitness must be numeric")
    if isinstance(value, int) and abs(value) > sys.float_info.max:
        raise ValueError("best_fitness exceeds float range")
    if math.isnan(value):
        raise ValueError("best_fitness cannot be NaN")


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    iteration: int
    best_fitness: float
    evaluations: int

    def __post_init__(self) -> None:
        integer("iteration", self.iteration, 0, 100_000)
        integer("evaluations", self.evaluations, self.iteration + 1, _MAX_EVALUATIONS)
        _check_fitness(self.best_fitness)


@dataclass(frozen=True, slots=True, eq=False)
class OptimizationResult:
    best_position: Vector
    best_fitness: float
    history: tuple[HistoryEntry, ...]
    evaluations: int
    converged: bool
    seed: int | None
    algorithm: Literal["pso", "ga"]

    def __post_init__(self) -> None:
        position = vector(self.best_position)
        # An immutable backing buffer also prevents setflags(write=True).
        object.__setattr__(self, "best_position", np.frombuffer(position.tobytes(), dtype=float))
        object.__setattr__(self, "history", tuple(self.history))
        integer("evaluations", self.evaluations, 1, _MAX_EVALUATIONS)
        if self.seed is not None:
            integer("seed", self.seed, 0, 2**128 - 1)
        if type(self.converged) is not bool:
            raise ValueError("converged must be boolean")
        if self.algorithm not in ("pso", "ga"):
            raise ValueError("invalid algorithm")
        _check_fitness(self.best_fitness)
        if self.converged and not math.isfinite(self.best_fitness):
            raise ValueError("convergence requires finite fitness")
        previous = 0
        for index, entry in enumerate(self.history):
            if entry.iteration != index or entry.evaluations <= previous:
                raise ValueError("inconsistent history order")
            previous = entry.evaluations
        if previous != self.evaluations or self.history[-1].best_fitness != self.best_fitness:
            raise ValueError("result must match the final history entry")

    @property
    def iterations(self) -> int:
        return len(self.history) - 1
