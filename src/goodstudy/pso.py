"""Particle swarm optimization with synchronous or sequential updates."""

import math
from dataclasses import dataclass
from typing import Literal, TypeAlias, Unpack

import numpy as np

from ._search import Search
from .types import (
    ObjectiveFn,
    OptimizationResult,
    SearchConfig,
    SearchOptions,
    Vector,
    finite,
    integer,
)

UpdateMode: TypeAlias = Literal["sync", "async"]
Boundary: TypeAlias = Literal["clip", "reflect"]


@dataclass(frozen=True, slots=True, kw_only=True)
class PSOConfig(SearchConfig):
    particle_count: int = 40
    max_iter: int = 200
    w: float = 0.7
    w_end: float | None = None
    c1: float = 1.5
    c2: float = 1.5
    max_velocity_ratio: float = 0.2
    update_mode: UpdateMode = "sync"
    boundary: Boundary = "clip"

    def __post_init__(self) -> None:
        integer("particle_count", self.particle_count, 1, 100_000)
        integer("max_iter", self.max_iter, 0, 100_000)
        self.validate_search(self.particle_count, self.max_iter)
        for name, value in (("w", self.w), ("c1", self.c1), ("c2", self.c2)):
            finite(name, value, 0, 1e6)
        if self.w_end is not None:
            finite("w_end", self.w_end, 0, self.w)
        finite("max_velocity_ratio", self.max_velocity_ratio, 0, 1)
        if self.max_velocity_ratio == 0:
            raise ValueError("max_velocity_ratio must be positive")
        if self.update_mode not in ("sync", "async"):
            raise ValueError("update_mode must be sync or async")
        if self.boundary not in ("clip", "reflect"):
            raise ValueError("boundary must be clip or reflect")

    def inertia(self, step: int) -> float:
        """Return the inertia weight for a zero-based iteration step."""
        if self.max_iter == 0:
            raise ValueError("no valid step when max_iter is zero")
        integer("step", step, 0, self.max_iter - 1)
        if self.w_end is None or self.max_iter == 1:
            return self.w
        return self.w + (self.w_end - self.w) * (step / (self.max_iter - 1))


def _move(
    position: Vector, velocity: Vector, low: Vector, high: Vector, boundary: Boundary
) -> None:
    position += velocity
    if boundary == "reflect":
        # A step is at most one box width, so only one collision is possible per axis.
        hit = (position < low) | (position > high)
        position[:] = np.where(hit, 2 * np.clip(position, low, high) - position, position)
        velocity[hit] *= -0.5
    np.clip(position, low, high, out=position)


@dataclass(frozen=True, slots=True)
class ParticleSwarmOptimizer:
    objective: ObjectiveFn
    config: PSOConfig = PSOConfig()

    def optimize(self) -> OptimizationResult:
        cfg = self.config
        search = Search(self.objective, cfg)
        low, high = cfg.limits()
        limit = (high - low) * cfg.max_velocity_ratio
        shape = (cfg.particle_count, cfg.dim)
        positions = search.rng.uniform(low, high, shape)
        velocities = search.rng.uniform(-limit, limit, shape)
        personal = positions.copy()
        costs = search.evaluate(positions)
        search.record()

        # A full batch shares a fixed global best. Single-row batches see earlier improvements.
        batch = cfg.particle_count if cfg.update_mode == "sync" else 1
        for step in range(cfg.max_iter):
            inertia = cfg.inertia(step)
            cognitive, social = search.rng.random((2, *shape))
            for start in range(0, cfg.particle_count, batch):
                rows = slice(start, start + batch)
                x, v = positions[rows], velocities[rows]
                best, scores = personal[rows], costs[rows]
                v *= inertia
                # Invalid evaluations must never attract this particle or its neighbors.
                if math.isfinite(search.best_cost):
                    r1, r2 = cognitive[rows], social[rows]
                    r1[~np.isfinite(scores)] = 0
                    v += cfg.c1 * r1 * (best - x) + cfg.c2 * r2 * (search.best_position - x)
                np.clip(v, -limit, limit, out=v)
                _move(x, v, low, high, cfg.boundary)
                current = search.evaluate(x)
                improved = current < scores
                best[improved] = x[improved]
                scores[improved] = current[improved]
            search.record()
        return search.result("pso")


class _Options(SearchOptions, total=False):
    particle_count: int
    max_iter: int
    w: float
    w_end: float | None
    c1: float
    c2: float
    max_velocity_ratio: float
    update_mode: UpdateMode
    boundary: Boundary


def run_pso(
    objective: ObjectiveFn, config: PSOConfig | None = None, **options: Unpack[_Options]
) -> OptimizationResult:
    if config is not None and options:
        raise ValueError("pass either config or keyword options")
    return ParticleSwarmOptimizer(objective, config or PSOConfig(**options)).optimize()
