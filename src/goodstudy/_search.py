"""Keep objective calls, ranking and best-so-far reporting identical across algorithms."""

import math
from typing import Literal

import numpy as np

from .types import HistoryEntry, ObjectiveFn, OptimizationResult, SearchConfig, Vector


class Search:
    def __init__(self, objective: ObjectiveFn, config: SearchConfig) -> None:
        self.objective = objective
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        self.sign = 1 if config.direction == "minimize" else -1
        self.evaluations = 0
        self.history: list[HistoryEntry] = []
        self.best_cost = math.inf
        self.best_position: Vector

    def evaluate(self, population: Vector) -> Vector:
        """Rank both directions as costs. Never hand out a view of the population."""
        costs = np.empty(len(population), dtype=float)
        for i, position in enumerate(population):
            value = float(self.objective(position.copy()))
            costs[i] = self.sign * value if math.isfinite(value) else math.inf
            if self.evaluations == 0 or costs[i] < self.best_cost:
                self.best_cost = float(costs[i])
                self.best_position = position.copy()
            self.evaluations += 1
        return costs

    def record(self) -> None:
        self.history.append(
            HistoryEntry(len(self.history), self.sign * self.best_cost, self.evaluations)
        )

    def result(self, algorithm: Literal["ga", "pso"]) -> OptimizationResult:
        target = self.config.target_fitness
        return OptimizationResult(
            best_position=self.best_position,
            best_fitness=self.sign * self.best_cost,
            history=tuple(self.history),
            evaluations=self.evaluations,
            converged=target is not None and self.best_cost <= self.sign * float(target),
            seed=self.config.seed if isinstance(self.config.seed, int) else None,
            algorithm=algorithm,
        )
