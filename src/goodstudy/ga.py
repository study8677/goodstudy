"""Tournament selection, blend crossover and bounded Gaussian mutation."""

from dataclasses import dataclass
from typing import Unpack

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


@dataclass(frozen=True, slots=True, kw_only=True)
class GAConfig(SearchConfig):
    pop_size: int = 80
    generations: int = 200
    tournament_size: int = 2
    elitism: int = 1
    cxpb: float = 0.8
    mutpb: float = 0.3
    indpb: float = 0.2
    mutation_sigma: float = 0.1
    binary: bool = False

    def __post_init__(self) -> None:
        integer("pop_size", self.pop_size, 2, 100_000)
        integer("generations", self.generations, 0, 100_000)
        self.validate_search(self.pop_size, self.generations)
        integer("tournament_size", self.tournament_size, 1, self.pop_size)
        integer("elitism", self.elitism, 0, self.pop_size - 1)
        if self.pop_size * self.tournament_size > 1_000_000 or (
            self.pop_size * self.tournament_size * self.generations > 100_000_000
        ):
            raise ValueError("search exceeds tournament budget")
        for name, probability in (
            ("cxpb", self.cxpb),
            ("mutpb", self.mutpb),
            ("indpb", self.indpb),
        ):
            finite(name, probability, 0, 1)
        finite("mutation_sigma", self.mutation_sigma, 0, 1e50)
        if type(self.binary) is not bool:
            raise ValueError("binary must be boolean")
        if self.binary:
            low, high = self.limits()
            if np.any(low > 0) or np.any(high < 1):
                raise ValueError("binary bounds must contain 0 and 1")


@dataclass(frozen=True, slots=True)
class GeneticAlgorithm:
    objective: ObjectiveFn
    config: GAConfig = GAConfig()

    def _offspring(self, population: Vector, costs: Vector, rng: np.random.Generator) -> Vector:
        cfg = self.config
        count = cfg.pop_size - cfg.elitism
        # Two independent tournaments per child, sampled with replacement.
        draws = rng.integers(cfg.pop_size, size=(2, count, cfg.tournament_size))
        winners = np.argmin(costs[draws], axis=2, keepdims=True)
        parents: Vector = population[np.take_along_axis(draws, winners, axis=2)[:, :, 0]]
        first, second = parents[0], parents[1]
        cross = rng.random((count, 1)) < cfg.cxpb
        mutate = (rng.random((count, 1)) < cfg.mutpb) & (rng.random(first.shape) < cfg.indpb)
        offspring = np.array(first, dtype=np.float64, copy=True)
        if cfg.binary:
            np.copyto(offspring, second, where=cross & (rng.random(first.shape) < 0.5))
            offspring[mutate] = 1 - offspring[mutate]
        else:
            # BLX-0.25 extends each parent interval by one quarter on either side.
            weights = rng.uniform(-0.25, 1.25, first.shape)
            np.copyto(offspring, first + weights * (second - first), where=cross)
            offspring[mutate] += rng.normal(0, cfg.mutation_sigma, np.count_nonzero(mutate))
        return offspring

    def optimize(self) -> OptimizationResult:
        cfg = self.config
        search = Search(self.objective, cfg)
        shape = (cfg.pop_size, cfg.dim)
        low, high = cfg.limits()
        if cfg.binary:
            population = search.rng.integers(2, size=shape).astype(float)
        else:
            population = search.rng.uniform(low, high, size=shape)
        costs = search.evaluate(population)
        search.record()
        for _ in range(cfg.generations):
            elites = population[np.argsort(costs, kind="stable")[: cfg.elitism]]
            children = self._offspring(population, costs, search.rng)
            np.clip(children, low, high, out=children)
            population = np.concatenate((elites, children))
            costs = search.evaluate(population)
            search.record()
        return search.result("ga")


class _Options(SearchOptions, total=False):
    pop_size: int
    generations: int
    tournament_size: int
    elitism: int
    cxpb: float
    mutpb: float
    indpb: float
    mutation_sigma: float
    binary: bool


def run_ga(
    objective: ObjectiveFn, config: GAConfig | None = None, **options: Unpack[_Options]
) -> OptimizationResult:
    if config is not None and options:
        raise ValueError("pass either config or keyword options")
    return GeneticAlgorithm(objective, config or GAConfig(**options)).optimize()
