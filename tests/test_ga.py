import math
from itertools import pairwise
from typing import Any

import numpy as np
import pytest

from goodstudy import (
    GAConfig,
    GeneticAlgorithm,
    Vector,
    get_benchmark,
    run_ga,
    sphere,
    sum_objective,
)


@pytest.mark.parametrize("name", ["sphere", "rastrigin"])
def test_continuous_minimize(name: str) -> None:
    spec = get_benchmark(name)
    result = run_ga(spec, bounds=spec.default_bounds, dim=2, seed=42, target_fitness=1e-9)
    assert result.best_fitness < 1e-9
    assert spec(result.best_position) == result.best_fitness
    assert result.converged


@pytest.mark.parametrize("binary", [False, True])
def test_maximize_reproducible(binary: bool) -> None:
    config = GAConfig(seed=42, direction="maximize", bounds=(0, 1), dim=10, binary=binary)
    optimizer = GeneticAlgorithm(sum_objective, config)
    first, second = optimizer.optimize(), optimizer.optimize()
    np.testing.assert_array_equal(first.best_position, second.best_position)
    assert first.history == second.history
    assert first.evaluations == second.evaluations == 80 * 201
    assert first.best_fitness == second.best_fitness
    assert first.best_fitness > 9.99
    if binary:
        assert first.best_fitness == 10
    history = [h.best_fitness for h in first.history]
    assert history == sorted(history)


def test_initial_population_and_seed() -> None:
    for seed in (15, 19):
        population = np.random.default_rng(seed).uniform(-5, 5, (2, 1))
        result = run_ga(sphere, dim=1, pop_size=2, generations=0, seed=seed)
        assert result.evaluations == 2
        assert result.iterations == 0
        assert result.best_fitness == min(map(sphere, population))
        np.testing.assert_array_equal(result.best_position, min(population, key=sphere))


@pytest.mark.parametrize("elitism", [0, 2])
def test_real_mutation_elitism_and_calls(elitism: int) -> None:
    points: list[Vector] = []

    def capture(point: Vector) -> float:
        points.append(point.copy())
        point[:] = math.nan
        return sphere(points[-1])

    result = run_ga(
        capture,
        bounds=([-1, 3], [1, 4]),
        pop_size=5,
        generations=8,
        elitism=elitism,
        seed=31,
        cxpb=0,
        mutpb=1,
        indpb=1,
        mutation_sigma=0.25,
    )
    assert result.evaluations == len(points) == 45
    assert [h.evaluations for h in result.history] == list(range(5, 46, 5))
    assert result.best_fitness == min(map(sphere, points))
    populations = np.array(points).reshape(9, 5, 2)
    assert np.all(populations >= [-1, 3])
    assert np.all(populations <= [1, 4])
    children = populations[1:, elitism:, 1]
    assert np.any((children > 3) & (children < 4) & ~np.isin(children, populations[0, :, 1]))
    if elitism:
        for previous, current in pairwise(populations):
            np.testing.assert_array_equal(current[:2], sorted(previous, key=sphere)[:2])
    history = [h.best_fitness for h in result.history]
    assert history == sorted(history, reverse=True)


def test_single_gene_binary_operators() -> None:
    seen: list[float] = []

    def capture(point: Vector) -> float:
        seen.append(float(point[0]))
        return seen[-1]

    run_ga(capture, dim=1, pop_size=3, binary=True, generations=3, cxpb=1, indpb=1, mutpb=1, seed=2)
    assert set(seen) == {0, 1}
    assert math.isfinite(run_ga(sphere, dim=1, pop_size=2, generations=1, seed=3).best_fitness)


def test_nonfinite_and_recovery() -> None:
    scores = iter([math.nan, math.inf, -math.inf, 1.5, -1.5, math.nan])
    result = run_ga(lambda _: next(scores), pop_size=2, generations=2, seed=2)
    assert result.best_fitness == -1.5
    assert [h.best_fitness for h in result.history] == [math.inf, 1.5, -1.5]
    failed = run_ga(lambda _: math.inf, direction="maximize", generations=1, seed=1)
    assert failed.best_fitness == -math.inf
    assert np.all(np.isfinite(failed.best_position))
    assert not failed.converged


def test_conflicting_options() -> None:
    with pytest.raises(ValueError, match="either"):
        run_ga(sphere, GAConfig(), seed=2)


@pytest.mark.parametrize(
    "options",
    [
        {"pop_size": 1},
        {"pop_size": True},
        {"generations": -1},
        {"elitism": -1},
        {"elitism": 5, "pop_size": 5},
        {"tournament_size": 0},
        {"tournament_size": 81},
        {"tournament_size": 2000, "pop_size": 2000},
        {"pop_size": 1000, "tournament_size": 600},
        {"binary": 1},
        {"binary": True, "bounds": (0, 0.5)},
        {"indpb": -0.1},
        {"mutpb": 1.1},
        {"cxpb": math.nan},
        {"mutation_sigma": -1},
        {"mutation_sigma": math.inf},
    ],
)
def test_invalid_config(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"integer|finite|binary|budget"):
        GAConfig(**options)
