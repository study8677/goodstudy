import math
from typing import Any

import numpy as np
import pytest

from goodstudy import (
    ParticleSwarmOptimizer,
    PSOConfig,
    Vector,
    get_benchmark,
    run_pso,
    sphere,
    sum_objective,
)
from goodstudy.pso import UpdateMode, _move


@pytest.mark.parametrize(
    ("name", "dim", "threshold"),
    [
        ("sphere", 2, 1e-10),
        ("sphere", 5, 1e-9),
        ("rosenbrock", 2, 1e-7),
        ("rosenbrock", 5, 1.0),
        ("rastrigin", 2, 1e-8),
        ("ackley", 2, 1e-7),
    ],
)
def test_minimize(name: str, dim: int, threshold: float) -> None:
    spec = get_benchmark(name)
    result = run_pso(spec, bounds=spec.default_bounds, dim=dim, seed=42, target_fitness=threshold)
    assert result.best_fitness < threshold
    assert result.converged
    assert result.best_fitness == spec(result.best_position)
    history = [h.best_fitness for h in result.history]
    assert history == sorted(history, reverse=True)
    assert history[-1] < history[0]


@pytest.mark.parametrize("steps", [0, 1, 5])
def test_initial_and_final_evaluations(steps: int) -> None:
    points: list[Vector] = []

    def objective(x: Vector) -> float:
        points.append(x.copy())
        x[:] = math.nan
        return -float(len(points))

    result = run_pso(objective, particle_count=4, seed=13, dim=1, max_iter=steps)
    assert result.evaluations == len(points) == 4 * (steps + 1)
    assert result.iterations == steps
    assert [h.evaluations for h in result.history] == list(range(4, len(points) + 1, 4))
    assert result.best_fitness == -len(points)
    np.testing.assert_array_equal(result.best_position, points[-1])
    np.testing.assert_array_equal(points[:4], np.random.default_rng(13).uniform(-5, 5, (4, 1)))
    assert np.all(np.isfinite(points))


def test_inertia_schedule() -> None:
    assert PSOConfig(max_iter=1, w=0.8, w_end=0.2).inertia(0) == 0.8
    assert PSOConfig(max_iter=3, w=0.8).inertia(2) == 0.8
    config = PSOConfig(max_iter=3, w=0.8, w_end=0.2)
    assert [config.inertia(i) for i in range(3)] == pytest.approx([0.8, 0.5, 0.2])


@pytest.mark.parametrize("step", [-1, 3, 4, False, True, 1.0, "1"])
@pytest.mark.parametrize("w_end", [None, 0.2])
def test_invalid_inertia_step(step: Any, w_end: float | None) -> None:
    config = PSOConfig(max_iter=3, w_end=w_end)
    with pytest.raises(ValueError, match="step"):
        config.inertia(step)


def test_no_inertia_steps_for_zero_iterations() -> None:
    config = PSOConfig(max_iter=0)
    with pytest.raises(ValueError, match="step"):
        config.inertia(0)


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_modes_repeat_and_clamp(mode: UpdateMode) -> None:
    points: list[Vector] = []

    def capture(x: Vector) -> float:
        points.append(x)
        return sphere(x)

    config = PSOConfig(
        particle_count=9,
        dim=2,
        bounds=([-4, 2], [-3, 5]),
        w=2,
        w_end=0.5,
        c1=3,
        c2=3,
        max_iter=40,
        max_velocity_ratio=0.15,
        update_mode=mode,
        boundary="reflect",
        seed=54,
    )
    optimizer = ParticleSwarmOptimizer(capture, config)
    a = optimizer.optimize()
    b = optimizer.optimize()
    np.testing.assert_array_equal(a.best_position, b.best_position)
    assert a.history == b.history
    path = np.array(points[: a.evaluations]).reshape(-1, 9, 2)
    low, high = config.limits()
    assert np.all((path >= low) & (path <= high))
    assert np.all(np.abs(np.diff(path, axis=0)) <= (high - low) * 0.15 + 1e-14)


def test_async_uses_improvements_in_same_step() -> None:
    def trace(mode: UpdateMode) -> list[Vector]:
        points: list[Vector] = []

        def improving(x: Vector) -> float:
            points.append(x)
            return -len(points)

        run_pso(
            improving,
            seed=2,
            particle_count=2,
            dim=1,
            max_iter=1,
            update_mode=mode,
            w=0,
            c1=0,
            c2=0.5,
            max_velocity_ratio=1,
        )
        return points

    sync, sequential = trace("sync"), trace("async")
    np.testing.assert_array_equal(sync[:3], sequential[:3])
    np.testing.assert_array_equal(sync[1], sync[3])
    assert not np.array_equal(sequential[1], sequential[3])


def test_boundary_strategies() -> None:
    for boundary in ("clip", "reflect"):
        x = np.array([0.1, 0.9, 0.5])
        v = np.array([-0.2, 0.3, 0.1])
        _move(x, v, np.zeros(3), np.ones(3), boundary)
        if boundary == "clip":
            np.testing.assert_array_equal(x, [0, 1, 0.6])
        else:
            np.testing.assert_allclose(x, [0.1, 0.8, 0.6])
            np.testing.assert_allclose(v, [0.1, -0.15, 0.1])


def test_maximize_and_invalid_fitness_recovery() -> None:
    scores = iter([math.nan, -math.inf, math.inf, 2.5, 1.0])
    result = run_pso(
        lambda _: next(scores), particle_count=1, max_iter=4, direction="maximize", seed=5
    )
    assert result.best_fitness == 2.5
    assert result.history[0].best_fitness == -math.inf
    assert np.all(np.isfinite(result.best_position))
    failed = run_pso(lambda _: math.nan, seed=1, max_iter=1, target_fitness=0)
    assert failed.best_fitness == math.inf
    assert not failed.converged
    assert np.all(np.isfinite(failed.best_position))
    result = run_pso(
        sum_objective, dim=3, direction="maximize", bounds=(0, 1), seed=41, target_fitness=3
    )
    assert result.converged
    assert result.best_fitness == 3


def test_different_seeds_and_conflicting_options() -> None:
    assert (
        run_pso(sphere, seed=1, max_iter=0).best_fitness
        != run_pso(sphere, seed=2, max_iter=0).best_fitness
    )
    with pytest.raises(ValueError, match="either"):
        run_pso(sphere, PSOConfig(), seed=2)


@pytest.mark.parametrize(
    "options",
    [
        {"particle_count": 0},
        {"particle_count": 1.2},
        {"max_iter": -1},
        {"max_iter": True},
        {"max_iter": 100001},
        {"w": math.nan},
        {"w": True},
        {"w_end": 1},
        {"c1": math.inf},
        {"c2": -1},
        {"max_velocity_ratio": 0},
        {"max_velocity_ratio": 1.1},
        {"update_mode": "unknown"},
        {"boundary": "wrap"},
    ],
)
def test_invalid_config(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"integer|finite|ratio|mode|boundary"):
        PSOConfig(**options)


def test_invalid_fitness_cannot_attract_particles() -> None:
    def trajectory(learning: float) -> list[Vector]:
        points: list[Vector] = []

        def invalid(point: Vector) -> float:
            points.append(point)
            return math.nan

        run_pso(invalid, dim=1, particle_count=3, max_iter=3, seed=7, c1=learning, c2=learning)
        return points

    np.testing.assert_array_equal(trajectory(1.5), trajectory(0))
