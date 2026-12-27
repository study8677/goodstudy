import math
import random
from dataclasses import FrozenInstanceError, replace
from typing import Any

import numpy as np
import pytest

from goodstudy import (
    Bounds,
    GAConfig,
    HistoryEntry,
    OptimizationResult,
    PSOConfig,
    run_ga,
    run_pso,
    sphere,
)


def test_bounds_broadcast_and_ownership() -> None:
    upper = np.array([1.0, 3.0])
    bounds = Bounds(-1, upper)
    cfg = PSOConfig(bounds=(-1, upper))
    upper[:] = 0
    assert cfg.bounds == bounds
    low, high = bounds.arrays(2)
    np.testing.assert_array_equal(low, [-1, -1])
    np.testing.assert_array_equal(high, [1, 3])
    with pytest.raises(FrozenInstanceError):
        setattr(bounds, "lower", 0)  # noqa: B010
    with pytest.raises(ValueError, match="length"):
        bounds.arrays(1)


@pytest.mark.parametrize(
    ("lower", "upper"),
    [
        (1, 1),
        (3, 2),
        (0, math.inf),
        (math.nan, 1),
        (False, True),
        ("0", 1),
        (1e70, 1e71),
        ([1], [2, 3]),
        ([[1]], 2),
        ([], 1),
        ([1, 3], [2, 2]),
    ],
)
def test_invalid_bounds(lower: Any, upper: Any) -> None:
    with pytest.raises(ValueError, match=r"bound|vector|finite"):
        Bounds(lower, upper)


@pytest.mark.parametrize(
    "options",
    [
        {"dim": 0},
        {"dim": True},
        {"dim": 1.5},
        {"dim": 10_001},
        {"bounds": ()},
        {"bounds": (0, [1])},
        {"direction": "up"},
        {"seed": False},
        {"seed": -1},
        {"seed": 2**128},
        {"target_fitness": math.nan},
        {"target_fitness": 10**400},
        {"max_evaluations": 0},
        {"max_evaluations": 10_000_001},
        {"max_evaluations": 30},
        {"dim": 10_000, "particle_count": 101},
        {"dim": 1000, "max_iter": 3000},
    ],
)
def test_bad_search(options: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"dim|bound|direction|seed|fitness|evaluations|budget"):
        PSOConfig(**options)


def test_result_snapshots_and_validation() -> None:
    point = np.ones(2)
    entry = HistoryEntry(0, 2, 1)
    result = OptimizationResult(point, 2, (entry,), 1, True, 42, "pso")
    point[:] = 0
    np.testing.assert_array_equal(result.best_position, [1, 1])
    assert result.iterations == 0
    with pytest.raises(ValueError, match="read-only"):
        result.best_position[0] = 0
    with pytest.raises(ValueError, match="WRITEABLE"):
        result.best_position.setflags(write=True)
    with pytest.raises(ValueError, match="NaN"):
        HistoryEntry(0, math.nan, 1)
    with pytest.raises(ValueError, match="finite"):
        replace(result, best_fitness=math.inf)
    with pytest.raises(ValueError, match="order"):
        replace(result, history=(entry, entry))
    with pytest.raises(ValueError, match="match"):
        replace(result, history=())
    with pytest.raises(ValueError, match="match"):
        replace(result, best_fitness=1)
    invalid: Any = 123
    with pytest.raises(ValueError, match="boolean"):
        replace(result, converged=invalid)
    with pytest.raises(ValueError, match="algorithm"):
        replace(result, algorithm=invalid)


def test_isolated_random_streams() -> None:
    state = random.getstate()
    numpy_state = np.random.get_state()  # noqa: NPY002 - observe the legacy global RNG
    rng = np.random.default_rng(9)
    assert run_ga(sphere, GAConfig(seed=rng, generations=1)).seed is None
    assert run_pso(sphere, seed=42, max_iter=1).seed == 42
    assert random.getstate() == state
    after = np.random.get_state()  # noqa: NPY002 - observe the legacy global RNG
    assert after[0] == numpy_state[0]
    np.testing.assert_array_equal(after[1], numpy_state[1])
    assert after[2:] == numpy_state[2:]


def test_fitness_validation() -> None:
    with pytest.raises(ValueError, match="numeric"):
        HistoryEntry(0, False, 1)
    with pytest.raises(ValueError, match="range"):
        HistoryEntry(0, 10**400, 1)
    result = run_pso(sphere, target_fitness=np.float64(100), max_iter=0, seed=43)
    assert result.converged is True
