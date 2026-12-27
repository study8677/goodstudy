import math

import numpy as np
import pytest
from numpy.typing import ArrayLike

from goodstudy import (
    BENCHMARKS,
    ackley,
    get_benchmark,
    list_benchmarks,
    rastrigin,
    rosenbrock,
    sphere,
    sum_objective,
)


def test_registry_and_optima() -> None:
    assert set(list_benchmarks()) == {"sphere", "rosenbrock", "rastrigin", "ackley", "sum"}
    for name, spec in BENCHMARKS.items():
        assert spec is get_benchmark(name.upper())
        assert spec.name == name
        assert spec.description
        assert spec.min_dim == (2 if name == "rosenbrock" else 1)
        assert spec.direction == ("maximize" if name == "sum" else "minimize")
        for dim in (spec.min_dim, 5):
            optimum = np.ones(dim) if name in ("sum", "rosenbrock") else np.zeros(dim)
            low, high = spec.default_bounds.arrays(dim)
            assert np.all((low <= optimum) & (optimum <= high))
            assert spec(optimum) == spec.optimum(dim) == (dim if name == "sum" else 0)
    with pytest.raises(ValueError, match="unknown benchmark"):
        get_benchmark("missing")


def test_nontrivial_values() -> None:
    assert sphere([3, -4, 1]) == 26
    assert rosenbrock([1, 1, 2]) == 100
    assert rosenbrock([2, 3, 4], a=2, b=3) == 79
    assert rastrigin([0.5, 1]) == pytest.approx(21.25)
    assert ackley([1, -1]) == pytest.approx(20 * (1 - math.exp(-0.2)))
    assert sum_objective([0.5, 0.1, 0.25]) == pytest.approx(0.85)


@pytest.mark.parametrize("point", [[], [[0, 0]], [math.inf], [math.nan], [1j], [1e100], ["1"]])
def test_invalid_vector(point: ArrayLike) -> None:
    with pytest.raises(ValueError, match=r"vector|finite|magnitude"):
        sphere(point)


def test_invalid_parameters() -> None:
    with pytest.raises(ValueError, match="dimension"):
        rosenbrock([1])
    with pytest.raises(ValueError, match="finite"):
        rosenbrock([1, 2], a=math.nan)
    with pytest.raises(ValueError, match="finite"):
        rastrigin([1], a=-1)
