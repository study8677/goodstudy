import runpy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from goodstudy import OptimizationResult, rosenbrock

ROOT = Path(__file__).resolve().parents[1]
GENETIC = ROOT / "Genetic Algorithm" / "genetic.py"
SWARM = ROOT / "粒子群.py"


@pytest.mark.parametrize("script", [GENETIC, SWARM])
def test_quiet_import(
    script: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def forbidden() -> None:
        pytest.fail("import started optimization")

    original_path = sys.path.copy()
    monkeypatch.setattr(np.random, "default_rng", forbidden)
    for _ in range(2):
        runpy.run_path(str(script))
    assert sys.path == original_path
    assert capsys.readouterr() == ("", "")


def test_legacy_api() -> None:
    ga = runpy.run_path(str(GENETIC))
    assert ga["evaluate"]([1, 0.25]) == (1.25,)
    result: OptimizationResult = ga["run"](seed=42)
    assert 9.5 < result.best_fitness <= 10
    swarm = runpy.run_path(str(SWARM))
    assert swarm["fitness_function"]([1, 1, 2]) == 100
    particle = swarm["Particle"](3, seed=1)
    assert particle.best_fitness == rosenbrock(particle.position)
    assert not np.shares_memory(particle.position, particle.best_position)
    optimizer = swarm["PSO"](5, 2, 0, 0.5, 1.5, 1.5, seed=42)
    assert optimizer.global_best_position is None
    assert optimizer.global_best_fitness == np.inf
    point, score = optimizer.optimize()
    assert score == optimizer.global_best_fitness == rosenbrock(point)
    np.testing.assert_array_equal(optimizer.global_best_position, point)
    point[:] = np.nan
    assert np.all(np.isfinite(optimizer.global_best_position))


def test_legacy_pso_rejects_one_dimension_at_construction() -> None:
    swarm = runpy.run_path(str(SWARM))
    with pytest.raises(ValueError, match="dim"):
        swarm["PSO"](5, 1, 2, 0.5, 1.5, 1.5)


@pytest.mark.parametrize(
    ("script", "label"), [(GENETIC, "Best fitness:"), (SWARM, "最佳适应度值:")]
)
def test_executable_from_checkout(script: Path, label: str, tmp_path: Path) -> None:
    # -S skips the editable .pth. Make only NumPy's site-packages directory available.
    code = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
import numpy
before = sys.path.copy()
runpy.run_path(sys.argv[2], run_name='__main__')
assert sys.path == before
"""
    result = subprocess.run(
        [
            sys.executable,
            "-ISB",
            "-Werror",
            "-c",
            code,
            str(Path(np.__file__).parents[1]),
            str(script),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    assert label in result.stdout
    assert result.stderr == ""
