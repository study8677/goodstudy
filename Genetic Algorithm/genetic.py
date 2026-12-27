"""原来的十维求和示例。保留 evaluate 的单元素元组返回值。"""

import sys
from importlib.util import find_spec
from pathlib import Path

from numpy.typing import ArrayLike

_local = find_spec("goodstudy") is None
if _local:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
try:
    from goodstudy import OptimizationResult, run_ga, sum_objective
finally:
    if _local:
        sys.path.pop(0)


def evaluate(individual: ArrayLike) -> tuple[float]:
    return (sum_objective(individual),)


def run(seed: int | None = 42) -> OptimizationResult:
    return run_ga(
        sum_objective,
        dim=10,
        bounds=(0, 1),
        direction="maximize",
        seed=seed,
        pop_size=300,
        generations=40,
        tournament_size=3,
        cxpb=0.5,
        mutpb=0.2,
        indpb=0.05,
        target_fitness=10,
    )


def main() -> None:
    result = run()
    print(f"Best individual: {result.best_position.tolist()}")
    print(f"Best fitness: {result.best_fitness}")


if __name__ == "__main__":
    main()
