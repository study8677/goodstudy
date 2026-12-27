"""保留粒子群示例的调用方式。使用标准 Rosenbrock 函数。"""

import sys
from importlib.util import find_spec
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

_local = find_spec("goodstudy") is None
if _local:
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
try:
    from goodstudy import PSOConfig, Vector, get_benchmark, rosenbrock, run_pso
finally:
    if _local:
        sys.path.pop(0)


def fitness_function(position: ArrayLike) -> float:
    return rosenbrock(position)


class Particle:
    def __init__(self, dim: int, seed: int | None = None) -> None:
        cfg = PSOConfig(dim=dim, particle_count=1, seed=seed, bounds=(-10, 10))
        rng = np.random.default_rng(cfg.seed)
        self.position = rng.uniform(*cfg.limits(), size=dim)
        self.velocity = rng.uniform(-1, 1, dim)
        self.best_position = self.position.copy()
        self.best_fitness = fitness_function(self.position)


class PSO:
    def __init__(
        self,
        particle_count: int,
        dim: int,
        max_iter: int,
        w: float,
        c1: float,
        c2: float,
        seed: int | None = None,
    ) -> None:
        benchmark = get_benchmark("rosenbrock")
        self.config = PSOConfig(
            particle_count=particle_count,
            dim=dim,
            max_iter=max_iter,
            w=w,
            c1=c1,
            c2=c2,
            seed=seed,
            bounds=benchmark.default_bounds,
        )
        if dim < benchmark.min_dim:
            raise ValueError(f"Rosenbrock requires dim >= {benchmark.min_dim}")
        self.global_best_position: Vector | None = None
        self.global_best_fitness: float = float("inf")

    def optimize(self) -> tuple[Vector, float]:
        result = run_pso(fitness_function, self.config)
        self.global_best_position = result.best_position.copy()
        self.global_best_fitness = result.best_fitness
        return self.global_best_position.copy(), self.global_best_fitness


def main() -> None:
    position, fitness = PSO(30, 2, 100, 0.5, 1.5, 1.5, seed=42).optimize()
    print(f"最佳位置: {position}, 最佳适应度值: {fitness:.10g}")


if __name__ == "__main__":
    main()
