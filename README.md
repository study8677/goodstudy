# goodstudy · 遗传算法与粒子群优化

我想通过写代码来理解群体优化算法。这里保留了最初的两个小实验。我用遗传算法（GA）让十个数的和尽量大，用粒子群优化（PSO）寻找 Rosenbrock 函数的最低点。现在可以换目标函数、改维度，也可以固定种子，对比每一轮的结果。

## 安装与运行

需要 Python 3.11 或更高版本。运行时只依赖 NumPy（`>=1.26,<3`）。下面的命令在仓库根目录的虚拟环境中执行。

```bash
python -m pip install -e .
goodstudy benchmarks
goodstudy pso --benchmark rosenbrock --dim 2 --seed 42 --json
goodstudy ga --benchmark sum --dim 10 --seed 42 --json
```

也可以把 `goodstudy` 换成 `python -m goodstudy`。在 Python 3.14.10、NumPy 2.5.5 上运行上面两个例子，得到以下结果（适应度取近似值）。

| 实验 | 迭代次数 | 目标函数调用次数 | 最优适应度 |
| --- | ---: | ---: | ---: |
| PSO，二维 Rosenbrock | 200 | 8040 | 7.46 × 10⁻¹⁵ |
| GA，十维求和 | 200 | 16080 | 9.999999996 |

想看看初始种群的表现，可以把 `--max-iter` 或 `--generations` 设为 0。命令行默认使用基准函数推荐的边界和优化方向，可用 `--direction minimize` 或 `--direction maximize` 更改方向。参数错误时会输出原因并返回退出码 2。

```bash
goodstudy pso --benchmark sphere --dim 5 --particles 40 --max-iter 100 --w 0.9 --w-end 0.4 --boundary reflect --update-mode async --seed 42
goodstudy ga --benchmark rastrigin --dim 2 --pop-size 80 --generations 100 --elitism 2 --mutation-sigma 0.2 --seed 42
goodstudy pso --help
goodstudy ga --help
```

## 在 Python 中做实验

```python
from goodstudy import Bounds, GAConfig, GeneticAlgorithm, get_benchmark, run_pso

problem = get_benchmark("rosenbrock")
result = run_pso(
    problem,
    dim=2,
    bounds=problem.default_bounds,
    direction=problem.direction,
    particle_count=40,
    max_iter=200,
    seed=42,
    target_fitness=1e-8,
)
print(result.best_position, result.best_fitness)
for entry in result.history[::50]:
    print(entry.iteration, entry.evaluations, entry.best_fitness)


# 自定义目标函数，两个坐标的取值范围分别是 [-2, 2] 和 [0, 4]。
def distance(x):
    return float((x[0] - 1) ** 2 + (x[1] - 3) ** 2)


config = GAConfig(dim=2, bounds=Bounds([-2, 0], [2, 4]), seed=42)
ga = GeneticAlgorithm(distance, config)
print(ga.optimize().best_position)
```

两种写法可以互换。使用 `run_ga(objective, config)`、`run_pso(objective, config)`，或直接传入配置关键字。也可以用 `GeneticAlgorithm`、`ParticleSwarmOptimizer` 分别配合 `GAConfig`、`PSOConfig`，调用 `optimize()`。Python API 默认最小化，边界为 `(-5, 5)`。复现求和实验时请指定 `direction="maximize", bounds=(0, 1)`。

- 每次调用都会重新初始化种群。整数种子在相同环境下可复现。传入 NumPy `Generator` 会继续使用该生成器的随机序列，结果中的 `seed` 为 `None`。两种算法都不修改全局随机状态。
- `OptimizationResult` 保存只读的最优位置、最优适应度、种子、算法名和完整历史。第 0 条记录来自初始种群，随后每轮记录截至当时的最优值。评估总数等于种群大小乘以（迭代次数 + 1），包括 GA 保留的精英。
- `target_fitness` 表示希望达到的阈值。达到后 `converged` 为真，仍跑完计划轮次。未设置阈值时为假。CLI 使用已知最优值和绝对容差 `1e-8`，手动反转方向时不判断收敛。
- 目标函数接收一维浮点数组的副本，返回标量。NaN 和正负无穷按最差值处理。若所有评估都无效，返回首个初始位置，最小化时适应度为正无穷，最大化时为负无穷，`converged` 为假。目标函数抛出的异常直接传给调用方。

## 算法和基准函数

**PSO** 默认同步更新，整群共用上一轮的全局最优位置。异步模式下，后面的粒子可以使用本轮刚找到的最优位置。`w` 是惯性权重，设置 `w_end` 后线性递减。`c1` 和 `c2` 分别控制个体和群体的影响。每维速度上限为区间宽度乘以 `max_velocity_ratio`（默认 0.2，取值范围为 (0, 1]）。越界时可截断位置（`clip`），或反射位置并将对应速度反向减半（`reflect`）。

**GA** 通过锦标赛选择父代，默认保留一个精英。实数编码使用混合交叉（BLX-0.25）和高斯变异，随后截断到边界内。`cxpb` 控制交叉概率，`mutpb` 控制个体变异概率，`indpb` 控制选中个体中每个基因的变异概率。`mutation_sigma` 是变异的标准差。只有显式指定 `binary=True` 或 `--binary` 时才使用二进制编码、均匀交叉和位翻转。

`list_benchmarks()` 返回所有名称。`get_benchmark(name)` 返回可调用的基准对象，通过 `optimum(dim)` 查询指定维度的最优值。下表中 $d$ 表示维度，每维使用相同的默认区间。

| 名称 | 最小维度 | 默认区间 | 目标函数 | 最优解 |
| --- | ---: | --- | --- | --- |
| sphere | 1 | [-5.12, 5.12] | $\sum_i x_i^2$ | 全 0，最小值 0 |
| rosenbrock | 2 | [-2, 2] | $\sum_{i=1}^{d-1}[(1-x_i)^2+100(x_{i+1}-x_i^2)^2]$ | 全 1，最小值 0 |
| rastrigin | 1 | [-5.12, 5.12] | $\sum_i[x_i^2+10(1-\cos(2\pi x_i))]$ | 全 0，最小值 0 |
| ackley | 1 | [-32.768, 32.768] | $20+e-20\exp(-0.2\sqrt{\sum_i x_i^2/d})-\exp(\sum_i\cos(2\pi x_i)/d)$ | 全 0，最小值 0 |
| sum | 1 | [0, 1] | $\sum_i x_i$ | 全 1，最大值 $d$ |

旧版二维 Rosenbrock 使用 `a=1000, b=100000`，最低点在 (1000, 1000000)，远超原来的初始化范围。现在默认使用标准参数 `a=1, b=100`，每对相邻坐标都参与计算。需要比较旧参数时可直接调用 `rosenbrock(x, a=1000, b=100000)`。

## 原来的两个脚本

```bash
python3 "Genetic Algorithm/genetic.py"
python3 粒子群.py
```

在源码目录中安装好 NumPy 就能运行，无需 DEAP。导入脚本不会启动优化或打印结果。遗传算法示例保留 `evaluate` 的单元素元组返回值，并提供 `run` 和 `main`。粒子群示例保留 `fitness_function`、`Particle`、`PSO` 和 `main`，其中 `PSO.optimize()` 仍返回位置和适应度。

## 代码结构和测试

核心代码放在 `src/goodstudy/`。从 `ga.py` 和 `pso.py` 可以看到每一轮的更新过程。`_search.py` 统一评估和记录历史，`types.py` 负责参数校验和结果类型，`benchmarks.py` 提供基准函数，`cli.py` 和 `__main__.py` 提供命令行入口。`tests/` 中的测试可以离线运行。

```bash
python -m pip install -e ".[dev]"
ruff check .
ruff format --check .
mypy --strict
pytest -W error --cov=goodstudy --cov-branch --cov-report=term-missing --cov-fail-under=95
python -m build
```

CI 在 Python 3.11、3.12、3.13、3.14 上检查代码、测试、构建和示例。默认评估预算为 100 万次，可通过 `max_evaluations` 或 `--max-evaluations` 调整。资源限制和私下报告方式见 [安全策略](SECURITY.md)。项目采用 [MIT 许可证](LICENSE)。
