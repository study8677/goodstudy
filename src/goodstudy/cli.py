"""Command-line interface for the built-in benchmarks."""

import argparse
import json
from collections.abc import Sequence

from .benchmarks import BENCHMARKS, get_benchmark, list_benchmarks
from .ga import GAConfig, run_ga
from .pso import PSOConfig, run_pso
from .types import OptimizationResult, SearchOptions


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="goodstudy")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("benchmarks", help="list objectives and their domains")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--benchmark", choices=list_benchmarks(), default="sphere")
    common.add_argument("--dim", type=int, default=2)
    common.add_argument("--seed", type=int)
    common.add_argument("--direction", choices=("minimize", "maximize"))
    common.add_argument("--max-evaluations", type=int, default=1_000_000)
    common.add_argument("--json", action="store_true", help="print a JSON summary")

    pso = commands.add_parser("pso", parents=[common], help="particle swarm optimization")
    swarm = PSOConfig()
    pso.add_argument("--particles", "--particle-count", type=int, default=swarm.particle_count)
    pso.add_argument("--max-iter", type=int, default=swarm.max_iter)
    pso.add_argument("--w", type=float, default=swarm.w)
    pso.add_argument("--w-end", type=float, help="final inertia for linear decay")
    pso.add_argument("--c1", type=float, default=swarm.c1)
    pso.add_argument("--c2", type=float, default=swarm.c2)
    pso.add_argument("--max-velocity-ratio", type=float, default=swarm.max_velocity_ratio)
    pso.add_argument("--boundary", choices=("clip", "reflect"), default=swarm.boundary)
    pso.add_argument("--update-mode", choices=("sync", "async"), default=swarm.update_mode)

    ga = commands.add_parser("ga", parents=[common], help="genetic algorithm")
    genetic = GAConfig()
    ga.add_argument("--pop-size", "--population-size", type=int, default=genetic.pop_size)
    ga.add_argument("--generations", type=int, default=genetic.generations)
    ga.add_argument("--tournament-size", type=int, default=genetic.tournament_size)
    ga.add_argument("--elitism", type=int, default=genetic.elitism)
    ga.add_argument("--cxpb", type=float, default=genetic.cxpb)
    ga.add_argument("--mutpb", type=float, default=genetic.mutpb)
    ga.add_argument("--indpb", type=float, default=genetic.indpb)
    ga.add_argument("--mutation-sigma", type=float, default=genetic.mutation_sigma)
    ga.add_argument("--binary", action="store_true", help="restrict genes to 0 and 1")
    return parser


def _optimize(args: argparse.Namespace) -> OptimizationResult:
    spec = get_benchmark(args.benchmark)
    optimum = spec.optimum(args.dim)
    direction = args.direction or spec.direction
    target = optimum + (1e-8 if direction == "minimize" else -1e-8)
    common: SearchOptions = {
        "bounds": spec.default_bounds,
        "dim": args.dim,
        "seed": args.seed,
        "direction": direction,
        "max_evaluations": args.max_evaluations,
        "target_fitness": target if direction == spec.direction else None,
    }
    if args.command == "pso":
        return run_pso(
            spec,
            **common,
            particle_count=args.particles,
            max_iter=args.max_iter,
            w=args.w,
            w_end=args.w_end,
            c1=args.c1,
            c2=args.c2,
            boundary=args.boundary,
            max_velocity_ratio=args.max_velocity_ratio,
            update_mode=args.update_mode,
        )
    return run_ga(
        spec,
        **common,
        pop_size=args.pop_size,
        generations=args.generations,
        tournament_size=args.tournament_size,
        elitism=args.elitism,
        cxpb=args.cxpb,
        mutpb=args.mutpb,
        indpb=args.indpb,
        mutation_sigma=args.mutation_sigma,
        binary=args.binary,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == "benchmarks":
        for spec in BENCHMARKS.values():
            bounds = spec.default_bounds
            optimum = "dim" if spec.optimum_fitness is None else str(spec.optimum_fitness)
            print(
                f"{spec.name}  {spec.direction}  dim>={spec.min_dim}  "
                f"[{bounds.lower}, {bounds.upper}]  optimum={optimum}  {spec.description}"
            )
        return 0

    try:
        result = _optimize(args)
    except ValueError as error:
        parser.error(str(error))
    if args.json:
        print(
            json.dumps(
                {
                    "algorithm": result.algorithm,
                    "benchmark": args.benchmark,
                    "dim": args.dim,
                    "seed": result.seed,
                    "best_fitness": result.best_fitness,
                    "best_position": result.best_position.tolist(),
                    "iterations": result.iterations,
                    "evaluations": result.evaluations,
                    "converged": result.converged,
                },
                allow_nan=False,
            )
        )
    else:
        print(f"Best fitness: {result.best_fitness:.12g}")
        print(f"Best position: {result.best_position}")
        print(f"Evaluations: {result.evaluations}")
    return 0
