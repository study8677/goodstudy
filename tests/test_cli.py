import json
import runpy
import subprocess
import sys

import pytest

from goodstudy import list_benchmarks
from goodstudy.cli import main


def test_benchmarks(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["benchmarks"]) == 0
    output = capsys.readouterr().out
    for name in list_benchmarks():
        assert name in output
    assert "dim>=2" in output
    assert "optimum=dim" in output


def test_help(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["goodstudy", "--help"])
    with pytest.raises(SystemExit) as stopped:
        runpy.run_module("goodstudy", run_name="__main__")
    assert stopped.value.code == 0
    assert "usage: goodstudy" in capsys.readouterr().out


def test_text(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["ga", "--generations", "0", "--pop-size", "2", "--seed", "3"]) == 0
    output = capsys.readouterr().out
    assert "Best fitness:" in output
    assert "Best position:" in output
    assert "Evaluations: 2" in output


@pytest.mark.parametrize(
    ("args", "count"),
    [
        (
            "pso --benchmark rosenbrock --particles 8 --max-iter 10 --w 0.8 --w-end 0.3 "
            "--boundary reflect --update-mode async --max-velocity-ratio 0.1",
            88,
        ),
        (
            "ga --benchmark sum --pop-size 5 --generations 10 --binary --tournament-size 3 "
            "--indpb 1 --cxpb 1 --mutpb 0.5 --elitism 2 --mutation-sigma 1",
            55,
        ),
        ("ga --benchmark sum --generations 0 --direction minimize", 80),
    ],
)
def test_json(args: str, count: int, capsys: pytest.CaptureFixture[str]) -> None:
    argv = [*args.split(), "--dim", "3", "--seed", "42", "--json"]
    assert main(argv) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["algorithm"] == argv[0]
    assert data["benchmark"] == argv[2]
    assert data["seed"] == 42
    assert data["dim"] == len(data["best_position"]) == 3
    assert data["evaluations"] == count
    assert isinstance(data["converged"], bool)
    assert data["best_fitness"] >= 0


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ("pso --w nan", "finite"),
        ("ga --pop-size -1", "pop_size"),
        ("pso --dim 1 --benchmark rosenbrock", "dim"),
        ("ga --benchmark invalid", "invalid choice"),
        ("pso --max-evaluations 1", "max_evaluations"),
        ("ga --seed -1", "seed"),
        ("ga --dim 1.2", "invalid int"),
        ("pso --particles 1000000000", "particle_count"),
    ],
)
def test_errors(args: str, message: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(args.split())
    assert stopped.value.code == 2
    output = capsys.readouterr()
    assert output.out == ""
    assert message in output.err
    assert "Traceback" not in output.err


@pytest.mark.parametrize("command", ["benchmarks", "pso --max-iter 0", "ga --generations 0"])
def test_module(command: str) -> None:
    result = subprocess.run(
        [sys.executable, "-Werror", "-m", "goodstudy", *command.split()],
        text=True,
        capture_output=True,
        check=True,
        timeout=20,
    )
    assert result.stdout
    assert result.stderr == ""


def test_import_entry_point_is_quiet(capsys: pytest.CaptureFixture[str]) -> None:
    runpy.run_module("goodstudy.__main__")
    assert capsys.readouterr() == ("", "")


def test_cli_invalid_exit() -> None:
    result = subprocess.run(
        [sys.executable, "-Werror", "-m", "goodstudy", "pso", "--c1", "nan"],
        text=True,
        capture_output=True,
        check=False,
        timeout=20,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "c1 must be finite" in result.stderr
    assert "Traceback" not in result.stderr
