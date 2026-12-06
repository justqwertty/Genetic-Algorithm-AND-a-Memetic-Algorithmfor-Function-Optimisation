from src import ga, ma
from src.benchmarks import sphere
import numpy as np


def test_ga_required_keys():
    result = ga.run(sphere, (-5.12, 5.12), dim=2)
    assert "best_x" in result
    assert "best_f" in result
    assert "history" in result
    assert "evals" in result
    assert "time_s" in result
    assert "generations" in result


def test_ma_required_keys():
    result = ma.run(sphere, (-5.12, 5.12), dim=2)
    assert "best_x" in result
    assert "best_f" in result
    assert "history" in result
    assert "evals" in result
    assert "time_s" in result
    assert "generations" in result


def test_ga_solution_bounds():
    result = ga.run(sphere, (-5.12, 5.12), dim=2)
    best_x = result["best_x"]
    assert np.all(best_x >= -5.12)
    assert np.all(best_x <= 5.12)


def test_ma_solution_bounds():
    result = ma.run(sphere, (-5.12, 5.12), dim=2)
    best_x = result["best_x"]
    assert np.all(best_x >= -5.12)
    assert np.all(best_x <= 5.12)