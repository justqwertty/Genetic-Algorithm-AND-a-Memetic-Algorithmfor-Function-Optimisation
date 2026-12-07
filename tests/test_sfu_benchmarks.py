"""Self-tests for all 47 SFU benchmark functions (src/benchmarks.py BENCHMARKS).

For every function this checks:
  1. f(x*) equals the known optimum f* (at the fixed dimension, or at d = 2, 5, 10)
  2. x* lies inside the search bounds
  3. no random point in the bounds is better than f*  (f* really is a minimum)
  4. bad input (empty, 2-D array, wrong dimension) is rejected
  5. GA and MA can run on it and stay inside the bounds
"""
import numpy as np
import pytest

from src import ga, ma
from src.benchmarks import (BENCHMARKS, CATEGORIES, experiment_dims, get_bounds,
                            get_f_opt, get_x_opt)


def dims_to_test(name):
    b = BENCHMARKS[name]
    if b["dim"] is not None:
        return [b["dim"]]
    if name == "powell":
        return [4, 8, 12]  # needs a multiple of 4
    return [2, 5, 10]


CASES = [(name, d) for name in BENCHMARKS for d in dims_to_test(name)]
CASES_WITH_OPTIMUM = [(n, d) for n, d in CASES
                      if get_f_opt(n, d) is not None and get_x_opt(n, d) is not None]


def tolerance(f_opt, d):
    # published optima are rounded (e.g. -19.2085), so allow a small relative error;
    # Schwefel's rounded constants add about 1.3e-5 per dimension
    return max(1e-4, 1e-4 * abs(f_opt)) + 2e-5 * d


# ---------- the library as a whole ----------

def test_all_47_functions_present():
    assert len(BENCHMARKS) == 47


def test_category_counts_match_sfu():
    counts = {c: 0 for c in CATEGORIES}
    for b in BENCHMARKS.values():
        counts[b["category"]] += 1
    assert counts == {"Many Local Minima": 16, "Bowl-Shaped": 7, "Plate-Shaped": 5,
                      "Valley-Shaped": 4, "Steep Ridges/Drops": 3, "Other": 12}


def test_experiment_dims():
    assert experiment_dims("sphere") == [10, 30, 50]
    assert experiment_dims("branin") == [2]
    assert experiment_dims("hartmann6") == [6]
    assert experiment_dims("powell") == [12, 32, 52]


# ---------- per function ----------

@pytest.mark.parametrize("name,d", CASES_WITH_OPTIMUM)
def test_value_at_known_optimum(name, d):
    f_opt = get_f_opt(name, d)
    value = BENCHMARKS[name]["func"](get_x_opt(name, d))
    assert value == pytest.approx(f_opt, abs=tolerance(f_opt, d))


@pytest.mark.parametrize("name,d", CASES_WITH_OPTIMUM)
def test_optimum_inside_bounds(name, d):
    low, high = get_bounds(name, d)
    x = get_x_opt(name, d)
    assert np.all(low <= x) and np.all(x <= high)


@pytest.mark.parametrize("name,d", CASES)
def test_nothing_better_than_optimum(name, d):
    f_opt = get_f_opt(name, d)
    if f_opt is None:
        pytest.skip("optimum not known at this dimension")
    low, high = get_bounds(name, d)
    rng = np.random.default_rng(0)
    points = rng.uniform(low, high, size=(2000, d))
    best = min(BENCHMARKS[name]["func"](p) for p in points)
    assert best >= f_opt - tolerance(f_opt, d)


@pytest.mark.parametrize("name", list(BENCHMARKS))
def test_returns_a_single_number(name):
    d = dims_to_test(name)[0]
    low, high = get_bounds(name, d)
    value = BENCHMARKS[name]["func"]((low + high) / 2)
    assert np.ndim(value) == 0 and np.isfinite(value)


@pytest.mark.parametrize("name", list(BENCHMARKS))
def test_rejects_empty_input(name):
    with pytest.raises(ValueError):
        BENCHMARKS[name]["func"](np.array([]))


@pytest.mark.parametrize("name", list(BENCHMARKS))
def test_rejects_2d_input(name):
    with pytest.raises(ValueError):
        BENCHMARKS[name]["func"](np.ones((2, 2)))


@pytest.mark.parametrize("name", [n for n, b in BENCHMARKS.items() if b["dim"] is not None])
def test_rejects_wrong_dimension(name):
    wrong = BENCHMARKS[name]["dim"] + 1
    with pytest.raises(ValueError):
        BENCHMARKS[name]["func"](np.ones(wrong))


def test_powell_rejects_non_multiple_of_4():
    with pytest.raises(ValueError):
        BENCHMARKS["powell"]["func"](np.ones(6))


def test_michalewicz_unknown_optimum_is_none():
    assert get_f_opt("michalewicz", 30) is None


# ---------- the algorithms work on every function ----------

@pytest.mark.parametrize("name", list(BENCHMARKS))
@pytest.mark.parametrize("algorithm", [ga, ma], ids=["GA", "MA"])
def test_algorithms_run_and_stay_in_bounds(name, algorithm):
    d = experiment_dims(name, default=(4,))[0]
    low, high = get_bounds(name, d)
    res = algorithm.run(BENCHMARKS[name]["func"], (low, high), d,
                        {"seed": 0, "pop_size": 20, "max_evals": 400})
    assert np.all(low <= res["best_x"]) and np.all(res["best_x"] <= high)
    assert res["evals"] <= 400
    f_opt = get_f_opt(name, d)
    if f_opt is not None:
        assert res["best_f"] >= f_opt - tolerance(f_opt, d)
