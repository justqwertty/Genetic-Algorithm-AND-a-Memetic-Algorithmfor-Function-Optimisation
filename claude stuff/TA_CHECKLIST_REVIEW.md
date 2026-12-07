# Project review against the TA's checklist

## Summary

| # | What the TA asked for | Status |
|---|---|---|
| 1 | Write the 5 test functions | ✅ Done. You have **6**: Sphere, Rastrigin, Ackley, Rosenbrock, Griewank and Schwefel |
| 2 | Check each one gives its known lowest value | ✅ Done in `tests/test_benchmarks.py` (pytest isn't installed, so I didn't run them) |
| 3 | Build the GA and MA on the same fitness functions | ✅ Done: `src/ga.py`, `src/ma.py` and `src/operators.py` |
| 4 | Give both the same limit | ✅ Done. Both stop at `max_evals = 10000 × dim`, and the MA's local search counts toward that limit |
| 5 | Run each one about 10 times | ✅ Done. 10 runs × 6 functions × 3 dimensions (10, 30, 50) are in `results_correctness/results.csv` |
| 6 | Compare the average, best and worst results | ⚠️ **Not done yet.** The raw numbers exist, but there's no summary table or plot |

---

## 1–2. Test functions ✅
- `src/benchmarks.py` defines each function with its bounds and its known minimum.
- The tests evaluate each function at its optimum and expect 0. They also check that bad input is rejected.
- **Small to-do:** `pip install pytest`, then run `python -m pytest`. Take a screenshot of the passing tests as evidence.

## 3–4. GA and MA ✅
- **GA:** tournament selection, SBX or BLX crossover, polynomial or Gaussian mutation, and elitism.
- **MA:** the same GA, plus Solis-Wets local search on the best individual every 10 generations.
- **Fairness:** both use the same seed, so they start from the same population. Both also get the same evaluation budget, and `evals` in the CSV is about 100000 for both at d=10.

## 5. Repeated runs ✅
- `src/experiments.py` runs everything and saves one row per run. It also saves a convergence history for every run.

## 6. Average / best / worst ⚠️ (the main thing left)
I computed this from your CSV (mean / best / worst of `best_f`, lower is better):

| Function | Dim | GA mean | MA mean | Winner |
|---|---|---|---|---|
| Sphere | 10 | 1.1e-09 | 2.9e-01* | GA* |
| Sphere | 30 / 50 | ~2e-09 | ~1e-12 | MA |
| Rastrigin | all | ~1e-07 to 1e-06 | ~1e-11 to 1e-10 | MA |
| Ackley | all | ~2e-04 | ~2e-06 to 5e-06 | MA |
| Rosenbrock | 10 / 30 / 50 | 5.5 / 57 / 69 | 1.5 / 9.6 / 52 | MA |
| Griewank | all | slightly worse | slightly better | MA (small gap) |
| Schwefel | all | ~same | ~same | tie, and **both fail** |

\* At Sphere d=10, one MA run ended at 2.87 while the other runs reached about 1e-14. Look into this before you report it. It's probably the local search's step size or the bounds clipping.

**Still to add:**
1. A script or notebook cell that prints a mean / best / worst / std table for each function × dim × algorithm.
2. Convergence plots of GA vs MA from `results_correctness/convergence/`. Note that this folder isn't committed, and only `results_a` and `results_test` are in git.
3. A short discussion: the MA wins on most functions, neither solves Schwefel, and the gap on Griewank is small.

## Housekeeping
- `src/main.py` is empty, so either fill it in or delete it.
- `src/__pycache__/*.pyc` files are committed. Add them to `.gitignore`.
- `results_a/` and `results_test/` are old test runs. Use `results_correctness/` as the final results.
