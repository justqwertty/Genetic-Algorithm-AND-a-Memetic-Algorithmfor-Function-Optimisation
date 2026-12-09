# Genetic Algorithm (GA) and Memetic Algorithm (MA) for Function Optimisation
https://github.com/justqwertty/Genetic-Algorithm-AND-a-Memetic-Algorithmfor-Function-Optimisation
## Introduction

This project compares two evolutionary methods for finding the minimum of a mathematical function:

- **Genetic Algorithm (GA):** keeps a population of candidate solutions and improves it over generations. It picks parents by tournament selection, combines them with crossover (SBX or BLX-α), applies polynomial mutation, and carries the best few solutions forward unchanged (elitism).
- **Memetic Algorithm (MA):** the same GA, plus a local search step (Solis–Wets) that refines good individuals. The GA explores the search space widely while the local search fine-tunes promising solutions.

## Benchmarks

Both algorithms are tested on **all 47 functions** of the [SFU Virtual Library of Simulation Experiments](https://www.sfu.ca/~ssurjano/optimization.html), grouped by SFU category:

| Category | # | Functions |
|---|---|---|
| Many Local Minima | 16 | Ackley, Bukin N.6, Cross-in-Tray, Drop-Wave, Eggholder, Gramacy & Lee, Griewank, Holder Table, Langermann, Levy, Levy N.13, Rastrigin, Schaffer N.2, Schaffer N.4, Schwefel, Shubert |
| Bowl-Shaped | 7 | Bohachevsky, Perm 0,d,β, Rotated Hyper-Ellipsoid, Sphere, Sum of Different Powers, Sum Squares, Trid |
| Plate-Shaped | 5 | Booth, Matyas, McCormick, Power Sum, Zakharov |
| Valley-Shaped | 4 | Three-Hump Camel, Six-Hump Camel, Dixon-Price, Rosenbrock |
| Steep Ridges/Drops | 3 | De Jong N.5, Easom, Michalewicz |
| Other | 12 | Beale, Branin, Colville, Forrester, Goldstein-Price, Hartmann 3-D/4-D/6-D, Perm d,β, Powell, Shekel, Styblinski-Tang |

Search ranges, fixed dimensions and known optima follow the SFU page. Notes:

- Scalable functions run at **d = 10, 30, 50**. Fixed-size ones (e.g. Branin d=2, Hartmann 6-D) run only at their own size. Powell needs d to be a multiple of 4, so it runs at 12, 32, 52.
- Parameters use SFU's recommended values: Michalewicz m=10, Shekel m=10, Perm 0,d,β β=10, Perm d,β β=0.5, Power Sum b=(8,18,44,114); Bohachevsky is function 1.
- Six optima that SFU does not list (Gramacy & Lee, Forrester, Langermann, Schaffer N.4, De Jong N.5, Hartmann 4-D) were computed numerically (dense grid + local search) and are marked `source="computed"` in `BENCHMARKS`.
- Styblinski-Tang uses f* = −39.16617·d (the exact value of the formula at its x*; SFU's −39.16599·d is rounded).
- Michalewicz's optimum is only known for d = 2, 5, 10, so success is not scored at d = 30 and 50.

## Experimental setup

- Budget: `10000 × d` function evaluations per run; 10 independent runs per setting.
- GA and MA get the same seed in each run (`1000 + run`), so they start from the same population — the comparison is paired.
- Success = `best_f − f* < 1e-4`.
- Recorded per run: best value, error to f*, time, peak memory (run 0), evaluations, convergence history.
- Statistics: Wilcoxon signed-rank test on the paired runs, α = 0.05.

## Results

Full results: `results/results.csv` (1660 runs); tables and figures: `results/analysis/` (`report.md` has every function).

MA vs GA over 83 function/dimension settings (W = MA significantly better, T = no significant difference, L = GA significantly better):

| Category | W / T / L | GA success | MA success |
|---|---|---|---|
| Many Local Minima | 20 / 6 / 0 | 62% | 76% |
| Bowl-Shaped | 13 / 6 / 0 | 69% | 75% |
| Plate-Shaped | 6 / 1 / 0 | 60% | 90% |
| Valley-Shaped | 5 / 3 / 0 | 30% | 30% |
| Steep Ridges/Drops | 1 / 4 / 0 | 90% | 83% |
| Other | 11 / 7 / 0 | 39% | 41% |
| **All** | **56 / 27 / 0** | **56%** | **65%** |

Main findings:

- MA is never significantly worse than GA, and is significantly better in two thirds of the settings. The gain is largest on multimodal (Many Local Minima) and plate-shaped functions, where local search quickly finishes off a basin the GA has found.
- Valley-shaped functions are hard for both: neither solves Rosenbrock, though MA gets much closer at d = 10 and 30.
- On Steep Ridges/Drops the GA's slightly higher success rate comes from Michalewicz d=10 (70% vs 50%) and is not significant.
- Schwefel d=50 is deceptive: both algorithms stop at the same plateau.
- Convergence plots are drawn per generation. MA runs fewer generations because local search uses part of the same evaluation budget, so the fair comparison is at equal evaluations (the final values).

## Project layout

```
src/
  benchmarks.py    all 47 SFU functions + BENCHMARKS registry (bounds, f*, x*, category)
  operators.py     selection, crossover and mutation
  ga.py            Genetic Algorithm
  ma.py            Memetic Algorithm (GA + Solis–Wets local search)
  experiments.py   runs GA and MA on the benchmarks (parallel, resumable)
  analysis.py      statistics, Wilcoxon tests, tables and plots
  simple_gui.py    simple GUI: run one function, compare closeness to the optimum
  advanced_gui.py  advanced GUI: function plots, live convergence, history table
  gui_worker.py    runs the algorithms in a separate process for the GUIs
tests/             pytest suite (all 47 functions: optima, bounds, input checks, GA/MA runs)
```

## How to run

```powershell
pip install -r requirements.txt
python -m pytest                    # tests
python -m src.experiments           # full experiment (all 47 functions, several hours)
python -m src.analysis              # tables + plots into results/analysis/
```

Lighter options for `experiments.py`:

```powershell
python -m src.experiments --quick                          # 3 runs, d=10, small budget (~30 s)
python -m src.experiments --category "Bowl-Shaped"         # one SFU category
python -m src.experiments --functions sphere rastrigin --dims 10 30 --runs 5
python -m src.experiments --workers 2                      # use fewer CPU cores
```

The experiment runs in parallel (all cores but one by default) and resumes: if it is stopped, running the same command again skips the runs already saved in `results.csv`.

GUIs:

```powershell
python src/simple_gui.py
python src/advanced_gui.py
```

Both GUIs offer all 47 SFU functions. The dimension is adjusted automatically for fixed-size functions (and Powell), and graphs show the error f − f* on a log scale.

## Use of AI
The advanced GUI, the 47 SFU benchmark implementations and their tests, the parallel experiment runner and the analysis script were produced with AI assistance (Claude), as permitted by the TA. See the report's AI-use appendix.

Note that we thought it would be best to get an idea of how GUI's work then made it work(our simple gui) and just used Claude to make adding all the functions faster with additional settings but it could have all been done by hand
