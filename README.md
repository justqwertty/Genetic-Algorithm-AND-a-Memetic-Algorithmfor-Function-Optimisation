# Genetic Algorithm (GA) and Memetic Algorithm (MA) for Function Optimisation

## Introduction

This project compares two evolutionary methods for finding the minimum of a mathematical function:

- **Genetic Algorithm (GA):** keeps a population of candidate solutions and improves it over generations. It picks parents by tournament selection, combines them with crossover (SBX or BLX-α), applies polynomial mutation, and carries the best few solutions forward unchanged (elitism).
- **Memetic Algorithm (MA):** the same GA, plus a local search step (Solis–Wets) that refines good individuals. The idea is that the GA explores the search space widely while the local search fine-tunes promising solutions.

Both algorithms are tested on three standard benchmark functions, each with a known minimum of 0:

| Function  | Search range       | What makes it hard                        |
|-----------|--------------------|-------------------------------------------|
| Sphere    | [-5.12, 5.12]      | Nothing: smooth and easy, a sanity check  |
| Rastrigin | [-5.12, 5.12]      | Many local minima laid out in a grid      |
| Ackley    | [-32.768, 32.768]  | Nearly flat outer region, one deep hole   |

Each function is run in 10, 30 and 50 dimensions with a budget of `10000 × dim` function evaluations. GA and MA get the same random seed in each run, so they start from the same population and the comparison is fair. For every run we record the best value found, time, memory, evaluations used and whether it reached the target (within 1e-4 of the optimum).

## Project layout

```
src/
  benchmarks.py   test functions (Sphere, Rastrigin, Ackley)
  operators.py    selection, crossover and mutation
  ga.py           Genetic Algorithm
  ma.py           Memetic Algorithm (GA + Solis–Wets local search)
  experiments.py  runs everything and saves CSV results
```

## How to run

```powershell
pip install -r requirements.txt
python -m src.experiments
```

Optional settings:

```powershell
python -m src.experiments --functions sphere rastrigin --dims 10 30 --runs 5 --out results
```

Results are written to the output folder as a CSV file, plus convergence data in `convergence/`.
