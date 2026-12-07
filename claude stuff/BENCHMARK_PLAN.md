# Benchmark expansion plan (planning only, nothing implemented)

Source: https://www.sfu.ca/~ssurjano/optimization.html

> Your team writes the function code itself, because AI-written code isn't allowed.
> This file is only a plan and a checklist.

## The plan
- **Implement:** all 47 SFU functions as one benchmark library.
- **Main results:** 27 functions, the top 5 from each SFU category, **fixed before running any experiments**.
- **Appendix:** all 47, shown as average rank and W/T/L per algorithm, plus the full table.

## Main set (27)

| Category | Functions | Already in `src/benchmarks.py`? |
|---|---|---|
| Many Local Minima | Ackley, Rastrigin, Griewank, Schwefel, Levy (alternate: Shubert) | 4/5 (missing Levy) |
| Bowl-Shaped | Sphere, Rotated Hyper-Ellipsoid, Sum Squares, Trid, Bohachevsky | 1/5 |
| Plate-Shaped | Zakharov, Booth, Matyas, McCormick, Power Sum | 0/5 |
| Valley-Shaped | Rosenbrock, Dixon-Price, Six-Hump Camel, Three-Hump Camel | 1/4 |
| Steep Ridges/Drops | Michalewicz, Easom, De Jong N.5 | 0/3 |
| Other | Branin, Goldstein-Price, Hartmann 3-D, Hartmann 6-D, Styblinski-Tang | 0/5 |

**Have 6 of 27 → 21 to write for the main set, and 41 to write for all 47.**

## Rules
- [ ] **Search ranges:** use your papers' ranges where they differ from the SFU site's (e.g. Sphere [-100, 100], Rosenbrock [-30, 30]). Note that the current code uses the SFU ranges (Sphere ±5.12, Rosenbrock [-5, 10]), so you'll need to change these.
- [ ] **Fixed parameters:** decide the following and write them down:
  - Langermann (m, c, A)
  - Shekel (m = 5 / 7 / 10?)
  - Michalewicz (m = 10)
  - Perm (β)
  - Power Sum (b)
- [ ] **Self-test:** check every function at its known optimum. Extend `tests/test_benchmarks.py` for this.
- [ ] **Grouping:** report results by category (average rank per category), not as one big table.
- [ ] **Problem sizes:** run the scalable functions at D = 10, 30 and 50. Fixed-dimension functions stay at their native size (Branin 2, Hartmann 3/6, Goldstein-Price 2, etc.).
- [ ] **Expect ties on Plate-Shaped** (all except Zakharov).

## Things the code will need (for you to write)
- [ ] In `FUNCTIONS`, store **per-dimension bounds** and a **fixed dimension** where a function has one. Right now it holds a single (low, high) pair for every dimension.
- [ ] Store **known optimum value and point** per function. This is useful for self-tests and for a "success" threshold.
- [ ] Some optima are **not 0**, e.g. Trid, Easom, Branin, Hartmann, Styblinski-Tang, Michalewicz and Six-Hump Camel. The current `success = best_f < 1e-4` will be wrong for these. Use `best_f - f_opt < tol` instead.
- [ ] `experiments.py`: skip the dims loop for fixed-dimension functions.
- [ ] Add an analysis step that produces mean / best / worst / std, average rank per category, and W/T/L.

## Still open (team decisions)
- [ ] Main set size: 27 is safe, or you could cut to about 15 if time is tight. Testing & Evaluation is only 4 marks.
- [ ] Split the functions between team members so each person can explain theirs in the viva. Record this in `Contributions.md`.
- [ ] Add an AI-use appendix entry: "discussed with Claude which benchmark functions to choose, and reviewed the project against the TA checklist".

## Split tracker

| Member | Functions owned | Self-tested? |
|---|---|---|
| | | |
| | | |
| | | |
