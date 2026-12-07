"""goal: Run GA and MA on all 47 SFU benchmarks and save the results to CSV.

Lighter on the computer than the first version:
  * runs in parallel on several CPU cores (--workers, default = cores - 1)
  * memory is measured only on run 0 of each setting, not on every run
  * resumes: settings already in results.csv are skipped, so a stopped run
    can be continued instead of restarted
  * --quick preset for a fast check (3 runs, small budget)

Examples:
  python -m src.experiments --quick
  python -m src.experiments --category "Bowl-Shaped" --runs 10
  python -m src.experiments --functions sphere rastrigin --dims 10 30
"""
import csv
import os
import tracemalloc
from multiprocessing import Pool, cpu_count, freeze_support

from . import ga, ma
from .benchmarks import BENCHMARKS, CATEGORIES, experiment_dims, get_bounds, get_f_opt

ALGORITHMS = {"GA": ga.run, "MA": ma.run}
COLUMNS = ["algorithm", "category", "function", "dim", "run", "best_f", "f_opt", "error",
           "time_s", "memory_mb", "evals", "success"]


def run_one(task):
    """Run one algorithm once. task = (alg, func_name, dim, run_idx, budget, tol)."""
    alg_name, func_name, dim, run_idx, budget, tol = task
    func = BENCHMARKS[func_name]["func"]
    bounds = get_bounds(func_name, dim)
    seed = 1000 + run_idx            # GA and MA get the SAME seed -> same starting population
    params = {"seed": seed, "max_evals": budget * dim}
    res = ALGORITHMS[alg_name](func, bounds, dim, params)

    memory_mb = ""
    if run_idx == 0:                 # memory once per setting, with a short tracked run
        tracemalloc.start()
        ALGORITHMS[alg_name](func, bounds, dim, {**params, "max_evals": 2000})
        memory_mb = tracemalloc.get_traced_memory()[1] / 1e6
        tracemalloc.stop()

    f_opt = get_f_opt(func_name, dim)
    error = "" if f_opt is None else res["best_f"] - f_opt
    row = {
        "algorithm": alg_name,
        "category": BENCHMARKS[func_name]["category"],
        "function": func_name,
        "dim": dim,
        "run": run_idx,
        "best_f": res["best_f"],
        "f_opt": "" if f_opt is None else f_opt,
        "error": error,
        "time_s": res["time_s"],
        "memory_mb": memory_mb,
        "evals": res["evals"],
        "success": "" if f_opt is None else int(error < tol),   # empty = optimum unknown
    }
    return row, res["history"]


def build_tasks(functions, dims, runs, budget, tol):
    tasks = []
    for name in functions:
        for d in (experiment_dims(name, dims) if dims else experiment_dims(name)):
            for r in range(runs):
                for alg in ALGORITHMS:
                    tasks.append((alg, name, d, r, budget, tol))
    return tasks


def already_done(csv_path):
    """Keys (alg, function, dim, run) already saved, so we can resume."""
    if not os.path.exists(csv_path):
        return set()
    with open(csv_path, newline="") as f:
        return {(r["algorithm"], r["function"], int(r["dim"]), int(r["run"]))
                for r in csv.DictReader(f)}


def main(functions, dims, runs, out="results", budget=10000, tol=1e-4, workers=None):
    conv_dir = os.path.join(out, "convergence")
    os.makedirs(conv_dir, exist_ok=True)
    csv_path = os.path.join(out, "results.csv")

    done = already_done(csv_path)
    tasks = [t for t in build_tasks(functions, dims, runs, budget, tol)
             if (t[0], t[1], t[2], t[3]) not in done]
    print(f"{len(tasks)} runs to do ({len(done)} already saved)")
    if not tasks:
        return

    new_file = not os.path.exists(csv_path)
    workers = workers or max(1, cpu_count() - 1)
    with open(csv_path, "a", newline="") as f, Pool(workers) as pool:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            writer.writeheader()
        for i, (row, hist) in enumerate(pool.imap_unordered(run_one, tasks), 1):
            writer.writerow(row)
            f.flush()                                    # saved right away, survives a crash
            name = f"{row['algorithm']}_{row['function']}_d{row['dim']}_r{row['run']}.csv"
            with open(os.path.join(conv_dir, name), "w") as h:
                h.write("generation,best_f\n")
                for g, v in enumerate(hist):
                    h.write(f"{g},{v}\n")
            print(f"[{i}/{len(tasks)}] {row['algorithm']} {row['function']} d={row['dim']} "
                  f"run={row['run']}  best_f={row['best_f']:.3e}  {row['time_s']:.1f}s")
    print("Saved", csv_path)


if __name__ == "__main__":
    freeze_support()
    import argparse
    ap = argparse.ArgumentParser(description="Run GA vs MA experiments on the SFU benchmarks.")
    ap.add_argument("--functions", nargs="+", default=None, help="functions (default: all 47)")
    ap.add_argument("--category", choices=CATEGORIES, default=None, help="only one SFU category")
    ap.add_argument("--dims", nargs="+", type=int, default=None,
                    help="dims for scalable functions (default 10 30 50; fixed-size ones ignore this)")
    ap.add_argument("--runs", type=int, default=10, help="runs per setting (default 10)")
    ap.add_argument("--budget", type=int, default=10000, help="evaluations per dimension (default 10000)")
    ap.add_argument("--workers", type=int, default=None, help="parallel processes (default cores-1)")
    ap.add_argument("--quick", action="store_true", help="fast check: 3 runs, dim 10, budget 1000")
    ap.add_argument("--out", default="results", help="output folder")
    args = ap.parse_args()

    funcs = args.functions or [n for n in BENCHMARKS
                               if args.category is None or BENCHMARKS[n]["category"] == args.category]
    if args.quick:
        args.runs = args.runs if args.runs != 10 else 3
        args.budget, args.dims = 1000, args.dims or [10]
    main(funcs, args.dims, args.runs, args.out, args.budget, workers=args.workers)
