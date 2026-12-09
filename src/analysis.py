"""goal: Turn results/results.csv into tables and plots for the report.

Writes to results/analysis/:
  summary.csv      per algorithm x function x dim: mean, std, best, worst, median of
                   best_f and error, success rate, mean time, memory
  comparison.csv   per function x dim: GA vs MA mean, Wilcoxon signed-rank p-value
                   (paired by seed) and the verdict (+ MA better, - GA better, = no
                   significant difference)
  categories.csv   per SFU category: W/T/L for MA, success rates, average rank
  report.md        the same tables in Markdown, ready to paste into the report
  convergence_<category>.png   mean convergence curves (log scale) per category
  boxplots_<category>.png      final error distribution per function

Run:  python -m src.analysis            (or --results path/to/results.csv)
"""
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from .benchmarks import BENCHMARKS, CATEGORIES

ALPHA = 0.05
ALGS = ("GA", "MA")


def load(csv_path):
    data = defaultdict(lambda: {"GA": {}, "MA": {}})     # (func, dim) -> alg -> run -> row
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            data[(r["function"], int(r["dim"]))][r["algorithm"]][int(r["run"])] = r
    return data


def fnum(s):
    return float(s) if s not in ("", None) else np.nan


def stats(rows):
    best = np.array([fnum(r["best_f"]) for r in rows])
    err = np.array([fnum(r["error"]) for r in rows])
    succ = [r["success"] for r in rows]
    known = [s for s in succ if s != ""]
    mem = [fnum(r["memory_mb"]) for r in rows if r["memory_mb"] != ""]
    return {
        "mean": best.mean(), "std": best.std(ddof=1) if len(best) > 1 else 0.0,
        "best": best.min(), "worst": best.max(), "median": np.median(best),
        "mean_error": np.nan if np.isnan(err).all() else np.nanmean(err),
        "success_rate": (sum(int(s) for s in known) / len(known)) if known else np.nan,
        "mean_time_s": np.mean([fnum(r["time_s"]) for r in rows]),
        "memory_mb": mem[0] if mem else np.nan,
        "runs": len(rows),
    }


def compare(ga_rows, ma_rows):
    """Paired Wilcoxon on best_f (same seed = same run index)."""
    runs = sorted(set(ga_rows) & set(ma_rows))
    g = np.array([fnum(ga_rows[i]["best_f"]) for i in runs])
    m = np.array([fnum(ma_rows[i]["best_f"]) for i in runs])
    diff = g - m
    scale = max(1.0, np.abs(np.concatenate([g, m])).max())
    if np.all(np.abs(diff) <= 1e-10 * scale):              #for identical results
        return 1.0, "="
    try:
        p = wilcoxon(g, m).pvalue
    except ValueError:
        p = 1.0
    if p >= ALPHA:
        return p, "="
    return p, "+" if np.median(diff) > 0 else "-"


def fmt(x):
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:.3e}" if (abs(x) >= 1e4 or (0 < abs(x) < 1e-2)) else f"{x:.4f}"


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})


def md_table(rows, cols, headers=None):
    headers = headers or cols
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(fmt(r[c]) if not isinstance(r[c], (int, str)) else str(r[c])
                                     for c in cols) + " |")
    return "\n".join(out)


def mean_history(conv_dir, alg, func, dim, runs):
    curves = []
    for r in runs:
        p = os.path.join(conv_dir, f"{alg}_{func}_d{dim}_r{r}.csv")
        if os.path.exists(p):
            curves.append(np.loadtxt(p, delimiter=",", skiprows=1, usecols=1, ndmin=1))
    if not curves:
        return None
    n = min(len(c) for c in curves)
    return np.mean([c[:n] for c in curves], axis=0)


def plot_category(cat, keys, data, conv_dir, out_dir):
    funcs = sorted({f for f, _ in keys if BENCHMARKS[f]["category"] == cat})
    if not funcs:
        return
    # one panel per function, at its largest dimension (hardest case)
    picks = [(f, max(d for ff, d in keys if ff == f)) for f in funcs]
    cols = min(4, len(picks))
    rows = int(np.ceil(len(picks) / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    for ax, (f, d) in zip(axes.flat, picks):
        f_opt = BENCHMARKS[f]["f_opt"]
        f_opt = f_opt(d) if callable(f_opt) else f_opt
        for alg, color in (("GA", "tab:blue"), ("MA", "tab:orange")):
            h = mean_history(conv_dir, alg, f, d, data[(f, d)][alg].keys())
            if h is None:
                continue
            y = h - f_opt if f_opt is not None else h - min(h.min(), 0)
            ax.plot(np.maximum(y, 1e-12), label=alg, color=color)
        ax.set_yscale("log")
        ax.set_title(f"{f} (d={d})", fontsize=9)
        ax.set_xlabel("generation", fontsize=8)
        ax.set_ylabel("f - f*" if f_opt is not None else "f (shifted)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)
    for ax in list(axes.flat)[len(picks):]:
        ax.axis("off")
    fig.suptitle(f"Mean convergence (10 runs) - {cat}")
    fig.tight_layout()
    slug = cat.lower().replace(" ", "_").replace(",", "").replace("/", "_")
    fig.savefig(os.path.join(out_dir, f"convergence_{slug}.png"), dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    for ax, (f, d) in zip(axes.flat, picks):
        vals = [[fnum(r["best_f"]) for r in data[(f, d)][a].values()] for a in ALGS]
        ax.boxplot(vals, tick_labels=ALGS)
        ax.set_title(f"{f} (d={d})", fontsize=9)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(picks):]:
        ax.axis("off")
    fig.suptitle(f"Final best_f over 10 runs - {cat}")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"boxplots_{slug}.png"), dpi=120)
    plt.close(fig)


def main(csv_path="results/results.csv"):
    base = os.path.dirname(csv_path)
    out_dir = os.path.join(base, "analysis")
    conv_dir = os.path.join(base, "convergence")
    os.makedirs(out_dir, exist_ok=True)
    data = load(csv_path)
    keys = sorted(data, key=lambda k: (CATEGORIES.index(BENCHMARKS[k[0]]["category"]), k[0], k[1]))

    summary, comparison = [], []
    cat = defaultdict(lambda: {"W": 0, "T": 0, "L": 0, "rank_GA": [], "rank_MA": [],
                               "succ_GA": [], "succ_MA": []})
    for f, d in keys:
        c = BENCHMARKS[f]["category"]
        s = {a: stats(list(data[(f, d)][a].values())) for a in ALGS}
        for a in ALGS:
            summary.append({"algorithm": a, "category": c, "function": f, "dim": d, **s[a]})
        p, verdict = compare(data[(f, d)]["GA"], data[(f, d)]["MA"])
        comparison.append({"category": c, "function": f, "dim": d,
                           "GA_mean": s["GA"]["mean"], "GA_std": s["GA"]["std"],
                           "MA_mean": s["MA"]["mean"], "MA_std": s["MA"]["std"],
                           "GA_success": s["GA"]["success_rate"], "MA_success": s["MA"]["success_rate"],
                           "p_value": p, "MA_vs_GA": verdict})
        cat[c][{"+": "W", "=": "T", "-": "L"}[verdict]] += 1
        # rank by mean (1 = better, 1.5 each on a tie)
        if verdict == "=":
            cat[c]["rank_GA"].append(1.5); cat[c]["rank_MA"].append(1.5)
        else:
            ma_better = verdict == "+"
            cat[c]["rank_MA"].append(1 if ma_better else 2)
            cat[c]["rank_GA"].append(2 if ma_better else 1)
        for a in ALGS:
            if not np.isnan(s[a]["success_rate"]):
                cat[c][f"succ_{a}"].append(s[a]["success_rate"])

    categories = []
    for c in CATEGORIES + ["All"]:
        groups = list(cat.values()) if c == "All" else ([cat[c]] if c in cat else [])
        if not groups:
            continue
        sumk = lambda k: sum(g[k] for g in groups)
        allk = lambda k: [x for g in groups for x in g[k]]
        categories.append({"category": c, "settings": sumk("W") + sumk("T") + sumk("L"),
                           "MA_wins": sumk("W"), "ties": sumk("T"), "MA_losses": sumk("L"),
                           "GA_success": np.mean(allk("succ_GA")), "MA_success": np.mean(allk("succ_MA")),
                           "GA_avg_rank": np.mean(allk("rank_GA")), "MA_avg_rank": np.mean(allk("rank_MA"))})

    s_cols = ["algorithm", "category", "function", "dim", "mean", "std", "best", "worst", "median",
              "mean_error", "success_rate", "mean_time_s", "memory_mb", "runs"]
    c_cols = list(comparison[0])
    k_cols = list(categories[0])
    write_csv(os.path.join(out_dir, "summary.csv"), summary, s_cols)
    write_csv(os.path.join(out_dir, "comparison.csv"), comparison, c_cols)
    write_csv(os.path.join(out_dir, "categories.csv"), categories, k_cols)

    for c in CATEGORIES:
        plot_category(c, keys, data, conv_dir, out_dir)

    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("# GA vs MA results\n\n")
        f.write(f"Wilcoxon signed-rank test, paired by seed, alpha = {ALPHA}. "
                "`+` = MA significantly better, `-` = GA significantly better, `=` = no significant "
                "difference. Success = best_f - f* < 1e-4.\n\n")
        f.write("## By category\n\n")
        f.write(md_table(categories, k_cols) + "\n\n")
        f.write("## Per function\n\n")
        f.write(md_table(comparison, ["category", "function", "dim", "GA_mean", "GA_std", "MA_mean",
                                      "MA_std", "GA_success", "MA_success", "p_value", "MA_vs_GA"]) + "\n")
    print("Wrote", out_dir)
    for r in categories:
        print(f"{r['category']:<22} W/T/L {r['MA_wins']}/{r['ties']}/{r['MA_losses']}  "
              f"success GA {r['GA_success']:.0%} MA {r['MA_success']:.0%}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Analyse GA vs MA results.")
    ap.add_argument("--results", default="results/results.csv")
    main(ap.parse_args().results)
