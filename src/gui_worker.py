# Runs GA/MA for the GUIs in a separate process, plus small helpers both GUIs share.
# A separate process (not a thread) is used so the algorithm never slows down the
# window: Python threads share one lock (the GIL), processes do not.

import numpy as np

from src.benchmarks import BENCHMARKS, CATEGORIES, get_bounds, get_f_opt, get_x_opt
from src import ga, ma

# all 47 SFU functions, grouped by category for the dropdowns
FUNCTION_NAMES = sorted(BENCHMARKS, key=lambda n: (CATEGORIES.index(BENCHMARKS[n]["category"]), n))


class StopRun(Exception):
    pass


def fix_dim(name, dim):
    """Return (dim, note). Fixed-size functions get their own size; Powell needs a
    multiple of 4. note explains any change ('' if none)."""
    fixed = BENCHMARKS[name]["dim"]
    if fixed is not None:
        return fixed, ("" if dim == fixed else f"{name} only exists in d = {fixed}, so d = {fixed} was used.")
    if name == "powell" and dim % 4:
        new = max(4, dim + (4 - dim % 4))
        return new, f"Powell needs d to be a multiple of 4, so d = {new} was used."
    if name in ("rosenbrock", "trid") and dim < 2:
        return 2, f"{name} needs d >= 2, so d = 2 was used."
    return dim, ""


def closeness_percent(best_x, name):
    """How close the found point is to the known optimum point x*.
    100% = exactly on x*, 0% = as far away as the search space allows.
    Returns None when x* is not known for this dimension."""
    x = np.asarray(best_x, float)
    d = len(x)
    x_star = get_x_opt(name, d)
    if x_star is None:
        return None
    low, high = get_bounds(name, d)
    farthest = np.maximum(np.abs(high - x_star), np.abs(low - x_star))   # per coordinate
    return max(0.0, (1 - np.linalg.norm(x - x_star) / np.linalg.norm(farthest)) * 100)


def optimum_text(name, d):
    f_opt, x_opt = get_f_opt(name, d), get_x_opt(name, d)
    f_txt = "unknown" if f_opt is None else f"{f_opt:.6g}"
    if x_opt is None:
        x_txt = "unknown"
    elif np.allclose(x_opt, x_opt[0]) and d > 3:
        x_txt = f"({x_opt[0]:.4g}, ..., {x_opt[0]:.4g})"
    else:
        x_txt = "(" + ", ".join(f"{v:.4g}" for v in x_opt) + ")"
    return f"Known optimum: f = {f_txt} at x = {x_txt}"


def run_algorithms(name, dim, choice, params, messages, stop_event):
    # sends ("point", label, gen, best) while running, then one of
    # ("finished", results), ("stopped", results) or ("error", text)
    func = BENCHMARKS[name]["func"]
    bounds = get_bounds(name, dim)
    algorithms = [("GA", ga), ("MA", ma)]
    if choice != "Both":
        algorithms = [a for a in algorithms if a[0] == choice]
    results = {}
    try:
        for label, module in algorithms:
            def callback(gen, best, label=label):
                if stop_event.is_set():
                    raise StopRun()
                messages.put(("point", label, gen, float(best)))
            results[label] = module.run(func, bounds, dim, params, callback)
        messages.put(("finished", results))
    except StopRun:
        messages.put(("stopped", results))
    except Exception as error:
        messages.put(("error", str(error)))
