# Runs GA/MA for advanced_gui.py in a separate process.
# A separate process (not a thread) is used so the algorithm never slows down the
# window: Python threads share one lock (the GIL), processes do not.

from src.benchmarks import FUNCTIONS
from src import ga, ma


class StopRun(Exception):
    pass


def run_algorithms(name, dim, choice, params, messages, stop_event):
    # sends ("point", label, gen, best) while running, then one of
    # ("finished", results), ("stopped", results) or ("error", text)
    func, bounds = FUNCTIONS[name]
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
