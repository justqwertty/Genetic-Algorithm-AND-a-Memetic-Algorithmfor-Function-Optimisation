import tkinter as tk
from tkinter import ttk, messagebox

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import numpy as np

import csv
import multiprocessing
import os
import queue
import sys

# lets the file run with the VS Code Run button (python src/simple_gui.py)
# as well as with: python -m src.simple_gui
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

from src.benchmarks import FUNCTIONS
from src.gui_worker import run_algorithms

# the results table is saved here, so it is still there after closing the app
HISTORY_FILE = os.path.join(PROJECT_DIR, "gui_history.csv")
COLUMNS = ["dimension", "function", "ma_closeness", "ga_closeness", "winner"]

# known global minimum of each function (value, and where it is)
# source: https://www.sfu.ca/~ssurjano/optimization.html
# (best value f*, the value of every coordinate of x*)
KNOWN_OPTIMA = {
    "sphere": (0.0, 0.0),
    "rastrigin": (0.0, 0.0),
    "ackley": (0.0, 0.0),
    "rosenbrock": (0.0, 1.0),
    "griewank": (0.0, 0.0),
    "schwefel": (0.0, 420.9687),
}


def closeness_percent(best_x, optimum_coord, bounds):
    # how close the found point is to the known optimum point x*
    # 100% = exactly on x*, 0% = as far away as the search space allows
    x = np.asarray(best_x)
    x_star = np.full(len(x), optimum_coord)
    distance = np.linalg.norm(x - x_star)
    low, high = bounds
    farthest = max(abs(high - optimum_coord), abs(low - optimum_coord))
    max_distance = farthest * np.sqrt(len(x))
    return max(0.0, (1 - distance / max_distance) * 100)


# ---------- history (save / load) ----------

def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, newline="") as f:
        return list(csv.DictReader(f))


def save_history():
    with open(HISTORY_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(history)


# ---------- table ----------

def refresh_table():
    # empty the table, then refill it with the rows that match the filter
    table.delete(*table.get_children())
    chosen = filter_box.get()
    rows = [r for r in history if chosen == "All" or r["function"] == chosen]
    if sort_order is not None:
        rows = sorted(rows, key=lambda r: int(r["dimension"]), reverse=(sort_order == "desc"))
    for r in rows:
        table.insert("", "end", values=[r[c] for c in COLUMNS])


def sort_by_dimension():
    # each click flips between smallest-first and biggest-first
    global sort_order
    sort_order = "desc" if sort_order == "asc" else "asc"
    arrow = "▲" if sort_order == "asc" else "▼"
    table.heading("dimension", text=f"Dimension {arrow}")
    refresh_table()


def clear_history():
    if messagebox.askyesno("Clear history", "Delete all saved results?"):
        history.clear()
        save_history()
        refresh_table()


def add_to_history(name, dim, results):
    _, x_coord = KNOWN_OPTIMA[name]
    bounds = FUNCTIONS[name][1]
    closeness = {}
    for label in ("MA", "GA"):
        if label in results:
            r = results[label]
            closeness[label] = f"{closeness_percent(r['best_x'], x_coord, bounds):.4f}%"
        else:
            closeness[label] = "-"

    # winner = whichever got the lower (closer to optimum) value
    if "GA" in results and "MA" in results:
        ga_best, ma_best = results["GA"]["best_f"], results["MA"]["best_f"]
        winner = "MA" if ma_best < ga_best else "GA" if ga_best < ma_best else "Tie"
    else:
        winner = "-"

    history.append({
        "dimension": dim,
        "function": name,
        "ma_closeness": closeness["MA"],
        "ga_closeness": closeness["GA"],
        "winner": winner,
    })
    save_history()
    refresh_table()


# ---------- run button ----------

def run_clicked():
    # 1. read the inputs
    name = func_box.get()
    try:
        dim = int(dim_box.get())
    except ValueError:
        messagebox.showerror("Error", "Dimension must be a whole number")
        return

    choice = algo_var.get()

    # 2. start the chosen algorithm(s) in a separate process (see gui_worker.py),
    #    so the window does not freeze while they run
    current_run.update(name=name, dim=dim)
    run_button.config(state="disabled")
    output_label.config(text="Running...")
    multiprocessing.Process(target=run_algorithms, daemon=True,
                            args=(name, dim, choice, {}, messages, stop_event)).start()


def check_messages():
    # called every 100 ms: picks up the result when the worker process is done
    try:
        for _ in range(2000):  # read at most 2000 messages, so the window gets a turn
            msg = messages.get_nowait()
            if msg[0] == "finished":
                run_button.config(state="normal")
                show_results(current_run["name"], current_run["dim"], msg[1])
            elif msg[0] == "error":
                run_button.config(state="normal")
                output_label.config(text="")
                messagebox.showerror("Run failed", msg[1])
            # "point" messages (progress) are ignored in the simple GUI
    except queue.Empty:
        pass
    root.after(100, check_messages)


def show_results(name, dim, results):
    # 3. show the output: graph + text
    bounds = FUNCTIONS[name][1]
    optimum, x_coord = KNOWN_OPTIMA[name]
    ax.clear()
    ax.axhline(optimum if optimum > 0 else 1e-16, color="gray", linestyle="--",
               label=f"Known optimum ({optimum})")
    text = f"Known optimum: f = {optimum}\nat x = ({x_coord}, ..., {x_coord})\n\n"
    for label, result in results.items():
        ax.plot(result["history"], label=label)
        percent = closeness_percent(result["best_x"], x_coord, bounds)
        text += (f"{label} best: {result['best_f']:.3e}\n"
                 f"{label} error: {result['best_f'] - optimum:.3e}\n"
                 f"{label} closeness: {percent:.4f}%\n\n")

    ax.set_yscale("log")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Best fitness")
    ax.legend()
    canvas.draw()
    output_label.config(text=text)

    # 4. add a row to the history table
    add_to_history(name, dim, results)


# window
# only built when this file is run directly: the worker process re-imports
# this file on Windows and must not open a second window
if __name__ == "__main__":
    multiprocessing.freeze_support()
    root = tk.Tk()
    root.title("SimpleGUI GA&MA")
    root.minsize(1400, 620)  # big enough for inputs, graph and table

    # inputs (left side)
    left = tk.Frame(root, padx=10, pady=10)
    left.pack(side="left", fill="y")

    tk.Label(left, text="Function").pack()
    func_box = ttk.Combobox(left, values=list(FUNCTIONS), state="readonly")
    func_box.set("sphere")
    func_box.pack()

    tk.Label(left, text="Dimension").pack()
    dim_box = tk.Entry(left)
    dim_box.insert(0, "10")
    dim_box.pack()

    tk.Label(left, text="Algorithm").pack()
    algo_var = tk.StringVar(value="Both")
    for option in ["GA", "MA", "Both"]:
        ttk.Radiobutton(left, text=option, variable=algo_var, value=option).pack()

    run_button = tk.Button(left, text="Run", command=run_clicked)
    run_button.pack(pady=10)

    output_label = tk.Label(left, text="", justify="left", anchor="nw",
                            wraplength=220, width=32)
    output_label.pack(fill="x")

    # history table (right side)
    right = tk.Frame(root, padx=10, pady=10)
    right.pack(side="right", fill="y")

    tk.Label(right, text="History").pack()

    controls = tk.Frame(right)
    controls.pack(fill="x", pady=5)
    tk.Label(controls, text="Function:").pack(side="left")
    filter_box = ttk.Combobox(controls, values=["All"] + list(FUNCTIONS),
                              state="readonly", width=12)
    filter_box.set("All")
    filter_box.bind("<<ComboboxSelected>>", lambda event: refresh_table())
    filter_box.pack(side="left", padx=5)
    tk.Button(controls, text="Sort by dimension", command=sort_by_dimension).pack(side="left", padx=5)
    tk.Button(controls, text="Clear", command=clear_history).pack(side="left", padx=5)

    table_frame = tk.Frame(right)
    table_frame.pack(fill="both", expand=True)
    table = ttk.Treeview(table_frame, columns=COLUMNS, show="headings", height=25)
    headings = {"dimension": "Dimension", "function": "Function",
                "ma_closeness": "MA closeness", "ga_closeness": "GA closeness",
                "winner": "Winner"}
    widths = {"dimension": 75, "function": 85, "ma_closeness": 100,
              "ga_closeness": 100, "winner": 60}
    for col in COLUMNS:
        table.heading(col, text=headings[col])
        table.column(col, width=widths[col], anchor="center")
    table.heading("dimension", command=sort_by_dimension)  # clicking the header sorts too

    scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=table.yview)
    table.configure(yscrollcommand=scrollbar.set)
    scrollbar.pack(side="right", fill="y")
    table.pack(side="left", fill="both", expand=True)

    # graph (middle, takes the remaining space)
    fig = Figure(figsize=(6, 4))
    ax = fig.add_subplot(111)
    canvas = FigureCanvasTkAgg(fig, master=root)
    canvas.get_tk_widget().pack(side="left", fill="both", expand=True)

    # load saved results from last time
    history = load_history()
    sort_order = None
    refresh_table()

    # talking to the worker process
    messages = multiprocessing.Queue()
    stop_event = multiprocessing.Event()  # needed by the worker, not used here
    current_run = {}
    root.after(100, check_messages)

    root.mainloop()
