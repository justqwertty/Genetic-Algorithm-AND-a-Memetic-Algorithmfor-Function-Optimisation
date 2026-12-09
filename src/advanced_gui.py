import csv
import multiprocessing
import os
import queue
import random
import sys
import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# lets the file run with the VS Code Run button (python src/advanced_gui.py)
# as well as with: python -m src.advanced_gui
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

from src.benchmarks import BENCHMARKS, get_bounds, get_f_opt, get_x_opt
from src.gui_worker import (FUNCTION_NAMES, closeness_percent, fix_dim,
                             optimum_text, run_algorithms)

# the results table is saved here, so it is still there after closing the app
HISTORY_FILE = os.path.join(PROJECT_DIR, "advanced_gui_history.csv")
COLUMNS = ["dimension", "function", "crossover", "mutation", "mutation_rate",
           "ga_best", "ma_best", "ga_closeness", "ma_closeness",
           "ga_time", "ma_time", "seed", "winner"]
HEADINGS = {"dimension": "Dim", "function": "Function", "crossover": "Crossover",
            "mutation": "Mutation", "mutation_rate": "Mut. rate",
            "ga_best": "GA best", "ma_best": "MA best", "ga_closeness": "GA closeness",
            "ma_closeness": "MA closeness", "ga_time": "GA time (s)",
            "ma_time": "MA time (s)", "seed": "Seed", "winner": "Winner"}


# ---------- function information ----------
# formulas, optima and descriptions follow https://www.sfu.ca/~ssurjano/optimization.html
# (formulas are written to match the code in benchmarks.py)
FUNCTION_INFO = {
    "sphere": {
        "formula": r"$f(\mathbf{x}) = \sum_{i=1}^{d} x_i^2$",
        "optimum_x": 0.0,
        "about": "Bowl-shaped. One smooth minimum and no local minima, "
                 "so it is an easy sanity check.",
    },
    "rastrigin": {
        "formula": r"$f(\mathbf{x}) = 10d + \sum_{i=1}^{d} [x_i^2 - 10\cos(2\pi x_i)]$",
        "optimum_x": 0.0,
        "about": "Many local minima laid out in a regular grid. "
                 "Easy to get stuck in one of them.",
    },
    "ackley": {
        "formula": r"$f(\mathbf{x}) = -20\exp(-0.2\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2})"
                   r" - \exp(\frac{1}{d}\sum_{i=1}^{d}\cos(2\pi x_i)) + 20 + e$",
        "optimum_x": 0.0,
        "about": "Nearly flat outer region with many small bumps "
                 "and one deep hole in the centre.",
    },
    "rosenbrock": {
        "formula": r"$f(\mathbf{x}) = \sum_{i=1}^{d-1} [100(x_{i+1} - x_i^2)^2 + (x_i - 1)^2]$",
        "optimum_x": 1.0,
        "about": "Valley-shaped. Finding the valley is easy, "
                 "but moving along it to the minimum is hard. Needs d >= 2.",
    },
    "griewank": {
        "formula": r"$f(\mathbf{x}) = \sum_{i=1}^{d} \frac{x_i^2}{4000}"
                   r" - \prod_{i=1}^{d} \cos(\frac{x_i}{\sqrt{i}}) + 1$",
        "optimum_x": 0.0,
        "about": "Many widespread local minima that are regularly spaced. "
                 "Looks smooth when zoomed out.",
    },
    "schwefel": {
        "formula": r"$f(\mathbf{x}) = 418.9829d - \sum_{i=1}^{d} x_i \sin(\sqrt{|x_i|})$",
        "optimum_x": 420.9687,
        "about": "Many local minima. The best one is far from the next best, "
                 "near the edge of the search space.",
    },
}
# short description for every function without its own entry above, by SFU category
CATEGORY_ABOUT = {
    "Many Local Minima": "Many local minima: easy to get stuck before reaching the best one.",
    "Bowl-Shaped": "Bowl-shaped: one smooth minimum, no local minima.",
    "Plate-Shaped": "Plate-shaped: very flat, so the slope gives little guidance.",
    "Valley-Shaped": "Valley-shaped: easy to find the valley, hard to follow it to the minimum.",
    "Steep Ridges/Drops": "Steep ridges or drops: the minimum sits in a small, sharp region.",
    "Other": "Other shape (see the SFU page for its picture and formula).",
}


def closeness_text(percent):
    return "n/a" if percent is None else f"{percent:.4f}%"


# ---------- history (save / load) ----------

def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        # ga_x / ma_x (first two coordinates of the best point) are saved but not shown
        writer = csv.DictWriter(f, fieldnames=COLUMNS + ["ga_x", "ma_x"], restval="")
        writer.writeheader()
        writer.writerows(rows)


# ---------- function tab (formula + 3D picture) ----------

def show_function(event=None):
    name = func_box.get()
    b = BENCHMARKS[name]
    info = FUNCTION_INFO.get(name, {})
    func = b["func"]
    # the picture is drawn in the function's own size, or d = 2 for scalable ones;
    # for d > 2 only x1 and x2 change and the other coordinates stay at x*
    d_pic = b["dim"] or fix_dim(name, 2)[0]       # Powell's smallest size is 4
    low, high = get_bounds(name, d_pic)
    x_star = get_x_opt(name, d_pic)
    f_star = get_f_opt(name, d_pic)
    base = x_star if x_star is not None else (low + high) / 2

    func_fig.clear()

    # formula and facts at the top
    title = f"{name}   ({b['category']})"
    func_fig.text(0.5, 0.98, title, ha="center", va="top", fontsize=14, weight="bold")
    if "formula" in info:
        func_fig.text(0.5, 0.875, info["formula"], ha="center", va="center", fontsize=12)
    else:
        func_fig.text(0.5, 0.875, "Formula: see sfu.ca/~ssurjano/" , ha="center", va="center",
                      fontsize=10, color="gray")
    size = f"d = {b['dim']} only" if b["dim"] else "any d"
    rng = (f"[{low[0]:g}, {high[0]:g}]" if np.allclose(low, low[0]) and np.allclose(high, high[0])
           else ", ".join(f"x{i+1} in [{l:g}, {h:g}]" for i, (l, h) in enumerate(zip(low, high))))
    # range and optimum on separate lines, so long ones (e.g. Hartmann 6-D) fit the window
    func_fig.text(0.5, 0.785, f"Search range: {rng}     Size: {size}", ha="center", fontsize=8)
    func_fig.text(0.5, 0.76, optimum_text(name, d_pic), ha="center", fontsize=8, wrap=True)
    func_fig.text(0.5, 0.728, info.get("about", CATEGORY_ABOUT[b["category"]]),
                  ha="center", fontsize=9, style="italic")
    if d_pic > 2:
        pic_note = f"(slice through x*: only x1 and x2 change, the other {d_pic - 2} stay at x*)"
    elif b["dim"] is None:
        pic_note = "(picture shown for d = 2)"
    else:
        pic_note = ""
    func_fig.text(0.5, 0.697, pic_note, ha="center", fontsize=8, color="gray")

    styles = {"GA": dict(s=160, facecolors="none", edgecolors="blue", linewidths=2, zorder=3),
              "MA": dict(s=60, color="orange", edgecolor="black", zorder=4)}
    show_points = selected_test.get("function") == name

    if d_pic == 1:
        # 1-D function: a plain curve
        xs = np.linspace(low[0], high[0], 600)
        ax = func_fig.add_axes([0.08, 0.1, 0.62, 0.55])
        ax.plot(xs, [func(np.array([v])) for v in xs], color="tab:green")
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        if x_star is not None:
            ax.scatter([x_star[0]], [f_star], color="red", s=60, marker="*", zorder=5,
                       label="Global minimum")
        if show_points:
            for label in ("GA", "MA"):
                saved = selected_test.get(f"{label.lower()}_x", "")
                if saved:
                    px = float(saved.split(";")[0])
                    ax.scatter([px], [func(np.array([px]))], label=f"{label} best ({px:.4g})",
                               **styles[label])
        ax.legend(loc="upper left", bbox_to_anchor=(1.03, 1.0), fontsize=8)
        func_canvas.draw()
        return

    def f2(a, c):
        x = base.copy()
        x[0], x[1] = a, c
        return func(x)

    gx = np.linspace(low[0], high[0], 80)
    gy = np.linspace(low[1], high[1], 80)
    X, Y = np.meshgrid(gx, gy)
    Z = np.array([[f2(a, c) for a, c in zip(row_x, row_y)] for row_x, row_y in zip(X, Y)])
    ax3d = func_fig.add_axes([0.0, 0.0, 0.52, 0.66], projection="3d")
    ax3d.plot_surface(X, Y, Z, cmap="viridis", linewidth=0, alpha=0.9)
    ax3d.set_xlabel("x1")
    ax3d.set_ylabel("x2")
    ax3d.set_zlabel("f(x)", labelpad=8)

    # top-down map of the same function: points can never hide behind the surface here
    ax2d = func_fig.add_axes([0.53, 0.08, 0.27, 0.54])
    ax2d.contourf(X, Y, Z, levels=30, cmap="viridis")
    ax2d.set_xlabel("x1")
    ax2d.set_ylabel("x2")
    ax2d.set_title("Seen from above", fontsize=9)

    if x_star is not None:
        ax3d.scatter([x_star[0]], [x_star[1]], [f2(x_star[0], x_star[1])], color="red", s=40)
        ax2d.scatter([x_star[0]], [x_star[1]], color="red", s=40, marker="*", zorder=5,
                     label="Global minimum")

    # points of the selected test (from the history table), if any.
    # GA is a hollow ring and MA a smaller dot, so all stay visible when they overlap
    if show_points:
        for label in ("GA", "MA"):
            saved = selected_test.get(f"{label.lower()}_x", "")
            if saved:
                px, py = (float(v) for v in saved.split(";"))
                pz = f2(px, py)
                ax3d.scatter([px], [py], [pz], depthshade=False, **styles[label])
                ax2d.scatter([px], [py], label=f"{label} best\n({px:.3g}, {py:.3g})",
                             **styles[label])
        dim = selected_test["dimension"]
        note = f"Selected test: d = {dim}"
        if str(dim) not in ("1", "2"):
            note += " (only x1 and x2 of the best points are shown)"
        func_fig.text(0.5, 0.665, note, ha="center", fontsize=8, color="darkblue")

    ax2d.legend(loc="upper left", bbox_to_anchor=(1.03, 1.0), fontsize=8)
    func_canvas.draw()


# ---------- running in the background (so the window does not freeze) ----------
# the algorithm runs in another process (see gui_worker.py) and sends its
# progress back through a queue that the window checks every 100 ms

def read_inputs():
    # returns (name, dim, choice, params) or None if something is wrong
    name = func_box.get()
    try:
        dim = int(dim_box.get())
        pop = int(pop_box.get())
        mut_text = mut_rate_box.get().strip()
        evals_text = evals_box.get().strip()
        seed_text = seed_box.get().strip()
        params = {
            "pop_size": pop,
            "crossover": crossover_box.get(),
            "mutation": mutation_box.get(),
            "mutation_rate": float(mut_text) if mut_text else 1 / dim,
            "max_evals": int(evals_text) if evals_text else 10000 * dim,
            "seed": int(seed_text) if seed_text else random.randint(0, 99999),
        }
    except ValueError:
        messagebox.showerror("Input error", "Check the numbers: dimension, population, "
                             "evaluations and seed must be whole numbers.")
        return None
    if dim < 1:
        messagebox.showerror("Input error", "Dimension must be at least 1.")
        return None
    new_dim, note = fix_dim(name, dim)
    if note:
        messagebox.showinfo("Dimension changed", note)
        dim_box.delete(0, "end")
        dim_box.insert(0, str(new_dim))
        dim = new_dim
        if not mut_text:
            params["mutation_rate"] = 1 / dim
        if not evals_text:
            params["max_evals"] = 10000 * dim
    if pop < 2 or pop % 2 != 0:
        messagebox.showerror("Input error", "Population must be an even number, at least 2.")
        return None
    return name, dim, algo_var.get(), params


def run_clicked():
    inputs = read_inputs()
    if inputs is None:
        return
    name, dim, choice, params = inputs
    seed_box.delete(0, "end")
    seed_box.insert(0, str(params["seed"]))  # show the seed so the run can be repeated

    # reset the live graph
    live_data.clear()
    live_lines.clear()
    conv_ax.clear()
    f_opt = get_f_opt(name, dim)
    if f_opt is not None:
        # error f - f* on a log scale (works for negative optima too)
        conv_ax.set_yscale("log")
        conv_ax.set_ylabel("Error  f - f*")
        # reaching the optimum = error 0; a log scale cannot show 0, so the line sits at 1e-16
        conv_ax.axhline(1e-16, color="gray", linestyle="--",
                        label=f"Known optimum (f* = {f_opt:.6g})")
    else:
        conv_ax.set_ylabel("Best fitness (optimum unknown)")
    conv_ax.set_xlabel("Generation")
    conv_ax.set_title(f"{name}, d = {dim}")
    for label in (["GA", "MA"] if choice == "Both" else [choice]):
        live_data[label] = ([], [])
        live_lines[label], = conv_ax.plot([], [], label=label)
    conv_ax.legend()
    conv_canvas.draw()
    tabs.select(conv_tab)

    # progress bar: roughly one step per generation
    gens_per_algo = params["max_evals"] // params["pop_size"]
    progress["maximum"] = gens_per_algo * len(live_data)
    progress["value"] = 0

    current_run.update(name=name, dim=dim, seed=params["seed"], f_opt=f_opt,
                       crossover=params["crossover"], mutation=params["mutation"],
                       mutation_rate=params["mutation_rate"])
    stop_event.clear()
    run_button.config(state="disabled")
    stop_button.config(state="normal")
    status_label.config(text="Running...")
    output_label.config(text="")
    multiprocessing.Process(target=run_algorithms, daemon=True,
                            args=(name, dim, choice, params, messages, stop_event)).start()


def stop_clicked():
    stop_event.set()
    status_label.config(text="Stopping...")


def check_messages():
    # called every 100 ms by the window to pick up news from the worker thread
    changed = False
    try:
        # read at most 2000 messages per check, so the window always gets a turn
        for _ in range(2000):
            msg = messages.get_nowait()
            if msg[0] == "point":
                _, label, gen, best = msg
                xs, ys = live_data[label]
                xs.append(gen)
                f_opt = current_run.get("f_opt")
                ys.append(best if f_opt is None else max(best - f_opt, 1e-16))  # log cannot show 0
                changed = True
            elif msg[0] in ("finished", "stopped"):
                run_finished(msg[1], stopped=(msg[0] == "stopped"))
            elif msg[0] == "error":
                run_button.config(state="normal")
                stop_button.config(state="disabled")
                status_label.config(text="Error")
                messagebox.showerror("Run failed", msg[1])
    except queue.Empty:
        pass

    if changed:
        for label, (xs, ys) in live_data.items():
            live_lines[label].set_data(xs, ys)
        if stop_button["state"] == "normal":  # only while a run is going
            progress["value"] = sum(len(xs) for xs, _ in live_data.values())
        conv_ax.relim()
        conv_ax.autoscale_view()
        conv_canvas.draw_idle()
    root.after(100, check_messages)


def run_finished(results, stopped):
    run_button.config(state="normal")
    stop_button.config(state="disabled")
    progress["value"] = progress["maximum"]
    name, dim = current_run["name"], current_run["dim"]

    if stopped:
        status_label.config(text="Stopped (not saved to the table)")
        return
    status_label.config(text="Done")

    text = optimum_text(name, dim) + "\n\n"
    row = {"dimension": dim, "function": name, "seed": current_run["seed"],
           "crossover": current_run["crossover"], "mutation": current_run["mutation"],
           "mutation_rate": f"{current_run['mutation_rate']:.4g}"}
    for label in ("GA", "MA"):
        key = label.lower()
        if label in results:
            r = results[label]
            percent = closeness_text(closeness_percent(r["best_x"], name))
            text += (f"{label} best: {r['best_f']:.3e}\n"
                     f"{label} closeness: {percent}\n"
                     f"{label} time: {r['time_s']:.2f}s, evals: {r['evals']}\n\n")
            row[f"{key}_best"] = f"{r['best_f']:.3e}"
            row[f"{key}_closeness"] = percent
            row[f"{key}_time"] = f"{r['time_s']:.2f}"
            x = r["best_x"]
            x2 = x[1] if len(x) > 1 else 0.0  # 1-D runs have no x2
            row[f"{key}_x"] = f"{x[0]};{x2}"
        else:
            row[f"{key}_best"] = row[f"{key}_closeness"] = row[f"{key}_time"] = "-"

    if "GA" in results and "MA" in results:
        g, m = results["GA"]["best_f"], results["MA"]["best_f"]
        row["winner"] = "MA" if m < g else "GA" if g < m else "Tie"
    else:
        row["winner"] = "-"
    output_label.config(text=text)

    history.append(row)
    write_csv(HISTORY_FILE, history)
    refresh_table()
    show_test(row)  # mark the new results on the function picture


# ---------- table ----------

def refresh_table():
    table.delete(*table.get_children())
    table_rows.clear()
    chosen = filter_box.get()
    rows = [r for r in history if chosen == "All" or r["function"] == chosen]
    col = sort_state["column"]
    if col is not None:
        # rows without a value ("-" or empty) always go to the bottom
        filled = [r for r in rows if r.get(col, "") not in ("", "-")]
        empty = [r for r in rows if r.get(col, "") in ("", "-")]
        filled.sort(key=lambda r: sort_key(r[col]), reverse=(sort_state["order"] == "desc"))
        rows = filled + empty
    for r in rows:
        item = table.insert("", "end", values=[r.get(c, "") for c in COLUMNS])
        table_rows[item] = r  # remember which history row each table line is


def row_selected(event=None):
    selected = table.selection()
    if selected:
        show_test(table_rows[selected[0]])


def show_test(row):
    # draw the function of this test, with the GA/MA best points marked on it
    selected_test.clear()
    selected_test.update(row)
    func_box.set(row["function"])
    show_function()
    tabs.select(func_tab)


def function_changed(event=None):
    selected_test.clear()  # a different function: the old test points no longer apply
    show_function()


def sort_key(value):
    # numbers ("10", "3.2e-05", "99.98%") sort as numbers, everything else as text
    try:
        return (0, float(str(value).rstrip("%")), "")
    except ValueError:
        return (1, 0.0, str(value).lower())


def sort_by(col):
    # first click on a column: smallest first; clicking it again flips the order
    if sort_state["column"] == col:
        sort_state["order"] = "desc" if sort_state["order"] == "asc" else "asc"
    else:
        sort_state["column"], sort_state["order"] = col, "asc"
    arrow = " ▲" if sort_state["order"] == "asc" else " ▼"
    for c in COLUMNS:  # only the sorted column shows an arrow
        table.heading(c, text=HEADINGS[c] + (arrow if c == col else ""))
    refresh_table()


def clear_history():
    if messagebox.askyesno("Clear history", "Delete all saved results?"):
        history.clear()
        write_csv(HISTORY_FILE, history)
        refresh_table()


def export_table():
    path = filedialog.asksaveasfilename(defaultextension=".csv",
                                        filetypes=[("CSV files", "*.csv")])
    if path:
        write_csv(path, history)
        messagebox.showinfo("Exported", f"Saved {len(history)} rows to\n{path}")


# =================== window ===================
# the window is only built when this file is run directly. The worker process
# re-imports this file on Windows, and must not open a second window.
if __name__ == "__main__":
    multiprocessing.freeze_support()

    root = tk.Tk()
    root.title("AdvancedGUI GA&MA")
    root.minsize(1300, 800)

    # ----- inputs (left side) -----
    left = tk.Frame(root, padx=10, pady=10)
    left.pack(side="left", fill="y")


    def add_entry(label_text, default):
        tk.Label(left, text=label_text).pack(anchor="w")
        box = tk.Entry(left)
        box.insert(0, default)
        box.pack(fill="x")
        return box


    def add_choice(label_text, options):
        tk.Label(left, text=label_text).pack(anchor="w")
        box = ttk.Combobox(left, values=options, state="readonly")
        box.set(options[0])
        box.pack(fill="x")
        return box


    func_box = add_choice("Function", FUNCTION_NAMES)
    func_box.config(height=20)
    func_box.set("sphere")
    func_box.bind("<<ComboboxSelected>>", function_changed)
    dim_box = add_entry("Dimension", "10")
    pop_box = add_entry("Population (even)", "100")
    crossover_box = add_choice("Crossover", ["sbx", "blx"])
    mutation_box = add_choice("Mutation", ["polynomial", "gaussian"])
    mut_rate_box = add_entry("Mutation rate (blank = 1/d)", "")
    evals_box = add_entry("Max evaluations (blank = 10000*d)", "")
    seed_box = add_entry("Seed (blank = random)", "")

    tk.Label(left, text="Algorithm").pack(anchor="w", pady=(6, 0))
    algo_var = tk.StringVar(value="Both")
    for option in ["GA", "MA", "Both"]:
        ttk.Radiobutton(left, text=option, variable=algo_var, value=option).pack(anchor="w")

    buttons = tk.Frame(left)
    buttons.pack(fill="x", pady=8)
    run_button = tk.Button(buttons, text="Run", width=10, command=run_clicked)
    run_button.pack(side="left")
    stop_button = tk.Button(buttons, text="Stop", width=10, command=stop_clicked, state="disabled")
    stop_button.pack(side="left", padx=5)

    progress = ttk.Progressbar(left, length=220)
    progress.pack(fill="x")
    status_label = tk.Label(left, text="Ready")
    status_label.pack(anchor="w")

    output_label = tk.Label(left, text="", justify="left", anchor="nw", wraplength=230, width=34)
    output_label.pack(fill="x", pady=5)

    # ----- right side: tabs on top, table below -----
    right = tk.Frame(root, padx=5, pady=5)
    right.pack(side="left", fill="both", expand=True)

    tabs = ttk.Notebook(right)
    tabs.pack(fill="both", expand=True)

    func_tab = tk.Frame(tabs)
    tabs.add(func_tab, text="Function")
    # redrawing the function puts the 3D picture back to its starting angle and zoom
    tk.Button(func_tab, text="Reset view", command=show_function).pack(anchor="ne", padx=5, pady=3)
    func_fig = Figure(figsize=(7, 4.5))
    func_canvas = FigureCanvasTkAgg(func_fig, master=func_tab)
    func_canvas.get_tk_widget().pack(fill="both", expand=True)

    conv_tab = tk.Frame(tabs)
    tabs.add(conv_tab, text="Convergence (live)")
    conv_fig = Figure(figsize=(7, 4.5))
    conv_ax = conv_fig.add_subplot(111)
    conv_canvas = FigureCanvasTkAgg(conv_fig, master=conv_tab)
    conv_canvas.get_tk_widget().pack(fill="both", expand=True)

    # table controls
    controls = tk.Frame(right)
    controls.pack(fill="x", pady=(8, 3))
    tk.Label(controls, text="History   Function:").pack(side="left")
    filter_box = ttk.Combobox(controls, values=["All"] + FUNCTION_NAMES, state="readonly", width=16)
    filter_box.set("All")
    filter_box.bind("<<ComboboxSelected>>", lambda event: refresh_table())
    filter_box.pack(side="left", padx=5)
    tk.Label(controls, text="Sort by:").pack(side="left", padx=(10, 0))
    sort_box = ttk.Combobox(controls, values=[HEADINGS[c] for c in COLUMNS],
                            state="readonly", width=13)
    sort_box.bind("<<ComboboxSelected>>",
                  lambda event: sort_by(COLUMNS[sort_box.current()]))
    sort_box.pack(side="left", padx=5)
    tk.Button(controls, text="Export CSV", command=export_table).pack(side="left", padx=5)
    tk.Button(controls, text="Clear", command=clear_history).pack(side="left", padx=5)

    # table with scrollbars
    table_frame = tk.Frame(right)
    table_frame.pack(fill="both")
    table = ttk.Treeview(table_frame, columns=COLUMNS, show="headings", height=8)
    for col in COLUMNS:
        # clicking a column header sorts by that column
        table.heading(col, text=HEADINGS[col], command=lambda c=col: sort_by(c))
        table.column(col, width=90, anchor="center")
    table.bind("<<TreeviewSelect>>", row_selected)  # click a row to see it on the function
    y_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=table.yview)
    x_scroll = ttk.Scrollbar(table_frame, orient="horizontal", command=table.xview)
    table.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
    y_scroll.pack(side="right", fill="y")
    x_scroll.pack(side="bottom", fill="x")
    table.pack(side="left", fill="both", expand=True)

    # ----- start-up -----
    messages = multiprocessing.Queue()
    stop_event = multiprocessing.Event()
    live_data, live_lines = {}, {}
    current_run = {}
    sort_state = {"column": None, "order": "asc"}
    table_rows = {}     # table line id -> history row
    selected_test = {}  # the history row whose points are drawn on the function
    history = load_history()
    refresh_table()
    show_function()
    root.after(100, check_messages)

    root.mainloop()
