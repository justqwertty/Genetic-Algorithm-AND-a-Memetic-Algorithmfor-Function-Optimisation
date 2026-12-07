# TA meeting prep: Phase 2 (TA Reem Taha, Group 55, Project 16)
Due: **Wed 9 Dec 2026, 11:59 PM.** You submit the report (25–35 pages, Arial 12, 1.5 spacing) and the implementation ZIP.

---

## Part 1: What to show, in this order (~10 min)

1. **One-line pitch:** "GA vs MA (GA plus Solis-Wets local search) on continuous benchmarks, both given the same fitness-evaluation budget."
2. **Code tour** (open in this order):
   - `src/benchmarks.py`: the functions, their bounds and their known optima.
   - `tests/test_benchmarks.py`: every function is checked at its optimum (the TA asked for this).
   - `src/operators.py`: selection, crossover and mutation, which both algorithms share.
   - `src/ga.py`, then `src/ma.py`. Point at the line where **local search evaluations are added to `evals`**. This is your fairness argument.
   - `src/experiments.py`: GA and MA use the same seed, 10 runs, and D = 10/30/50.
3. **Results:** `results_correctness/results.csv`, plus the mean/best/worst table in `TA_CHECKLIST_REVIEW.md`. Headline: the MA wins on most functions, neither solves Schwefel, and Griewank is close.
4. **Next steps:** expand to 27 functions (see `BENCHMARK_PLAN.md`), build the analysis script and plots, build the GUI, write the report.

---

## Part 2: Questions to ask her

### Scope
- [ ] Is it OK to keep the **main set at 27 functions with all 47 in an appendix**? Or is ~15 enough, given Testing & Evaluation is only 4 marks?
- [ ] Should search ranges follow **our papers** (e.g. Sphere ±100) or the **SFU site** (±5.12)?
- [ ] For the template's "at least 3 problem sizes", are **D = 10/30/50** fine? Can fixed-dimension functions (Branin, Hartmann) stay at their native size?

### Template-specific
- [ ] **GUI:** the template expects one (sections 2.2 and 5.5, with screenshots of input, algorithm choice, visualisation, side-by-side comparison and export). **I found no GUI in the repo.** Ask how much is expected. Would a simple Streamlit or Tkinter app be enough?
- [ ] **Table 5.2** asks for *mean time (ms), memory (MB), success rate (%)*. What should "success" mean? You currently use `best_f < 1e-4`. Does she want a different threshold per function?
- [ ] **Section 6.3** requires discussing *Okafor & Lindqvist (2019), "Stochastic lattice pruning for heuristic search", J. Adaptive Search Systems*. **I couldn't confirm this paper exists, and it's about pruning, not GA/MA.** Ask her politely where to find it, or whether it's a placeholder. Don't invent results for it.
- [ ] **4.2 Dataset:** can you write "not applicable, standard benchmark functions (SFU library)"?
- [ ] **5.3 Complexity:** is an O(G · N · D) style analysis plus measured time-vs-D enough?

### Tuning (your 2 weeks)
- [ ] Is the tuning process acceptable? See Part 3 for what she may push on.
- [ ] Should **both** algorithms be tuned equally, or is GA with defaults plus MA with tuned local search fine?

### Admin
- [ ] Does the AI-use declaration (Appendix D) need the **exact prompts**? The template says yes, so keep a log.

---

## Part 3: What she'll probably ask you (and draft answers)

| Likely question | Your answer / where to point |
|---|---|
| Is the comparison fair? | Same seed, so the same starting population. Same `max_evals = 10000·D`. Local search evaluations are counted in the budget (`ma.py`). |
| How do you know the functions are correct? | Each one is unit-tested at its known optimum (`tests/test_benchmarks.py`). |
| How did you tune? | `ls_rho 0.05→0.001, ls_top_k 3→1, ls_every 5→10, ls_steps 30→50`. Be ready to say **why** each change helped. |
| Why Solis-Wets? | It needs no gradient, adapts its step size (×2 after 5 successes, ÷2 after 3 failures), and is cheap per step. |
| Why SBX + polynomial mutation? | They're the standard real-coded operators (Deb), and BLX and Gaussian are also implemented as alternatives. |
| Why does the MA lose / tie sometimes? | Schwefel's global optimum is far from the next-best local minima, so local search only polishes the wrong basin. Griewank: the GA already gets close. |
| What's the weird MA Sphere d=10 run (2.87)? | **Look into this before the meeting.** If you can't explain it, she will notice. |
| Who did what? | This must match the Git history and meeting minutes (Appendix A/B). |

### ⚠️ Weak spots in the tuning she may poke at
- The tuning log says **"seed 0, single run, exploratory"**. That's one run with one seed, which is weak evidence. A quick fix: rerun the before/after configurations with 5–10 seeds on 2–3 functions and report the mean.
- **Only the MA was tuned.** The GA uses defaults. That can look like the comparison was tilted toward the MA. Either tune the GA's main parameters too (population size, mutation rate) or justify the defaults from the literature.
- **Tuning on the same functions you report.** If possible, tune on a couple of functions *not* in the main results, or say this openly as a limitation in 6.5.
- `ls_rho = 0.001` is a very small step (0.1% of the range). It's great for polishing, but it explains why the MA can't escape basins on Schwefel. That's worth saying yourself before she does.

So is it tuned correctly? The changes are sensible, and the results show the MA clearly ahead on Rastrigin, Ackley, Rosenbrock and Sphere at D = 30/50. But the evidence that the tuning *helped* is currently one run with one seed. Back it up with multiple seeds and it's defensible.

---

## Part 4: Report plan (template → what you have → what's missing)

| Section | What you have | To do |
|---|---|---|
| 1 Exec summary | n/a | Write it last |
| 2.1–2.4 Intro, market, Phase 1 summary | Phase 1 report | Shorten Phase 1 to 1 page; the market table must list real apps (e.g. pymoo, DEAP, MATLAB GA toolbox) |
| 2.5 Objectives | the plan | Short paragraph |
| 3 Methodology (3–4 pp per algorithm) | the code | Pseudocode and flowchart for GA and MA, hand-drawn or made by the team; key-functions table with "written by" |
| 4.1 Test cases | `BENCHMARK_PLAN.md` | A table of functions × D |
| 4.3 Parameters | defaults in `ga.py`/`ma.py`, tuning log | A table with a "how chosen" column (this is where your tuning goes) |
| 4.4 Environment | n/a | CPU, RAM, OS, Python 3.13, numpy version, 10 runs |
| 5.1–5.2 Results | `results.csv` | Analysis script: mean, std, best, worst, time in ms, memory, success %; plots on shared axes |
| 5.3–5.4 Complexity & scalability | time per D in the CSV | Big-O table plus a time-vs-D plot |
| 5.5 GUI | **❌ missing** | Build the GUI and take screenshots |
| 6 Discussion | the results | The why behind wins and losses; literature comparison including the Okafor paper (once clarified) |
| 7–8 Future work, refs | n/a | IEEE style |
| App. A–D | `Contributions.md` | Team roles, meeting minutes (**start logging now**), AI declaration |

### Suggested split (5 people)

| Person | Sections |
|---|---|
| A | 3.1 GA methodology plus flowchart |
| B | 3.2 MA methodology plus flowchart |
| C | 4 Setup plus 5.1–5.2 results/plots |
| D | 5.3–5.5 complexity, scalability and GUI |
| E | 2 Intro, 6 Discussion, 7, references |

Everyone does their own row in Appendix A and signs Appendix D.

---

## Before the meeting (tonight)
- [ ] Figure out the MA Sphere d=10 outlier (one run at 2.87).
- [ ] Have `results_correctness/results.csv` and the summary table open.
- [ ] Know whether a GUI exists anywhere outside this repo.
- [ ] Bring this list.
