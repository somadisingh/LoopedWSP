"""E6 (Idea 3, state supervision): figures and table.

  figures/e6_accuracy_vs_size.png   accuracy against input size, one panel per task x student, one line per supervision
  figures/e6_state_error.png        written-state error on every test size: free running (final loop) and one step
                                    from the written state (did the student learn the loop body beyond training sizes?)
  results/e6/summary.md

For each (task, student, supervision) the lr chosen in the seed-0 sweep (scripts/e2_grid.py:e6_select, validation
accuracy only) is used, with every finished seed at that lr.

    python scripts/fig_e6.py
"""
import glob
import json
import os
import statistics as st
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, ROOT)
import e2_grid  # noqa: E402
from fig_e2 import GRAY, INK, MUTED, SIZE_LABEL, ci, trivial_rate  # noqa: E402
from fig_e3_e4 import TASKS  # noqa: E402

STUDENTS = {"std": "standard looped (E2 Fan) + state head", "wsp": "written architecture, fresh weights",
            "wsp_gain": "written architecture + learnable scale"}
SUP = {"ans": ("answer only", "#8a8a8a"), "final": ("+ final state", "#7b61ff"),
       "all": ("+ state after every loop", "#e0457b"), "step": ("one-step teacher forcing", "#00a3a3")}


def load():
    sel = e2_grid.e6_select()
    runs = defaultdict(list)  # (task, student, sup) -> [log]
    for (task, stu, sup) in [(t, s, p) for t in TASKS for s, p in e2_grid.E6_CONFIGS]:
        lr = sel.get((task, stu, sup))
        if lr is None:  # sweep unfinished: use the middle lr so partial results can still be looked at
            lr = e2_grid.E6_LR[stu][1]
        for p in sorted(glob.glob(os.path.join(e2_grid.E6_OUT, e2_grid.e6_name(task, stu, sup, lr, "*"), "log.json"))):
            L = json.load(open(p))
            if "test" in L:
                L["lr"] = lr
                runs[(task, stu, sup)].append(L)
    return runs, sel


def by_size(logs, key, ck="best"):
    sizes = [r["size"] for r in logs[0]["test"][ck]]
    return sizes, [[next(r for r in L["test"][ck] if r["size"] == n)[key] for L in logs] for n in sizes]


def accuracy_figure(runs):
    fig, axes = plt.subplots(len(TASKS), len(STUDENTS), figsize=(11.5, 8.2), sharey=True)
    for i, task in enumerate(TASKS):
        check_max = max(e2_grid_sizes(task))
        for j, stu in enumerate(STUDENTS):
            ax = axes[i, j]
            maj = None
            for sup, (label, colour) in SUP.items():
                logs = runs.get((task, stu, sup))
                if not logs:
                    continue
                sizes, acc = by_size(logs, "acc")
                mu = [st.mean(a) for a in acc]
                ax.fill_between(sizes, [min(a) for a in acc], [max(a) for a in acc], color=colour, alpha=0.15, lw=0)
                ax.plot(sizes, mu, color=colour, lw=1.8, marker="o", ms=3, label=f"{label} ({len(logs)} seeds)")
                maj = [trivial_rate(task, n) for n in sizes], sizes
            if maj:
                ax.axvspan(min(maj[1]) / 1.15, check_max, color="#f3f3f3", lw=0, zorder=0)
                ax.plot(maj[1], maj[0], color=GRAY, ls="--", lw=1, label="trivial (fixed answer)")
                ax.plot(maj[1], [1.0] * len(maj[1]), color=INK, lw=1, label="written network")
            ax.set_xscale("log", base=2)
            ax.set_ylim(-0.03, 1.05)
            if i == 0:
                ax.set_title(STUDENTS[stu], fontsize=9.5, color=INK)
            if j == 0:
                ax.set_ylabel(f"{task}: accuracy")
            if i == len(TASKS) - 1:
                ax.set_xlabel("input size")
            ax.text(0.98, 0.9, SIZE_LABEL[task], transform=ax.transAxes, ha="right", fontsize=8, color=MUTED)
    seen = {}
    for ax in axes.flat:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(lab.split(" (")[0], h)
    fig.legend(list(seen.values()), list(seen), loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.03),
               fontsize=8)
    fig.text(0.5, -0.02, "Fresh models trained with the written network's per-loop hidden states as extra targets. Gray "
             "band: training range. Lines: mean over seeds at the lr each setting won on validation; bands: min to max. "
             "Best validation checkpoint.", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "e6_accuracy_vs_size.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def e2_grid_sizes(task):
    from src import data
    return data.SIZES[task]["check"]


CAP = 1e6  # state errors above this (or inf / nan from overflow) are drawn at the cap: the state diverged


def capped(v):
    v = np.asarray(v, dtype=float)
    return np.where(np.isfinite(v), np.minimum(v, CAP), CAP)


def state_figure(runs):
    """Top: free-running error of the final state (students trained with state targets). Bottom: error of one loop
    applied to the written state (written-architecture students only). Colour = supervision, line style = student."""
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(2, len(TASKS), figsize=(11.5, 6.0))
    styles = {"std": "-", "wsp": "--", "wsp_gain": ":"}
    for j, task in enumerate(TASKS):
        check_max = max(e2_grid_sizes(task))
        for r, key in enumerate(("state_rms", "step_rms")):
            ax = axes[r, j]
            sizes_seen = []
            for stu, ls in styles.items():
                for sup, (label, colour) in SUP.items():
                    logs = runs.get((task, stu, sup))
                    if not logs or logs[0]["test"]["best"][0].get(key) is None:
                        continue
                    sizes, v = by_size(logs, key)
                    sizes_seen = sizes
                    ax.plot(sizes, [float(np.median(capped(a))) for a in v], color=colour, ls=ls, lw=1.6, marker="o",
                            ms=2.5)
            if sizes_seen:
                ax.axvspan(min(sizes_seen) / 1.15, check_max, color="#f3f3f3", lw=0, zorder=0)
            ax.axhline(CAP, color=GRAY, lw=0.8, ls="--")
            if j == 0:
                ax.text(0.02, CAP * 1.6, "diverged (capped at 1e6)", transform=ax.get_yaxis_transform(), fontsize=7,
                        color=MUTED, va="bottom")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.set_ylim(top=CAP * 10)
            ax.set_title(f"{task}: " + ("free running, error after the last loop" if r == 0 else
                                        "one loop applied to the written state"), fontsize=9.5, color=INK, loc="left")
            if j == 0:
                ax.set_ylabel("RMS error, scaled state units")
            if r == 1:
                ax.set_xlabel(f"input size ({SIZE_LABEL[task]})")
    handles = [Line2D([], [], color=c, lw=2, label=l) for k, (l, c) in SUP.items()] + \
        [Line2D([], [], color=INK, ls=ls, lw=1.6, label=STUDENTS[k]) for k, ls in styles.items()]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06), fontsize=8)
    fig.text(0.5, -0.03, "Median over seeds. Scaled units: each state coordinate divided by its largest value on "
             "training-range inputs, so 1 = an error as large as that coordinate's whole training range. Gray band: training range. One-loop error exists only "
             "for the written-architecture students.", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "e6_state_error.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def fmt(v):
    """Median over seeds; 'diverged' when it is above CAP or not finite."""
    m = float(np.median(capped(v)))
    return "diverged" if m >= CAP else f"{m:.3g}"


def table(runs, sel):
    lines = ["Seeds at the lr chosen on seed-0 validation (sweep scores in brackets). Range / longer: mean accuracy "
             "over the test sizes inside / beyond the training range, mean +- sd over seeds [95% t-interval]. State "
             "errors: RMS in scaled units, median over seeds of the mean over sizes; diverged = above 1e6 or overflow. Graph: longer-input accuracy at or below the majority answer (mostly unreachable) shows no generalization.", "",
             "| task | student | supervision | lr (sweep val) | seeds | range | longer | majority (longer) | "
             "final-state error, longer | one-step error, range -> longer |", "|---|---|---|---|---|---|---|---|---|---|"]
    for task in TASKS:
        for stu, sup in e2_grid.E6_CONFIGS:
            logs = runs.get((task, stu, sup))
            if not logs:
                continue
            ck = logs[0]["test"]["best"]
            ins = [st.mean(r["acc"] for r in L["test"]["best"] if not r["ood"]) for L in logs]
            ood = [st.mean(r["acc"] for r in L["test"]["best"] if r["ood"]) for L in logs]
            m, sd, h = ci(ood)
            maj = st.mean(trivial_rate(task, r["size"]) for r in ck if r["ood"])
            se = [st.mean(r["state_rms"] for r in L["test"]["best"] if r["ood"]) for L in logs] \
                if ck[0]["state_rms"] is not None else None
            sp_in = [st.mean(r["step_rms"] for r in L["test"]["best"] if not r["ood"]) for L in logs] \
                if ck[0]["step_rms"] is not None else None
            sp_out = [st.mean(r["step_rms"] for r in L["test"]["best"] if r["ood"]) for L in logs] \
                if ck[0]["step_rms"] is not None else None
            scores = sel.get(((task, stu, sup), "scores"), {})
            sc = ", ".join(f"{k}: {v:.2f}" for k, v in scores.items())
            lines.append(f"| {task} | {stu} | {sup} | {logs[0]['lr']} [{sc}] | {len(logs)} | {st.mean(ins):.3f} | "
                         f"{m:.3f} +- {0 if np.isnan(sd) else sd:.3f} [{max(0.0, m - (0 if np.isnan(h) else h)):.2f}, "
                         f"{min(1.0, m + (0 if np.isnan(h) else h)):.2f}] | {maj:.3f} | "
                         + (fmt(se) if se else "-") + " | "
                         + (f"{fmt(sp_in)} -> {fmt(sp_out)}" if sp_in else "-") + " |")
    open(os.path.join(e2_grid.E6_OUT, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    runs, sel = load()
    if not runs:
        sys.exit("no finished E6 runs in " + e2_grid.E6_OUT)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    accuracy_figure(runs)
    state_figure(runs)
    table(runs, sel)


if __name__ == "__main__":
    main()
