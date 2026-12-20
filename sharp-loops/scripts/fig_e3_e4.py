"""E3 and E4 figures and tables.

  figures/e3_test_time_sharpening.png   accuracy (training range / longer inputs) under each test-time attention
                                        setting, per task and arm (dots: mean over seeds; bars: min to max)
  archive/first_pass/figures/e4_warm_start.png  warm start from the written weights: (a) accuracy on longer inputs against
                                        the SGD step in units of 2 / lambda_max, (b) against the perturbation size,
                                        (c) curvature at the start against the perturbation size
  results/e3b/summary.md; archive/first_pass/{figures/e4_warm_start.png, results/e4/summary.md} (first E4 grid, superseded)

    python scripts/fig_e3_e4.py
"""
import glob
import json
import os
import re
import statistics as st
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fig_e2 import ARMS, GRAY, INK, MUTED, trivial_rate  # noqa: E402  (same palette and style)

TASKS = ["parity", "chains", "graph"]
TASK_STYLE = {"parity": ("#257de0", "o"), "chains": ("#f47230", "s"), "graph": ("#00b894", "^")}
SETTINGS = ["plain", "t0.5", "t0.25", "t0.1", "logn", "logn_t0.5", "hard", "t0.5_first", "t0.5_last", "logn_first",
            "logn_last", "hard_first", "hard_last"]
SETTING_LABEL = {"plain": "plain", "t0.5": "T=0.5", "t0.25": "T=0.25", "t0.1": "T=0.1", "logn": "log-n",
                 "logn_t0.5": "log-n\nT=0.5", "hard": "hard", "t0.5_first": "T=0.5\nfirst", "t0.5_last": "T=0.5\nlast",
                 "logn_first": "log-n\nfirst", "logn_last": "log-n\nlast", "hard_first": "hard\nfirst",
                 "hard_last": "hard\nlast"}
E3_DIR = "results/e3b"  # rerun with the fixed log-n scaling and per-layer settings
FIRST = "archive/first_pass"  # first-pass E3-E5 (before the Dec 18 audit), superseded; the E4 panel is redrawn there


def mean_split(rows, task):
    ins = [r["acc"] for r in rows if not r["ood"]]
    ood = [r["acc"] for r in rows if r["ood"]]
    return st.mean(ins), st.mean(ood), st.mean(trivial_rate(task, r["size"]) for r in rows if r["ood"])


def e3():
    acc = defaultdict(list)  # (task, arm, setting) -> [(ins, ood)]
    maj = {}
    graph = defaultdict(list)  # (arm, setting) -> [(acc reachable, acc unreachable, share said unreachable)] (longer)
    for p in sorted(glob.glob(os.path.join(ROOT, E3_DIR, "*/log.json"))):
        L = json.load(open(p))
        c = L["config"]
        arm = "nonlooped8" if c["arm"] == "nonlooped" and c["layers"] == 8 else c["arm"]
        for key, rows in L["test"].items():
            s, mode = key.split("|")
            if c["arm"] == "yang" and mode != "b":
                continue
            ins, ood, m = mean_split(rows, c["task"])
            acc[(c["task"], arm, s)].append((ins, ood))
            maj[c["task"]] = m
            if c["task"] == "graph" and "acc_reachable" in rows[0]:
                o = [r for r in rows if r["ood"]]
                graph[(arm, s)].append(tuple(st.mean(r[k] for r in o) for k in
                                             ("acc_reachable", "acc_unreachable", "frac_said_unreachable")))
    if not acc:
        return
    settings = [s for s in SETTINGS if any(k[2] == s for k in acc)]
    fig, axes = plt.subplots(2, 3, figsize=(4.0 + 1.0 * len(settings) * 1.0, 5.2), sharey=True, sharex=True)
    x = np.arange(len(settings))
    for j, task in enumerate(TASKS):
        for i, part in enumerate(("training range", "longer inputs")):
            ax = axes[i, j]
            for k, (arm, (label, colour, marker)) in enumerate(ARMS.items()):
                pts = [acc.get((task, arm, s), []) for s in settings]
                if not any(pts):
                    continue
                mu = [st.mean(v[i] for v in p) if p else np.nan for p in pts]
                lo = [min(v[i] for v in p) if p else np.nan for p in pts]
                hi = [max(v[i] for v in p) if p else np.nan for p in pts]
                xs = x + (k - 1.5) * 0.13
                ax.vlines(xs, lo, hi, color=colour, lw=1.2, alpha=0.6)
                ax.plot(xs, mu, marker, color=colour, ms=5, mec="white", mew=0.6, ls="none",
                        label=label if (i, j) == (0, 0) else None)
            if i == 1 and task in maj:
                ax.axhline(maj[task], color=GRAY, ls="--", lw=1, label="trivial (fixed answer)" if j == 0 else None)
            ax.set_ylim(-0.03, 1.05)
            if i == 0:
                ax.set_title(task, loc="left", fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"accuracy, {part}")
            ax.set_xticks(x, [SETTING_LABEL[s] for s in settings], fontsize=7)
    handles = [h for ax in axes.flat for h in ax.get_legend_handles_labels()[0]]
    labels = [l for ax in axes.flat for l in ax.get_legend_handles_labels()[1]]
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.5, -0.02, "Test-time attention: temperature T < 1 sharpens, log-n multiplies the logits by "
             "max(1, log n / log n_train) (unchanged inside the training range), hard puts equal weight on the arg-max "
             "keys;\n'first' / 'last': in that layer only. Yang arm at its trained loop count b. Dots: mean over seeds; "
             "bars: min to max.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "e3_test_time_sharpening.png"), dpi=200, bbox_inches="tight")
    lines = ["| task | arm | setting | seeds | training range | longer inputs |", "|---|---|---|---|---|---|"]
    for task in TASKS:
        for arm in ARMS:
            for s in settings:
                v = acc.get((task, arm, s))
                if v:
                    lines.append(f"| {task} | {arm} | {s} | {len(v)} | {st.mean(a for a, _ in v):.3f} | "
                                 f"{st.mean(b for _, b in v):.3f} |")
    if graph:
        lines += ["", "Graph, longer inputs: accuracy on reachable and on unreachable queries, and the share of "
                  "'unreachable' answers (the majority answer; mean over sizes and seeds).", "",
                  "| arm | setting | reachable | unreachable | said unreachable |", "|---|---|---|---|---|"]
        for arm in ARMS:
            for s in settings:
                v = graph.get((arm, s))
                if v:
                    lines.append(f"| {arm} | {s} | " + " | ".join(f"{st.mean(x[i] for x in v):.3f}" for i in range(3))
                                 + " |")
    open(os.path.join(ROOT, E3_DIR, "summary.md"), "w").write("\n".join(lines) + "\n")


def e4():
    runs = defaultdict(list)  # (task, tag) -> [dict]
    for p in sorted(glob.glob(os.path.join(ROOT, FIRST, "results/e4/e4_*/log.json"))):
        m = re.match(r"e4_([a-z]+)_(.*)_s(\d)$", os.path.basename(os.path.dirname(p)))
        L = json.load(open(p))
        if "test" not in L:
            continue
        ins = st.mean(r["acc"] for r in L["test"] if not r["ood"])
        ood = st.mean(r["acc"] for r in L["test"] if r["ood"])
        lam0 = L["lambda_max"]["start"]
        runs[(m.group(1), m.group(2))].append({"ins": ins, "ood": ood, "lam0": lam0, "lr": L["config"]["lr"]})
    if not runs:
        return
    agg = lambda v, k: (st.mean(r[k] for r in v), min(r[k] for r in v), max(r[k] for r in v))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.4))
    cs = [0.1, 0.3, 1, 3, 10]
    for task in TASKS:
        colour, marker = TASK_STYLE[task]
        for r, ls, fill in (("30", "-", colour), ("1", "--", "white")):
            pts = [agg(runs[(task, f"a0_r{r}_c{c:g}")], "ood") for c in cs if runs.get((task, f"a0_r{r}_c{c:g}"))]
            if not pts:
                continue
            mu, lo, hi = zip(*pts)
            axes[0].fill_between(cs[:len(mu)], lo, hi, color=colour, alpha=0.12, lw=0)
            axes[0].plot(cs[:len(mu)], mu, ls=ls, marker=marker, color=colour, mfc=fill, ms=5, lw=1.8,
                         label=f"{task}, readout x{r}")
    axes[0].axvline(1, color=GRAY, lw=1, ls=":")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("SGD step  /  (2 / lambda_max at start)")
    axes[0].set_ylabel("accuracy on longer inputs")
    axes[0].set_title("(a) exact written weights", loc="left", fontsize=10, color=INK)
    alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
    for task in TASKS:
        colour, marker = TASK_STYLE[task]
        base = runs.get((task, "a0_r30_c0.3"))
        xs, pts, lams = [], [], []
        for a in alphas:
            v = runs.get((task, f"a{a:.0e}".replace("e-0", "e-") + "_r30_c0.3"))
            if v:
                xs.append(a)
                pts.append(agg(v, "ood"))
                lams.append(st.median(abs(r["lam0"]) for r in v if r["lam0"] == r["lam0"]) if any(
                    r["lam0"] == r["lam0"] for r in v) else np.nan)
        if not xs:
            continue
        mu, lo, hi = zip(*pts)
        axes[1].fill_between(xs, lo, hi, color=colour, alpha=0.12, lw=0)
        axes[1].plot(xs, mu, marker=marker, color=colour, ms=5, lw=1.8, label=task)
        if base:
            axes[1].plot([3e-7], [agg(base, "ood")[0]], marker=marker, color=colour, ms=6, mfc="white")
            axes[2].plot([3e-7], [st.median(abs(r["lam0"]) for r in base)], marker=marker, color=colour, ms=6,
                         mfc="white")
        axes[2].plot(xs, lams, marker=marker, color=colour, ms=5, lw=1.8, label=task)
    for ax in axes[1:]:
        ax.set_xscale("log")
        ax.set_xlabel("perturbation  alpha  (open marker: alpha = 0)")
        ax.set_xticks([3e-7] + alphas, ["0"] + [f"1e{int(np.log10(a))}" for a in alphas])
    axes[1].set_ylabel("accuracy on longer inputs")
    axes[1].set_title("(b) start = (1-alpha) written + alpha random", loc="left", fontsize=10, color=INK)
    axes[2].set_yscale("log")
    axes[2].set_ylabel("|lambda_max| at start")
    axes[2].set_title("(c) curvature at the start", loc="left", fontsize=10, color=INK)
    for ax in axes[:2]:
        ax.set_ylim(-0.03, 1.05)
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower left")
    axes[2].legend(frameon=False, fontsize=8)
    fig.text(0.5, -0.08, "3000 SGD steps (momentum 0.9), 3 seeds; lines: mean, bands: min to max. Readout x30 scales "
             "the written readout (same answers) so the start is near a loss minimum. (b), (c) use readout x30 and "
             "step 0.3 x 2 / lambda_max.\nParity with readout x30 starts almost flat (lambda_max ~ 1e-4), so its step hits the cap "
             "of 1 at every multiple and its line in (a) is one setting repeated.", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, FIRST, "figures", "e4_warm_start.png"), dpi=200, bbox_inches="tight")
    lines = ["| task | start | seeds | training range | longer inputs | median lambda_max at start | step |",
             "|---|---|---|---|---|---|---|"]
    for (task, tag), v in sorted(runs.items()):
        lam = [r["lam0"] for r in v if r["lam0"] == r["lam0"]]
        lines.append(f"| {task} | {tag} | {len(v)} | {agg(v, 'ins')[0]:.2f} | {agg(v, 'ood')[0]:.2f} | "
                     f"{st.median(lam) if lam else float('nan'):.1e} | {st.median(r['lr'] for r in v):.1e} |")
    open(os.path.join(ROOT, FIRST, "results/e4/summary.md"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--e3", default=E3_DIR)
    a = ap.parse_args()
    E3_DIR = a.e3
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    e3()
    e4()
