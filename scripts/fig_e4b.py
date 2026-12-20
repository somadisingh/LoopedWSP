"""Second E4 grid (results/e4b): figures and table.

Every run is classified before looking at the results by two questions, each against its own step-0 values:
  trained?  the loss on a fixed batch of training-range inputs fell by at least 10% (end / start <= 0.9)
  kept?     accuracy did not drop by more than 0.02, both in the training range and on longer inputs
A written solution that gradient descent keeps while it still lowers the loss is "trained and kept"; "kept" without
training means the weights barely moved. Starts that already fail inside the training range (accuracy < 0.9 at step
0, e.g. large perturbations) are "broken-start" and not judged.

  figures/e4b_step_size.png   SGD + momentum, step k * 2 (1 + momentum) / lambda_max (k = 1: quadratic stability
                              bound), and Adam: accuracy on longer inputs and loss change against the step size
  figures/e4b_starts.png      perturbed, softened and shrinking starts: accuracy on longer inputs at step 0 and after
  results/e4b/summary.md

    python scripts/fig_e4b.py [--dir results/e4b]
"""
import argparse
import glob
import json
import math
import os
import re
import statistics as st
import sys
from collections import Counter, defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fig_e2 import GRAY, INK, MUTED  # noqa: E402
from fig_e3_e4 import TASK_STYLE, TASKS  # noqa: E402

R_RAMP = {"1": "#9cc3f0", "3": "#3f8ee6", "10": "#0d3570"}  # readout scale: one hue, light to dark
TRAINED, KEEP_TOL = 0.9, 0.02


def split(rows):
    ins = [r["acc"] for r in rows if not r["ood"]]
    ood = [r["acc"] for r in rows if r["ood"]]
    return (st.mean(ins) if ins else np.nan), (st.mean(ood) if ood else np.nan)


def load(d):
    runs = defaultdict(list)  # (task, tag) -> [run summary]
    for p in sorted(glob.glob(os.path.join(ROOT, d, "e4b_*", "log.json"))):
        m = re.match(r"e4b_([a-z]+)_(.*)_s(\d)$", os.path.basename(os.path.dirname(p)))
        L = json.load(open(p))
        if "test" not in L:
            continue
        c = L["config"]
        r = {"seed": int(m.group(3)), "cfg": c, "invalid": L.get("invalid"),
             "lam0": L["curvature"]["start"]["lam"], "conv0": L["curvature"]["start"]["converged"],
             "sym0": L["curvature"]["start"]["sym"], "lr": c["lr"]}
        r["id0"], r["ood0"] = split(L["test0"])
        if r["invalid"]:
            r.update(id1=np.nan, ood1=np.nan, ratio=np.nan, move=np.nan, skipped=0)
        else:
            r["id1"], r["ood1"] = split(L["test"])
            s0, s1 = L.get("start_loss", np.nan), L.get("end_loss", np.nan)
            r["ratio"] = s1 / s0 if (s0 and math.isfinite(s0) and s1 is not None and math.isfinite(s1)) else np.inf
            w0, w1 = L["history"][0]["weights"], L["history"][-1]["weights"]
            r["move"] = max((abs(w1[g]["dist"] - w0[g]["dist"]) for g in w1 if g != "out"), default=np.nan)
            r["skipped"] = L["history"][-1].get("skipped_nonfinite", 0)
        tr = r["ratio"] <= TRAINED
        kept = (r["id1"] >= r["id0"] - KEEP_TOL) and (r["ood1"] >= r["ood0"] - KEEP_TOL)
        r["outcome"] = ("invalid" if r["invalid"] else "broken-start" if r["id0"] < 0.9 else
                        ("trained+kept" if tr else "no-train+kept") if kept else
                        ("trained+lost" if tr else "no-train+lost"))
        runs[(m.group(1), m.group(2))].append(r)
    return runs


CLIP = 1e4  # loss ratios above this (including diverged runs) are drawn at the top of the panel


def band(ax, xs, vals, colour, ls="-", marker="o", label=None, fill=None, clip=None):
    if clip:
        vals = [[min(v, clip) if not np.isnan(v) else v for v in vs] for vs in vals]
    vals = [[v for v in vs if np.isfinite(v)] for vs in vals]
    keep = [i for i, v in enumerate(vals) if v]
    if not keep:
        return
    xs, vals = [xs[i] for i in keep], [vals[i] for i in keep]
    ax.fill_between(xs, [min(v) for v in vals], [max(v) for v in vals], color=colour, alpha=0.15, lw=0)
    ax.plot(xs, [st.mean(v) for v in vals], ls=ls, marker=marker, color=colour, mfc=fill or colour, ms=4.5, lw=1.8,
            label=label)


def step_figure(runs, out):
    ks = [0.01, 0.1, 0.3, 0.6, 0.9, 1.2, 2, 5, 20]
    lrs = [1e-11, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4]
    fig, axes = plt.subplots(2, 6, figsize=(17.5, 5.6), sharex="col")
    for j, task in enumerate(TASKS):
        a_acc, a_loss = axes[0, j], axes[1, j]
        b_acc, b_loss = axes[0, 3 + j], axes[1, 3 + j]
        for r, colour in R_RAMP.items():
            vs = [runs.get((task, f"exact_r{r}_sgd_k{k:g}"), []) for k in ks]
            band(a_acc, ks, [[x["ood1"] for x in v] for v in vs], colour, label=f"readout x{r}")
            band(a_loss, ks, [[x["ratio"] for x in v] for v in vs], colour, clip=CLIP)
            ood0 = [x["ood0"] for v in vs for x in v]
            if ood0:
                a_acc.axhline(st.mean(ood0), color=colour, lw=0.8, ls=":")
        for r, colour in (("1", R_RAMP["1"]), ("10", R_RAMP["10"])):
            vs = [runs.get((task, f"exact_r{r}_adam{lr:.0e}".replace("e-0", "e-")), []) for lr in lrs]
            band(b_acc, lrs, [[x["ood1"] for x in v] for v in vs], colour, label=f"readout x{r}")
            band(b_loss, lrs, [[x["ratio"] for x in v] for v in vs], colour, clip=CLIP)
        for ax in (a_acc, a_loss):
            ax.axvline(1, color=GRAY, lw=1, ls="--")
        for ax in (a_acc, b_acc):
            ax.set_ylim(-0.03, 1.05)
            ax.set_title(f"{task}: {'SGD' if ax is a_acc else 'Adam'}", fontsize=10, color=INK)
        for ax in (a_loss, b_loss):
            ax.set_yscale("log")
            ax.set_ylim(0.1, CLIP * 2)
            ax.axhline(1, color=GRAY, lw=0.8)
            ax.axhline(TRAINED, color=GRAY, lw=0.8, ls=":")
        for ax in axes[:, j]:
            ax.set_xscale("log")
        for ax in axes[:, 3 + j]:
            ax.set_xscale("log")
        a_loss.set_xlabel("SGD step k (units of the bound)")
        b_loss.set_xlabel("Adam step size")
    axes[0, 0].set_ylabel("accuracy on longer inputs\n(dotted: at step 0)")
    axes[1, 0].set_ylabel("training loss, end / start\n(fixed batch; dotted: 0.9)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.text(0.5, -0.04, "Starting from the exact written weights (readout scaled by 1, 3 or 10; same answers). 3000 "
             "steps, 3 seeds: lines are means, bands min to max. Dashed line: k = 1, the stability bound for SGD with "
             "momentum 0.9 on a quadratic. A run that lowers the loss below the dotted 0.9 line and keeps its "
             "accuracy\nwould show gradient descent keeping the written solution while training; runs above the "
             "line did not train. Ratios above 1e4, including diverged runs, are drawn at 1e4. SGD step k: the step in units of "
             "2 (1 + momentum) / lambda_max.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "e4b_step_size.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def starts_figure(runs, taus):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.6))
    alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    shrinks = [1e-6, 1e-5, 1e-4]
    for task in TASKS:
        colour, marker = TASK_STYLE[task]
        vs = [runs.get((task, f"mult{a:.0e}".replace("e-0", "e-") + "_r10_sgd_k0.3"), []) for a in alphas]
        band(axes[0], alphas, [[x["ood0"] for x in v] for v in vs], colour, ls=":", marker=marker, fill="white")
        band(axes[0], alphas, [[x["ood1"] for x in v] for v in vs], colour, marker=marker, label=task)
        vs = [runs.get((task, f"exact_r10_sgd_k0.3_shrink{s:.0e}".replace("e-0", "e-")), []) for s in shrinks]
        band(axes[2], shrinks, [[x["ood1"] for x in v] for v in vs], colour, marker=marker, label=task)
        base = runs.get((task, "exact_r10_sgd_k0.3"), [])
        if base:
            axes[2].plot([3e-7], [st.mean(x["ood1"] for x in base)], marker=marker, color=colour, mfc="white", ms=6)
    labels = []
    for i, task in enumerate(TASKS):
        colour, marker = TASK_STYLE[task]
        for jj, tau in enumerate(taus[task]):
            for kk, opt in enumerate(("sgd_k0.3", "sgd_k0.9", "adam1e-8", "adam1e-6")):
                v = runs.get((task, f"soft{tau}_r10_{opt}"), [])
                x = i * 9 + jj * 4.5 + kk
                if v:
                    axes[1].plot([x, x], [st.mean(r["ood0"] for r in v), st.mean(r["ood1"] for r in v)], color=colour,
                                 lw=1.2)
                    axes[1].plot([x], [st.mean(r["ood0"] for r in v)], marker=marker, color=colour, mfc="white", ms=5)
                    axes[1].plot([x], [st.mean(r["ood1"] for r in v)], marker=marker, color=colour, ms=5)
                labels.append((x, f"{task} tau={tau} {opt.replace('_', ' ')}"))
    axes[1].set_xticks([x for x, _ in labels], [lab for _, lab in labels], rotation=90, fontsize=6)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("relative perturbation alpha (each entry times 1 + alpha N(0,1))")
    axes[0].set_title("(a) perturbed start (open: step 0, filled: after)", loc="left", fontsize=10, color=INK)
    axes[1].set_title("(b) softened start (open: step 0, filled: after)", loc="left", fontsize=10, color=INK)
    axes[2].set_xscale("log")
    axes[2].set_xticks([3e-7] + shrinks, ["0"] + [f"1e{int(np.log10(s))}" for s in shrinks])
    axes[2].set_xlabel("shrink per step s (every weight times 1 - s)")
    axes[2].set_title("(c) uniform weight shrink during training", loc="left", fontsize=10, color=INK)
    for ax in axes:
        ax.set_ylim(-0.03, 1.05)
    axes[0].set_ylabel("accuracy on longer inputs")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.text(0.5, -0.2, "Readout x10, 3000 steps, 3 seeds (means; bands min to max). SGD steps are k x 2 (1 + "
             "momentum) / lambda_max at the start. The larger tau per task is the softening that already fails on "
             "longer inputs before training (from E1).\n(c) at 0: the same runs without shrink (SGD k = 0.3; on graph that "
             "step already diverges).", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "e4b_starts.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def table(runs, path):
    lines = ["Outcome per run, judged against its own step 0: trained = loss on a fixed batch fell >= 10%; kept = "
             "accuracy (training range and longer inputs) fell <= 0.02.", "",
             "| task | condition | seeds | lambda_max start (converged) | step | loss end/start | weights moved | "
             "range acc 0 -> end | longer acc 0 -> end | non-finite steps | outcomes |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    tot = Counter()
    for (task, tag), v in sorted(runs.items()):
        med = lambda k: st.median([x[k] for x in v])
        oc = Counter(x["outcome"] for x in v)
        tot.update((task, o) for o in [x["outcome"] for x in v])
        lines.append(f"| {task} | {tag} | {len(v)} | {med('lam0'):.2g} ({sum(x['conv0'] for x in v)}/{len(v)}) | "
                     f"{med('lr'):.2g} | {med('ratio'):.3g} | {med('move'):.1e} | "
                     f"{st.mean(x['id0'] for x in v):.2f} -> {np.nanmean([x['id1'] for x in v]):.2f} | "
                     f"{st.mean(x['ood0'] for x in v):.2f} -> {np.nanmean([x['ood1'] for x in v]):.2f} | "
                     f"{med('skipped'):.0f} | " + ", ".join(f"{k} {n}" for k, n in sorted(oc.items())) + " |")
    lines += ["", "Totals per task: " + "; ".join(f"{t} {o}: {n}" for (t, o), n in sorted(tot.items()))]
    open(path, "w").write("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/e4b")
    args = ap.parse_args()
    runs = load(args.dir)
    if not runs:
        sys.exit("no finished runs in " + args.dir)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    taus = defaultdict(list)
    for task, tag in runs:
        m = re.match(r"soft(\d+)_", tag)
        if m and m.group(1) not in taus[task]:
            taus[task].append(m.group(1))
    taus = {t: sorted(v, key=float) for t, v in taus.items()}
    step_figure(runs, args.dir)
    starts_figure(runs, {t: taus.get(t, []) for t in TASKS})
    table(runs, os.path.join(ROOT, args.dir, "summary.md"))


if __name__ == "__main__":
    main()
