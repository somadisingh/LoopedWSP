"""E2 summary: accuracy against input size for each baseline arm (mean and spread over seeds), next to the written
network. Reads results/e2/*/log.json; writes figures/e2_accuracy_vs_size.png and results/e2/summary.md.

    python scripts/fig_e2.py [--ckpt best|last]
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import data
from src.evaluate import trivial_rate  # noqa: E402

INK, MUTED, GRAY = "#1f1f1f", "#6b6b6b", "#8a8a8a"
# arm -> (label, colour slot, marker); colours in fixed categorical order, markers as a second cue
ARMS = {"yang": ("looped, Yang (fixed b loops)", "#257de0", "o"),
        "fan": ("looped, Fan (loops grow with n)", "#f47230", "s"),
        "nonlooped": ("non-looped, 2 layers", "#00b894", "^"),
        "nonlooped8": ("non-looped, 8 layers", "#f2a600", "D")}
SIZE_LABEL = {"parity": "bits", "chains": "hops", "graph": "nodes"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c8c8c8", "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ececec", "grid.linewidth": 0.6})


T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}  # Student t quantiles for a 95% interval over n seeds


def ci(v):
    """mean, sd, half-width of the 95% t interval over seeds."""
    v = np.asarray(v, float)
    if len(v) < 2:
        return float(v.mean()), float("nan"), float("nan")
    sd = float(v.std(ddof=1))
    return float(v.mean()), sd, T975.get(len(v), 2.0) * sd / np.sqrt(len(v))


def run_names(grid):
    """Run names of an e2_grid grid (main2: the recipe each arm won in the equal sweep; falls back to main)."""
    import e2_grid
    names = [n for n, _ in e2_grid.grid(grid)] if grid == "main2" else []
    return names or [n for n, _ in e2_grid.grid("main")]


def collect(ckpt, names=None):
    """(task, arm, R mode) -> size -> list of accuracies over seeds; plus majority rates and param counts."""
    acc, maj, params = defaultdict(lambda: defaultdict(list)), {}, {}
    recipe = {}
    for p in glob.glob(os.path.join(ROOT, "results", "e2", "*", "log.json")):
        name = os.path.basename(os.path.dirname(p))
        if names is not None and name not in names:
            continue
        log = json.load(open(p))
        if "test" not in log:
            continue
        task, arm = name.split("_")[0], name.split("_")[1]
        params[task, arm] = log["n_params"]
        recipe[task, arm] = f"bs {log['config']['batch']}, lr {log['config']['lr']:g}"
        for mode, rows in log["test"][ckpt].items():
            for r in rows:
                acc[task, arm, mode][r["size"]].append(r["acc"])
                maj[task, r["size"]] = trivial_rate(task, r["size"])
    return acc, maj, params, recipe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--grid", default="main2", choices=["main2", "main"])
    args = ap.parse_args()
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    acc, maj, params, recipe = collect(args.ckpt, set(run_names(args.grid)))
    tasks = [t for t in data.TASKS if any(k[0] == t for k in acc)]
    if not tasks:
        sys.exit("no finished E2 runs in results/e2")
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.8 * len(tasks), 3.0), squeeze=False)
    lines = ["| task | arm | recipe | loops at test | params | seeds | check range | beyond (OOD), mean +- sd [95% CI] |"
             " trivial (OOD) |", "|---|---|---|---|---|---|---|---|---|"]
    for ax, t in zip(axes[0], tasks):
        check_max = max(data.SIZES[t]["check"])
        ax.axvspan(0, check_max, color="#f3f3f3", lw=0, zorder=0)
        sizes = sorted({n for (tt, n) in maj if tt == t})
        ax.plot(sizes, [1.0] * len(sizes), color=INK, lw=1.2, label="written network (E0)")
        ax.plot(sizes, [maj[t, n] for n in sizes], color=GRAY, lw=1, ls="--", label="trivial (fixed answer)")
        for arm, (label, colour, marker) in ARMS.items():
            for mode in ("b", "rule", "once"):
                d = acc.get((t, arm, mode))
                if not d:
                    continue
                ns = sorted(d)
                m = np.array([np.mean(d[n]) for n in ns])
                lo = np.array([np.min(d[n]) for n in ns])
                hi = np.array([np.max(d[n]) for n in ns])
                ls = "--" if (arm == "yang" and mode == "rule") else "-"
                lab = label + (" (R = rule(n) at test)" if ls == "--" else "")
                ax.plot(ns, m, color=colour, lw=2, ls=ls, marker=marker, ms=3.5, label=lab)
                ax.fill_between(ns, lo, hi, color=colour, alpha=0.12, lw=0)
                k = len(d[ns[0]])  # per seed: mean over the sizes in each range
                ins = [np.mean([d[n][s] for n in ns if n <= check_max]) for s in range(k)]
                ood = [np.mean([d[n][s] for n in ns if n > check_max]) for s in range(k)]
                mo, so, ho = ci(ood)
                lines.append(f"| {t} | {arm} | {recipe[t, arm]} | {mode} | {params[t, arm]:,} | {k} | "
                             f"{np.mean(ins):.3f} | {mo:.3f} +- {so:.3f} [{max(0.0, mo - ho):.2f}, {min(1.0, mo + ho):.2f}] | "
                             f"{np.mean([maj[t, n] for n in ns if n > check_max]):.3f} |")
        ax.set_xscale("log", base=2)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel(f"input size ({SIZE_LABEL[t]})")
        ax.set_title(t, loc="left", color=INK)
    axes[0, 0].set_ylabel("test accuracy")
    seen = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    fig.legend(list(seen.values()), list(seen), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.13))
    fig.text(0.5, -0.04, f"Lines: mean over seeds; bands: min to max. Gray band: training range. "
                         f"Checkpoint: {args.ckpt} in-distribution validation. Each arm uses the lr and batch it won "
                         f"in the equal sweep ({args.grid}).", ha="center", color=MUTED, fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    fig.savefig(os.path.join(ROOT, "figures", f"e2_accuracy_vs_size_{args.ckpt}.png"), dpi=200, bbox_inches="tight")
    open(os.path.join(ROOT, "results", "e2", f"summary_{args.ckpt}.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
