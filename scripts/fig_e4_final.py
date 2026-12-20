"""Final E4 figures (Dec 19-20): controls, matched-norm dose response, and the tuning trade-off.

  figures/e4_controls.png   accuracy on longer inputs after training from the written weights, against a random
                            displacement of the same size (per tensor), a shuffled one, and a pure readout rescale
  figures/e4_dose.png       parity and graph: apply a fraction f of the trained change, or a random change of the
                            same size; accuracy on longer inputs (top) and fresh-input loss (bottom). Single points
                            at f = 1 split the trained change into its part on written zeros and on written nonzeros
  figures/e4_tradeoff.png   every tuning run that started from an intact written network: loss change against the
                            worst accuracy over all sizes, coloured by which weights were allowed to move

    python scripts/fig_e4_final.py
"""
import glob
import json
import os
import statistics as st
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fig_e2 import GRAY, INK, MUTED  # noqa: E402,F401  (also sets the shared rcParams)

R = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
BLUE, ORANGE, TEAL, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
LIGHT = "#c9c9c9"


def load(p):
    return json.load(open(p))


def mean_longer(acc, check_max):
    return st.mean(a for n, a in acc.items() if int(n) > check_max)


# ---------------------------------------------------------------- figure 1: controls
def controls():
    cases = [("chains", "e4c_chains_mult1e-5_r10_sgd_k0.3", "chains: damaged start\n(weights × (1 + 1e-5 noise))", 8),
             ("chains", "e4c_chains_soft5_r10_sgd_k0.3", "chains: softened start\n(attention ÷ 5)", 8),
             ("parity", "e4c_parity_exact_r10_sgd_k0.01", "parity: intact start\n(SGD, small steps)", 20)]
    bars = [("start", "before training", LIGHT), ("trained", "after training", BLUE),
            ("gauss", "random change,\nsame size", ORANGE), ("shuffle", "shuffled change,\nsame size", YELLOW),
            ("readout_1.5", "readout × 1.5\n(no training)", TEAL)]
    fig, axes = plt.subplots(1, 4, figsize=(11.5, 3.0), sharey=True)
    for ax, (task, tag, title, cmax) in zip(axes, cases):
        runs = [load(p)["test"] for p in sorted(glob.glob(f"{R}/e4c/{tag}_s*/log.json"))]
        for i, (key, _, col) in enumerate(bars):
            vals = []
            for t in runs:
                if key in ("gauss", "shuffle"):
                    vals.append(st.mean(mean_longer(t[f"{key}_{j}"]["acc"], cmax) for j in range(5)))
                else:
                    vals.append(mean_longer(t[key]["acc"], cmax))
            ax.bar(i, st.mean(vals), width=0.72, color=col, edgecolor="white", linewidth=2)
            ax.scatter([i] * len(vals), vals, s=9, color=INK, zorder=3, linewidths=0)
        ax.set_title(title, fontsize=8.5, color=INK)
        ax.set_xticks([])
        ax.set_ylim(0, 1.05)
    # graph: from the dose-response run at f = 1 (no shuffle / readout control there)
    ax = axes[3]
    runs = [load(p)["test"] for p in sorted(glob.glob(f"{R}/e4c/e4d_graph_exact_r1_adam1e-11_s*/log.json"))]
    vals = {"start": [t["start"]["acc_longer"] for t in runs], "trained": [t["dose"]["1.0"]["D"]["acc_longer"] for t in runs],
            "gauss": [st.mean(g["acc_longer"] for g in t["dose"]["1.0"]["gauss"]) for t in runs]}
    for i, (key, _, col) in enumerate(bars[:3]):
        ax.bar(i, st.mean(vals[key]), width=0.72, color=col, edgecolor="white", linewidth=2)
        ax.scatter([i] * 3, vals[key], s=9, color=INK, zorder=3, linewidths=0)
    ax.set_title("graph: intact start\n(Adam, written readout)", fontsize=8.5, color=INK)
    ax.set_xticks([])
    axes[0].set_ylabel("accuracy on longer inputs")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in bars]
    fig.legend(handles, [b[1] for b in bars], loc="lower center", ncol=5, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, -0.13))
    fig.text(0.995, 0.01, "bars: mean of 3 seeds; dots: seeds", ha="right", fontsize=7, color=MUTED)
    fig.tight_layout()
    fig.savefig(f"{FIG}/e4_controls.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 2: dose response
def dose():
    fig, axes = plt.subplots(2, 2, figsize=(8.5, 5.2), sharex=True)
    for col, (task, tag, title) in enumerate([("parity", "e4d_parity_exact_r10_sgd_k0.01", "parity"),
                                              ("graph", "e4d_graph_exact_r1_adam1e-11", "graph")]):
        runs = [load(p)["test"] for p in sorted(glob.glob(f"{R}/e4c/{tag}_s*/log.json"))]
        fs = sorted(runs[0]["dose"], key=float)
        x = [float(f) for f in fs]
        start_loss = st.mean(t["start"]["fresh_loss"] for t in runs)
        for row, (key, ylab) in enumerate([("acc_longer", "accuracy on longer inputs"),
                                           ("fresh_loss", "loss ÷ loss before training")]):
            ax = axes[row, col]
            norm = (lambda v: v / start_loss) if key == "fresh_loss" else (lambda v: v)
            d = [st.mean(norm(t["dose"][f]["D"][key]) for t in runs) for f in fs]
            g_all = [[norm(g[key]) for t in runs for g in t["dose"][f]["gauss"]] for f in fs]
            g = [st.mean(v) for v in g_all]
            ax.fill_between(x, [min(v) for v in g_all], [max(v) for v in g_all], color=ORANGE, alpha=0.15, lw=0)
            ax.plot(x, g, color=ORANGE, lw=2, marker="o", ms=4, label="random change, same size")
            ax.plot(x, d, color=BLUE, lw=2, marker="o", ms=4, label="the trained change")
            for key2, lab, mk, c in (("zeros_only", "trained change, on written zeros only", "v", INK),
                                     ("support_only", "trained change, on written nonzeros only", "^", GRAY)):
                v = st.mean(norm(t[key2][key]) for t in runs)
                ax.scatter([1.25], [v], marker=mk, s=40, color=c, zorder=4, label=lab)
            ax.set_xscale("log")
            if row == 0:
                ax.set_ylim(0.4, 1.03)
                ax.set_title(title, color=INK)
            else:
                ax.axhline(1, color=GRAY, lw=0.8, ls="--")
                ax.set_xlabel("fraction of the trained change's size applied")
            if col == 0:
                ax.set_ylabel(ylab)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.text(0.5, -0.1, "lines: mean of 3 seeds; band: range of 9 random draws (3 per seed)", ha="center",
             fontsize=7, color=MUTED)
    fig.tight_layout()
    fig.savefig(f"{FIG}/e4_dose.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- figure 3: tuning trade-off
GROUPS = [("all weights move", BLUE, "o"), ("written zeros frozen", ORANGE, "s"),
          ("readout only", TEAL, "^"), ("written zeros frozen + warm-up / clipping / spike guard", YELLOW, "D")]


def group_of(name):
    if "_wc" in name:
        return 3
    if "support_readout" in name:
        return None  # identical to readout-only (body moves invisibly); left out to avoid double counting
    if "support" in name:
        return 1
    if "readout" in name:
        return 2
    return 0


def tradeoff():
    sets = {"graph": glob.glob(f"{R}/e4g/e4g_graph_*/log.json") + glob.glob(f"{R}/e4t/e4t_graph_*/log.json")
            + glob.glob(f"{R}/e4b/e4b_graph_exact_r1_adam1e-1[12]_s*/log.json"),
            "parity": glob.glob(f"{R}/e4t/e4t_parity_*/log.json")
            + glob.glob(f"{R}/e4b/e4b_parity_exact_r10_sgd_k0.01_s*/log.json")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, task in zip(axes, ("graph", "parity")):
        ax.axvspan(50, 100, ymin=(0.99 + 0.05) / 1.1, ymax=1, color=TEAL, alpha=0.12, lw=0)
        ax.text(52, 1.025, "target", fontsize=7.5, color=MUTED)
        seen = set()
        for p in sets[task]:
            name = os.path.basename(os.path.dirname(p))
            gi = group_of(name)
            L = load(p)
            if gi is None or "test" not in L or "long" in name:
                continue
            drop = 100 * (1 - L["end_loss"] / L["start_loss"]) if L["end_loss"] == L["end_loss"] else -1e9
            worst = min(r["acc"] for r in L["test"])
            x = drop if drop > -900 else -82  # loss up more than 10x (all such runs: 500x or more, or NaN): pinned
            lab, c, mk = GROUPS[gi]
            ax.scatter(x, worst, color=c, marker=mk, s=26, alpha=0.85, edgecolors="white", linewidths=0.5,
                       label=lab if gi not in seen else None, zorder=3)
            seen.add(gi)
        ax.axvline(-72, color=LIGHT, lw=0.8)
        ax.text(-70, 0.02, "← loss blew up\n(×500 or more,\nor not a number)", fontsize=7, color=MUTED, va="bottom")
        ax.set_xlim(-86, 100)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("loss reduction on training-length inputs (%)")
        ax.set_title(task, color=INK)
    axes[0].set_ylabel("worst accuracy over all input sizes")
    h, lab = [], []
    for a in axes:
        for hh, ll in zip(*a.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh), lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.08))
    fig.text(0.995, 0.005, "one point per run (3 seeds per setting); step sizes vary within each colour",
             ha="right", fontsize=7, color=MUTED)
    fig.tight_layout()
    fig.savefig(f"{FIG}/e4_tradeoff.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    controls()
    dose()
    tradeoff()
    print("wrote figures/e4_controls.png, e4_dose.png, e4_tradeoff.png")
