"""Figures for E0/E1 from results/e1/*.jsonl -> figures/e1_*.png, plus a summary table results/e1/summary.json.

    python scripts/fig_e1.py
"""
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
from src import data  # noqa: E402
from src.evaluate import trivial_rate  # noqa: E402

# one-hue blue ramp, light -> dark, for the ordered tau values (sequential encoding of magnitude)
BLUES = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
TAU_SHOWN = [1, 2, 5, 10, 20, 100]
GRAY, INK, MUTED = "#8a8a8a", "#1f1f1f", "#6b6b6b"
COMP_ORDER = ["attn", "attn_L0", "attn_L1", "attn_L2", "mlp", "emb", "all"]
COMP_LABEL = {"attn": "attention (all Wq)", "attn_L0": "attention, layer 0", "attn_L1": "attention, layer 1",
              "attn_L2": "attention, layer 2", "mlp": "MLP weights", "emb": "embeddings", "all": "all weights"}
SIZE_LABEL = {"parity": "bits", "chains": "hops", "graph": "nodes"}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.6})


def load(task):
    path = os.path.join(ROOT, "results", "e1", task + ".jsonl")
    cells = defaultdict(list)  # (component, tau, size) -> list of rows (one per seed)
    if os.path.exists(path):
        for line in open(path):
            r = json.loads(line)
            cells[r["component"], float(r["tau"]), r["size"]].append(r)
    return cells


def table(cells, task):
    """(component, tau) -> sizes, mean acc, std acc over seeds, majority rate, mean max attention weight."""
    out = defaultdict(lambda: {"size": [], "acc": [], "sd": [], "majority": [], "maxw": []})
    for (c, t, n), rows in sorted(cells.items(), key=lambda kv: kv[0][2]):
        if c != "attn" and t == 1:
            continue
        a = np.array([r["acc"] for r in rows])
        d = out[c, t]
        d["size"].append(n)
        d["acc"].append(a.mean())
        d["sd"].append(a.std())
        d["majority"].append(trivial_rate(task, n))
        d["maxw"].append(np.mean([np.mean([h["max_weight"] for h in r["attn"].values()]) for r in rows]))
    for c in {k[0] for k in out}:  # tau = 1 is shared by every component
        if ("attn", 1.0) in out:
            out[c, 1.0] = out["attn", 1.0]
    return out


def breaking_size(d, thresh=0.95):
    """Smallest size with accuracy below thresh (None if never)."""
    for n, a in zip(d["size"], d["acc"]):
        if a < thresh:
            return n
    return None


def main():
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    tabs = {t: table(load(t), t) for t in data.TASKS}
    tasks = [t for t in data.TASKS if tabs[t]]

    # Figure 1: accuracy vs size, one line per tau, one panel per (task, component)
    comps_by_task = {t: [c for c in COMP_ORDER if (c, 2.0) in tabs[t] or (c, 1.0) in tabs[t]] for t in tasks}
    ncol = max(len(v) for v in comps_by_task.values())
    fig, axes = plt.subplots(len(tasks), ncol, figsize=(2.3 * ncol, 2.2 * len(tasks)), squeeze=False)
    for i, t in enumerate(tasks):
        check_max = max(data.SIZES[t]["check"])
        for j in range(ncol):
            ax = axes[i, j]
            if j >= len(comps_by_task[t]):
                ax.axis("off")
                continue
            c = comps_by_task[t][j]
            ax.axvspan(0, check_max, color="#f3f3f3", lw=0, zorder=0)
            for k, tau in enumerate(TAU_SHOWN):
                d = tabs[t].get((c, float(tau)))
                if not d:
                    continue
                ax.plot(d["size"], d["acc"], color=BLUES[k], lw=2, marker="o", ms=3, label=f"τ={tau}")
            d1 = tabs[t].get(("attn", 1.0))
            if d1:
                ax.plot(d1["size"], d1["majority"], color=GRAY, lw=1, ls="--", label="trivial (fixed answer)")
            ax.set_xscale("log", base=2)
            ax.set_ylim(-0.03, 1.03)
            ax.set_title(f"{t}: {COMP_LABEL[c]}", fontsize=8.5, color=INK, loc="left")
            if i == len(tasks) - 1 or j >= len(comps_by_task[t]) - 1:
                ax.set_xlabel(f"input size ({SIZE_LABEL[t]})")
            if j == 0:
                ax.set_ylabel("accuracy")
    seen = {}
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(ll, hh)
    lab = [f"τ={t}" for t in TAU_SHOWN if f"τ={t}" in seen] + [x for x in seen if not x.startswith("τ")]
    fig.legend([seen[x] for x in lab], lab, loc="upper center", ncol=len(lab), frameon=False,
               bbox_to_anchor=(0.5, 1.0))
    fig.text(0.5, -0.01, "Gray band: check range (sizes the network was checked on). τ divides only the named component.",
             ha="center", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(ROOT, "figures", "e1_accuracy_vs_size.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: attention temperature heatmaps (tau x size)
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.6 * len(tasks), 3.0), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        taus = sorted(tau for (c, tau) in tabs[t] if c == "attn")
        sizes = tabs[t][("attn", 1.0)]["size"]
        M = np.full((len(taus), len(sizes)), np.nan)
        for a, tau in enumerate(taus):
            d = tabs[t][("attn", tau)]
            for n, acc in zip(d["size"], d["acc"]):
                M[a, sizes.index(n)] = acc
        im = ax.imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=1, origin="lower")
        ax.set_xticks(range(len(sizes)), sizes, fontsize=7)
        ax.set_yticks(range(len(taus)), [f"{x:g}" for x in taus], fontsize=7)
        ax.axvline(sum(n <= max(data.SIZES[t]["check"]) for n in sizes) - 0.5, color="#d4351c", lw=1.5)
        ax.set_xlabel(f"input size ({SIZE_LABEL[t]})")
        if t == tasks[0]:
            ax.set_ylabel("attention temperature τ")
        ax.set_title(t, loc="left", color=INK)
        ax.grid(False)
    fig.colorbar(im, ax=axes[0].tolist(), label="accuracy", shrink=0.9)
    fig.text(0.42, -0.04, "Red line: end of the check range.", ha="center", color=MUTED, fontsize=8)
    fig.savefig(os.path.join(ROOT, "figures", "e1_attention_heatmap.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: mean largest attention weight vs size under attention temperature
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.4 * len(tasks), 2.6), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        for k, tau in enumerate(TAU_SHOWN):
            d = tabs[t].get(("attn", float(tau)))
            if d:
                ax.plot(d["size"], d["maxw"], color=BLUES[k], lw=2, marker="o", ms=3, label=f"τ={tau}")
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel(f"input size ({SIZE_LABEL[t]})")
        ax.set_title(t, loc="left", color=INK)
    axes[0, 0].set_ylabel("mean largest attention weight")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=len(lab), frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "e1_attention_sharpness.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Summary: breaking size per (task, component, tau)
    summary = {t: {f"{c}@{tau:g}": {"breaking_size": breaking_size(d),
                                     "acc_check": float(np.mean([a for n, a in zip(d["size"], d["acc"])
                                                                 if n <= max(data.SIZES[t]["check"])])),
                                     "acc_ood": float(np.mean([a for n, a in zip(d["size"], d["acc"])
                                                               if n > max(data.SIZES[t]["check"])] or [np.nan]))}
                   for (c, tau), d in sorted(tabs[t].items())} for t in tasks}
    json.dump(summary, open(os.path.join(ROOT, "results", "e1", "summary.json"), "w"), indent=1)
    for t in tasks:
        print(f"\n{t}: breaking size (first size with acc < 0.95) | mean acc check / OOD")
        for key, v in summary[t].items():
            print(f"  {key:14s} {str(v['breaking_size']):>5s} | {v['acc_check']:.2f} / {v['acc_ood']:.2f}")


if __name__ == "__main__":
    main()
