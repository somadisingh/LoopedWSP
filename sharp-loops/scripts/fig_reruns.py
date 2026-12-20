"""Dec 19 reruns: Fan-faithful parity (grid fanp) and graph E2 trained 3x longer (grid e2g), against the 20k-step
main2 models re-evaluated in results/e2b.

  figures/e2_graph_by_distance.png   graph, longer inputs: accuracy by true distance (unreachable last), 20k vs 60k
                                     steps, per arm (pooled over seeds)
  figures/e2_fan_parity.png          parity: Fan et al. recipe (5 seeds) vs our Fan arm, accuracy against size
  results/e2g/summary.md, results/e2fp/summary.md

    python scripts/fig_reruns.py
"""
import collections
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
import e2_grid  # noqa: E402
from fig_e2 import ARMS, GRAY, INK, MUTED, trivial_rate  # noqa: E402

UNR = 64


def mode(arm):
    return "b" if arm == "yang" else ("once" if arm.startswith("nonlooped") else "rule")


def graph_counts(logs, arm):
    """Pooled (correct, count) per true answer on longer inputs, plus per-seed split summaries."""
    ok, tot, per_seed = collections.Counter(), collections.Counter(), []
    for L in logs:
        rows = L["test"]["best"][mode(arm)]
        s = {}
        for split in ("in", "ood"):
            o, t = collections.Counter(), collections.Counter()
            for r in rows:
                if r["ood"] == (split == "ood"):
                    for k, (a, b) in r["by_target"].items():
                        o[int(k)] += a
                        t[int(k)] += b
            reach = sum(o[k] for k in t if k != UNR) / max(1, sum(t[k] for k in t if k != UNR))
            unr = o[UNR] / max(1, t[UNR])
            s[split] = (st.mean(r["acc"] for r in rows if r["ood"] == (split == "ood")), reach, unr, (reach + unr) / 2)
            if split == "ood":
                ok.update(o)
                tot.update(t)
        per_seed.append(s)
    return ok, tot, per_seed


def main():
    sel = e2_grid.e2g_select()
    old, new = {}, {}
    for arm in ARMS:
        old[arm] = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(ROOT, "results/e2b/e2b_graph_*/log.json")))
                    if (lambda c: ("nonlooped8" if c["arm"] == "nonlooped" and c["layers"] == 8 else c["arm"]) == arm)(
                        json.load(open(p))["config"])]
        if sel.get(arm):
            new[arm] = [json.load(open(os.path.join(e2_grid.E2G_OUT, e2_grid.e2g_name(arm, sel[arm], s), "log.json")))
                        for s in (0, 1, 2)]
    lines = ["# Graph E2 trained 3x longer (grid e2g) vs the 20k-step models", "",
             "60k steps, batch 256, whole size range from step 10k, lr chosen per arm on seed-0 validation (accuracy, "
             "then loss) from {1e-3, 3e-3}; best.pt by (val accuracy, -val loss). Mean over 3 seeds; reachable = "
             "queries with a path, balanced = mean of reachable and unreachable accuracy.", "",
             "| arm | steps | lr | in range: acc / reachable / balanced | longer: acc / reachable / unreachable / "
             "balanced |", "|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, len(ARMS), figsize=(3.3 * len(ARMS), 2.9), sharey=True)
    for ax, arm in zip(axes, ARMS):
        for label, logs, ls in (("20k steps", old[arm], "--"), ("60k steps", new.get(arm, []), "-")):
            if not logs:
                continue
            ok, tot, ps = graph_counts(logs, arm)
            ds = sorted(k for k in tot if k != UNR and tot[k] >= 20) + [UNR]
            xs = np.arange(len(ds))
            ax.plot(xs, [ok[k] / tot[k] for k in ds], ls=ls, color=ARMS[arm][1], marker=ARMS[arm][2], ms=3.5, lw=1.8,
                    label=label)
            m = lambda split, i: st.mean(s[split][i] for s in ps)
            lr = logs[0]["config"]["lr"]
            lines.append(f"| {arm} | {logs[0]['config']['steps'] // 1000}k | {lr:g} | {m('in', 0):.3f} / {m('in', 1):.3f}"
                         f" / {m('in', 3):.3f} | {m('ood', 0):.3f} / {m('ood', 1):.3f} / {m('ood', 2):.3f} / "
                         f"{m('ood', 3):.3f} |")
        ax.set_xticks(xs, [str(k) if k != UNR else "unr." for k in ds], fontsize=7.5)
        ax.set_title(ARMS[arm][0], fontsize=9, color=INK)
        ax.set_xlabel("true distance (longer inputs)")
        ax.set_ylim(-0.03, 1.05)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, lw=0.6)
        ax.legend(frameon=False, fontsize=7.5)
    axes[0].set_ylabel("accuracy")
    fig.text(0.5, -0.06, "Graph search, 14-48 nodes (training: 3-12). Pooled over 3 seeds; distances with fewer than 20 "
             "test queries are left out. Distances 8 and up never occur as training labels.", ha="center", fontsize=8,
             color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "e2_graph_by_distance.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    lines += ["", f"Longer-input trivial rate (fixed answer): "
              f"{st.mean(trivial_rate('graph', r['size']) for r in new['fan'][0]['test']['best']['rule'] if r['ood']):.3f}", ""]
    os.makedirs(e2_grid.E2G_OUT, exist_ok=True)
    open(os.path.join(e2_grid.E2G_OUT, "summary.md"), "w").write("\n".join(lines) + "\n")

    # Fan-faithful parity
    fp = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(ROOT, "results/e2fp/*/log.json")))]
    ours = [L for L in (json.load(open(p)) for p in sorted(glob.glob(os.path.join(ROOT, "results/e2b/e2b_parity_fan_*/log.json"))))]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    sizes = [r["size"] for r in fp[0]["test"]["best"]["rule"]]
    ax.axvspan(min(sizes) / 1.15, 20, color="#f3f3f3", lw=0, zorder=0)
    ax.axhline(0.5, color=GRAY, ls="--", lw=1, label="chance")
    for ck, ls in (("best", "-"), ("last", ":")):
        acc = np.array([[r["acc"] for r in L["test"][ck]["rule"]] for L in fp])
        ax.plot(sizes, acc.mean(0), color="#e0457b", ls=ls, lw=1.8, marker="o", ms=3,
                label=f"Fan et al. recipe, {ck}.pt ({len(fp)} seeds)")
        if ck == "best":
            ax.fill_between(sizes, acc.min(0), acc.max(0), color="#e0457b", alpha=0.12, lw=0)
    acc = np.array([[r["acc"] for r in L["test"]["best"]["rule"]] for L in ours])
    ax.plot([r["size"] for r in ours[0]["test"]["best"]["rule"]], acc.mean(0), color=ARMS["fan"][1], lw=1.5,
            marker=ARMS["fan"][2], ms=3, label=f"our Fan arm ({len(ours)} seeds)")
    ax.set_xscale("log", base=2)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("input size (bits)")
    ax.set_ylabel("accuracy")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.text(0.5, -0.08, "Loops = n. Gray band: training lengths 2-20. Band: min to max over seeds (best.pt). Our token "
             "format: answer read at the last bit (Fan et al. read it at an end-of-query token).", ha="center",
             fontsize=7.5, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "e2_fan_parity.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    lines = ["# Fan et al. (ICLR 2025) parity recipe on our token format (grid fanp)", "",
             "1-layer block, width 256, 64 heads, batch 64, AdamW lr 1e-4 constant until the curriculum (one length "
             "every 500 steps) reaches 20 bits, then cosine to 0; 100k steps; EMA 0.9999; loops = n; checkpoint by "
             "(val accuracy, -val loss). Deviation: the answer is read at the last bit, not at an end-of-query token.",
             "", "| seed | ckpt | in range | 32 | 64 | 128 | 256 | 512 | max-confidence, 64-512 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for L in fp:
        for ck in ("best", "last"):
            rows = {r["size"]: r["acc"] for r in L["test"][ck]["rule"]}
            mc = [r["acc"] for r in L["test"][ck]["maxconf"] if r["size"] >= 64]
            lines.append(f"| {L['config']['seed']} | {ck} | {st.mean(v for n, v in rows.items() if n <= 20):.2f} | "
                         + " | ".join(f"{rows[n]:.2f}" for n in (32, 64, 128, 256, 512)) + f" | {st.mean(mc):.2f} |")
    open(os.path.join(ROOT, "results", "e2fp", "summary.md"), "w").write("\n".join(lines) + "\n")
    print(open(os.path.join(e2_grid.E2G_OUT, "summary.md")).read())


if __name__ == "__main__":
    main()
