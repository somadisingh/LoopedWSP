"""E5 figures and tables: how trained models fail, next to the written networks.

  figures/e5_overthinking.png        accuracy against the number of loops (in units of the written rule R), per task
                                     and looped arm, one line per input size (mean over seeds)
  figures/e5_attention_sharpness.png attention sharpness against input size for every arm, next to the written network
  figures/e5_error_types.png         what the wrong answers are on longer inputs (chains, graph)
  figures/e5_e4_drift.png            E4 warm starts: fraction of the written network's state dimensions that survive
                                     training, against the SGD step and the perturbation size
  results/e5/summary.md

    python scripts/fig_e5.py
"""
import glob
import json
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
from fig_e2 import ARMS, GRAY, INK, MUTED, SIZE_LABEL, trivial_rate  # noqa: E402  (same palette and style)
from fig_e3_e4 import TASK_STYLE, TASKS  # noqa: E402

LOOPED = ["yang", "fan"]
# one hue, light to dark, for input size (the largest training size is the lightest)
SIZE_RAMP = ["#9cc3f0", "#5c9fe8", "#257de0", "#1556a8", "#0d3570"]
# error kinds: fixed order per task; "other" is always gray
KINDS = {"chains": [("earlier_hop", "value of an earlier hop"), ("off_by_le3", "within 3 of the answer"),
                    ("other", "other value")],
         "graph": [("said_unreachable", "said unreachable (is reachable)"),
                   ("said_distance_when_unreachable", "gave a distance (is unreachable)"),
                   ("distance_too_short", "distance too short"), ("distance_too_long", "distance too long")]}
KIND_COLOURS = {"chains": ["#7b61ff", "#e0457b", "#9a9a9a"], "graph": ["#7b61ff", "#e0457b", "#2bb3c0", "#e8a33d"]}


def load_runs(d):
    runs = defaultdict(list)  # (task, arm) -> [log]
    for p in sorted(glob.glob(os.path.join(ROOT, d, "e5_*/log.json"))):
        name = os.path.basename(os.path.dirname(p))
        m = re.match(r"e5_([a-z]+)_([a-z0-9]+)(?:_bs\d+_lr[0-9.e-]+)?_s(\d)$", name)
        if not m:
            continue
        L = json.load(open(p))
        if "test" in L:
            runs[(m.group(1), m.group(2))].append(L)
    probes = {}
    for t in TASKS:
        p = os.path.join(ROOT, d, f"e5p_{t}/log.json")
        if os.path.exists(p):
            probes[t] = json.load(open(p))
    return runs, probes


def sharpest(att):
    """Attention summary of one size. New logs: on the answer row (the last token, which the readout uses), the head
    with the highest mean max weight, and that same head's normalised entropy. Old logs (one entry per layer): the
    sharpest layer's max weight and the lowest layer entropy."""
    if "ans_head" in att:
        h = max((v for v in att["ans_head"].values() if v["max_weight"] == v["max_weight"]),
                key=lambda v: v["max_weight"], default=None)
        return (h["max_weight"], h["norm_entropy"]) if h else (np.nan, np.nan)
    mw = [v["max_weight"] for v in att.values() if v["max_weight"] == v["max_weight"]]
    ne = [v["norm_entropy"] for v in att.values() if v["norm_entropy"] == v["norm_entropy"]]
    return (max(mw) if mw else np.nan), (min(ne) if ne else np.nan)


def overthinking(runs, lines):
    fig, axes = plt.subplots(len(TASKS), 2, figsize=(8.0, 7.6), sharex=True, sharey=True)
    lines += ["## Overthinking: accuracy at multiples of the written loop count R (mean over seeds)", "",
              "| task | arm | size | R | " + " | ".join(f"{m}R" for m in ["0.5", "0.75", "1", "1.5", "2", "4"])
              + " | best |", "|---|---|---|---|" + "---|" * 7]
    near = ["", "Accuracy at exactly R-2 .. R+2 loops, per seed (seed 0/1/2), and the best accuracy at 1.5R or more "
            "loops minus the accuracy at R (> 0: extra loops help that seed):", "",
            "| task | arm | size | R-2 | R-1 | R | R+1 | R+2 | best at >= 1.5R minus at R |",
            "|---|---|---|---|---|---|---|---|---|"]
    for i, task in enumerate(TASKS):
        for j, arm in enumerate(LOOPED):
            ax, logs = axes[i, j], runs.get((task, arm), [])
            if not logs:
                ax.set_visible(False)
                continue
            sizes = sorted(logs[0]["loops"], key=int)
            for k, n in enumerate(sizes):
                curves = [np.array(L["loops"][n]["acc_by_loop"]) for L in logs if n in L["loops"]]
                T = min(len(c) for c in curves)
                mu = np.mean([c[:T] for c in curves], 0)
                R = logs[0]["loops"][n]["rule_R"]
                x = np.arange(1, T + 1) / R
                colour = SIZE_RAMP[k + max(0, len(SIZE_RAMP) - len(sizes)) // 2] if len(sizes) <= len(SIZE_RAMP) \
                    else SIZE_RAMP[min(k, len(SIZE_RAMP) - 1)]
                ax.plot(x, mu, color=colour, lw=1.8,
                        label=f"{n} {SIZE_LABEL[task]}" + (" (largest trained)" if k == 0 else ""))
                b = logs[0]["loops"][n]["b"]
                if arm == "yang" and b and b <= T:
                    ax.plot([b / R], [mu[b - 1]], "o", color=colour, ms=5, mec="white", mew=1)
                am = {m: st.mean(L["loops"][n]["acc_at_mult"][m] for L in logs) for m in logs[0]["loops"][n]["acc_at_mult"]}
                best = x[int(np.argmax(mu))]
                lines.append(f"| {task} | {arm} | {n} | {R} | " + " | ".join(
                    f"{am[m]:.2f}" for m in ["0.5", "0.75", "1.0", "1.5", "2.0", "4.0"]) + f" | {mu.max():.2f} at {best:.2f}R |")
                near.append(f"| {task} | {arm} | {n} | " + " | ".join(
                    "/".join(f"{c[R - 1 + dt]:.2f}" for c in curves) if 0 <= R - 1 + dt < T else "-"
                    for dt in (-2, -1, 0, 1, 2)) + " | " + "/".join(
                    f"{c[int(np.ceil(1.5 * R)) - 1:].max() - c[R - 1]:+.2f}" if int(np.ceil(1.5 * R)) <= len(c) else "-"
                    for c in curves) + " |")
            triv = st.mean(trivial_rate(task, int(n)) for n in sizes)
            ax.axhline(triv, color=GRAY, lw=1, ls="--", label="trivial (fixed answer)" if j == 1 else None)
            ax.axvline(1, color=GRAY, lw=1, ls=":")
            ax.set_ylim(-0.03, 1.05)
            ax.set_xlim(0, 4)
            if i == 0:
                ax.set_title(ARMS[arm][0], fontsize=10, color=INK)
            if j == 0:
                ax.set_ylabel(f"{task}: accuracy", color=INK)
            if i == len(TASKS) - 1:
                ax.set_xlabel("loops run  /  written rule R")
            if j == 1:
                ax.legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.text(0.5, -0.03, "The model reads out after every loop; dotted line: R loops (the written network's count, "
             "which the Fan arm was trained with). Dots on the Yang panels: the fixed b loops Yang was trained with.\n"
             "Lines: mean over 3 seeds, 100 inputs per size. Dashed gray: the trivial fixed-answer rate (mean over the sizes shown).", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "e5_overthinking.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    lines += near + [""]


def attention(runs, probes, lines):
    fig, axes = plt.subplots(2, len(TASKS), figsize=(11.5, 5.8), sharex="col")
    lines += ["## Attention sharpness (answer row, sharpest head; mean over seeds)", "",
              "| task | model | size | max weight | normalised entropy |", "|---|---|---|---|---|"]
    for i, task in enumerate(TASKS):
        for arm, (label, colour, marker) in ARMS.items():
            logs = runs.get((task, arm), [])
            if not logs:
                continue
            sizes = sorted(logs[0]["attention"], key=int)
            vals = np.array([[sharpest(L["attention"][n]) for n in sizes] for L in logs])  # seeds, sizes, 2
            mu = np.nanmean(vals, 0)
            xs = [int(n) for n in sizes]
            for r in range(2):
                axes[r, i].plot(xs, mu[:, r], color=colour, marker=marker, ms=4, lw=1.6, label=label)
            for n, (a, b) in zip(sizes, mu):
                if int(n) in probes.get(task, {}).get("sizes", []):
                    lines.append(f"| {task} | {arm} | {n} | {a:.3f} | {b:.3f} |")
        if task in probes:
            w = probes[task]["written"]
            xs = sorted(int(n) for n in w)
            mu = np.array([sharpest(w[str(n)]["attention"]) for n in xs])
            for r in range(2):
                axes[r, i].plot(xs, mu[:, r], color=INK, marker="*", ms=8, lw=2, label="written network")
            for n, (a, b) in zip(xs, mu):
                lines.append(f"| {task} | written | {n} | {a:.3f} | {b:.3f} |")
            for n in xs:  # every layer of the written network, all rows (not only the sharpest)
                lay = w[str(n)]["attention"].get("layer", {})
                lines.append(f"| {task} | written, per layer | {n} | " + ", ".join(
                    f"{k} {v['max_weight']:.2f}" for k, v in lay.items()) + " | " + ", ".join(
                    f"{k} {v['norm_entropy']:.2f}" for k, v in lay.items()) + " |")
        axes[0, i].set_title(task, fontsize=10, color=INK)
        axes[0, i].set_ylim(0, 1.04)
        axes[1, i].set_ylim(-0.02, 1.04)
        axes[1, i].set_xlabel(f"input size ({SIZE_LABEL[task]})")
        for r in range(2):
            axes[r, i].set_xscale("log", base=2)
            axes[r, i].axvline(int(sorted(runs[(task, "fan")][0]["loops"], key=int)[0]) if runs.get((task, "fan"))
                               else 1, color=GRAY, lw=1, ls=":")
    axes[0, 0].set_ylabel("mean max attention weight\n(1 = one key)")
    axes[1, 0].set_ylabel("normalised entropy\n(0 = one key, 1 = uniform)")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=5)
    fig.text(0.5, -0.1, "Each point: on the answer row (the last token, which the readout uses), the head with the "
             "highest mean max weight, and that head's normalised entropy (averaged over loops); trained arms averaged "
             "over 3 seeds,\n100 inputs per size. Dotted line: the largest training size. The written network is "
             "evaluated at that size and the next two longer ones; its per-layer values are in results/e5b/summary.md.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "e5_attention_sharpness.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    lines.append("")


def errors(runs, lines):
    tasks = [t for t in KINDS if any(runs.get((t, a)) for a in ARMS)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(11.0, 2.9), squeeze=False)
    lines += ["## Error types on longer inputs (fraction of all longer inputs, pooled over sizes and seeds)", ""]
    for i, task in enumerate(tasks):
        ax, kinds = axes[0, i], KINDS[task]
        lines += [f"| {task} arm | error rate | " + " | ".join(k[1] for k in kinds) + " |", "|---|---|" + "---|" * len(kinds)]
        arms = [a for a in ARMS if runs.get((task, a))]
        for y, arm in enumerate(arms):
            c = Counter()
            for L in runs[(task, arm)]:
                for rows in L["errors"].values():
                    c.update("earlier_hop" if r["kind"].startswith("earlier_hop") else r["kind"] for r in rows)
            total = sum(c.values())
            left = 0.0
            fr = [c[k] / total for k, _ in kinds]
            for (k, lab), f, colour in zip(kinds, fr, KIND_COLOURS[task]):
                ax.barh(y, f, left=left, color=colour, height=0.62, edgecolor="white", lw=1.5,
                        label=lab if y == 0 else None)
                left += f
            ax.text(left + 0.01, y, f"{left:.2f}", va="center", fontsize=8, color=INK)
            lines.append(f"| {arm} | {1 - c['correct'] / total:.2f} | " + " | ".join(f"{f:.2f}" for f in fr) + " |")
        ax.set_yticks(range(len(arms)), [ARMS[a][0] for a in arms], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.08)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("fraction of longer inputs answered wrongly")
        ax.set_title(f"{task} (sizes {', '.join(sorted(runs[(task, arms[0])][0]['errors'], key=int))})", fontsize=10,
                     color=INK, loc="left")
        ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=2)
        lines.append("")
    fig.text(0.5, -0.1, "Bars: wrong answers split by kind; number: total error rate. Pooled over all longer sizes, "
             "3 seeds, 100 inputs per size. Parity has one kind of error (the wrong bit) and is left out.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "e5_error_types.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    if any("vals" in r for a in ARMS for L in runs.get(("chains", a), []) for rows in L["errors"].values() for r in rows):
        lines += ["### Chains: is 'value of an earlier hop' more common than chance?", "",
                  "Share of wrong answers that equal some earlier value of the chain, against the share expected if "
                  "the wrong answer were drawn at random (excluding the correct answer) from 0-99, or from the "
                  "range of values in that chain, and the offset-matched rate: the share expected if every wrong "
                  "answer were target + an offset drawn from the arm's own pool of (wrong - target) offsets, i.e. "
                  "the same closeness to the target but no link to the chain (the right null: wrong answers sit near "
                  "the target, and so do earlier hops).", "",
                  "| arm | wrong answers | observed | chance (0-99) | chance (chain range) | offset-matched |",
                  "|---|---|---|---|---|---|"]
        rng = np.random.default_rng(0)
        for arm in ARMS:
            obs, n0, n1, n, recs = 0, 0.0, 0.0, 0, []
            for L in runs.get(("chains", arm), []):
                for rows in L["errors"].values():
                    for r in rows:
                        if r["kind"] == "correct" or "vals" not in r:
                            continue
                        earlier = set(r["vals"][:-1]) - {r["target"]}
                        lo, hi = min(r["vals"]), max(r["vals"])
                        n += 1
                        obs += r["pred"] in earlier
                        n0 += len(earlier) / 99
                        n1 += len(earlier) / max(1, hi - lo)  # values in [lo, hi] other than the target
                        recs.append((r["target"], earlier, r["pred"] - r["target"]))
            if n:
                pool = np.array([d for _, _, d in recs])
                pool = pool[rng.choice(len(pool), min(len(pool), 1000), replace=False)]
                om = np.mean([np.mean([t + int(d) in e for d in pool]) for t, e, _ in recs])
                lines.append(f"| {arm} | {n} | {obs / n:.3f} | {n0 / n:.3f} | {n1 / n:.3f} | {om:.3f} |")
        lines.append("")
    if any(runs.get(("graph", a)) for a in ARMS):
        unr = 64
        dists = sorted({r["target"] for a in ARMS for L in runs.get(("graph", a), []) for rows in L["errors"].values()
                        for r in rows})
        lines += ["### Graph: accuracy on longer inputs by true answer (distance; 64 = unreachable), pooled", "",
                  "| arm | " + " | ".join("unreachable" if d == unr else f"d={d}" for d in dists) + " |",
                  "|---|" + "---|" * len(dists)]
        for arm in ARMS:
            tot, ok = Counter(), Counter()
            for L in runs.get(("graph", arm), []):
                for rows in L["errors"].values():
                    for r in rows:
                        tot[r["target"]] += 1
                        ok[r["target"]] += r["kind"] == "correct"
            if tot:
                lines.append(f"| {arm} | " + " | ".join(f"{ok[d] / tot[d]:.2f} ({tot[d]})" if tot[d] else "-"
                                                      for d in dists) + " |")
        lines.append("")


def kept(run):
    """Fraction of state dimensions kept (relative drift < 0.1), averaged over the probe sizes; 0 if it blew up."""
    if run.get("nonfinite"):
        return 0.0
    return st.mean(v["frac_dims_kept"] for v in run.values() if isinstance(v, dict))


def drift(probes, lines, prefix):
    tags = defaultdict(list)  # (task, tag) -> [per-run summary]
    for task, P in probes.items():
        for name, run in P["runs"].items():
            m = re.match(rf"{prefix}{task}_(.*)_s\d$", name)
            if not m:
                continue
            sizes = [v for v in run.values() if isinstance(v, dict)]
            mg = [v.get("margin") for v in sizes if v.get("margin")]
            mean = lambda k: st.mean(x[k] for x in mg) if mg else np.nan
            tags[(task, m.group(1))].append({
                "kept": kept(run), "acc": 0.0 if run.get("nonfinite") else st.mean(v["acc"] for v in sizes),
                "flips_state": 1.0 if run.get("nonfinite") else mean("flips_state"),
                "flips_readout": 1.0 if run.get("nonfinite") else mean("flips_readout"),
                "d_state": mean("d_state_rel_median"), "d_read": mean("d_readout_rel_median")})
    ks = [0.01, 0.1, 0.3, 0.6, 0.9, 1.2, 2, 5, 20]
    alphas = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
    ramp = {"1": "#9cc3f0", "3": "#3f8ee6", "10": "#0d3570"}
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.2), sharey=True)
    for j, task in enumerate(TASKS):
        for r, colour in ramp.items():
            xs = [k for k in ks if tags.get((task, f"exact_r{r}_sgd_k{k:g}"))]
            v = [[x["kept"] for x in tags[(task, f"exact_r{r}_sgd_k{k:g}")]] for k in xs]
            if xs:
                axes[j].fill_between(xs, [min(a) for a in v], [max(a) for a in v], color=colour, alpha=0.15, lw=0)
                axes[j].plot(xs, [st.mean(a) for a in v], marker="o", color=colour, ms=4, lw=1.8,
                             label=f"readout x{r}")
        axes[j].set_xscale("log")
        axes[j].axvline(1, color=GRAY, lw=1, ls="--")
        axes[j].set_title(f"({'abc'[j]}) {task}, exact start, SGD", loc="left", fontsize=10, color=INK)
        axes[j].set_xlabel("k = step / (2 (1 + momentum) / lambda_max)")
        colour, marker = TASK_STYLE[task]
        key = lambda a: f"mult{a:.0e}".replace("e-0", "e-") + "_r10_sgd_k0.3"
        xs = [a for a in alphas if tags.get((task, key(a)))]
        v = [[x["kept"] for x in tags[(task, key(a))]] for a in xs]
        if xs:
            axes[3].fill_between(xs, [min(a) for a in v], [max(a) for a in v], color=colour, alpha=0.12, lw=0)
            axes[3].plot(xs, [st.mean(a) for a in v], marker=marker, color=colour, ms=5, lw=1.8, label=task)
    axes[3].set_xscale("log")
    axes[3].set_xlabel("relative perturbation alpha")
    axes[3].set_title("(d) perturbed start, SGD k = 0.3", loc="left", fontsize=10, color=INK)
    axes[0].set_ylabel("fraction of state dimensions kept\n(relative drift < 0.1)")
    axes[0].set_ylim(-0.03, 1.05)
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    axes[3].legend(frameon=False, fontsize=8, loc="lower left")
    fig.text(0.5, -0.12, "Last-token states of each E4 run after training, compared per dimension with the written "
             "network's on the same inputs (largest training size and the next two longer ones, 50 each). 3 seeds; "
             "lines: mean, bands: min to max.\nA run whose weights became non-finite counts as 0 dimensions kept. "
             "Dashed line: k = 1.", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "e5_e4_drift.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    lines += ["## E4 state drift and where the answer margin moved (mean over probe sizes and seeds)", "",
              "flips from states / readout: share of inputs whose logit gap the change in the hidden state alone / the "
              "change in the readout weights alone would push below 0 (src/e5_probe.py).", "",
              "| task | start | seeds | dims kept | probe accuracy | flips from states | flips from readout | "
              "median state part / written gap | median readout part / written gap |", "|---|---|---|---|---|---|---|---|---|"]
    for (task, tag), v in sorted(tags.items()):
        f = lambda k: np.nanmean([x[k] for x in v])
        lines.append(f"| {task} | {tag} | {len(v)} | {f('kept'):.2f} | {f('acc'):.2f} | {f('flips_state'):.2f} | "
                     f"{f('flips_readout'):.2f} | {f('d_state'):.2g} | {f('d_read'):.2g} |")
    lines.append("")


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results/e5b")
    ap.add_argument("--prefix", default="e4b_", help="name prefix of the probed E4 runs")
    args = ap.parse_args()
    runs, probes = load_runs(args.dir)
    if not runs:
        sys.exit("no finished E5 runs in " + args.dir)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    lines = ["# E5 summary", ""]
    overthinking(runs, lines)
    attention(runs, probes, lines)
    errors(runs, lines)
    if probes:
        drift(probes, lines, args.prefix)
    open(os.path.join(ROOT, args.dir, "summary.md"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
