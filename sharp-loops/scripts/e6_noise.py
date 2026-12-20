"""E6 control (Dec 19 audit, A6): how exact must the loop state be? Gaussian noise of size eps (in the scaled units of
E6, z = h / s, s = each coordinate's largest value on training-range inputs) is added to the WRITTEN network's state
after every loop, on every real token. Logged per size: accuracy, and the RMS error of the final state against the
clean run (scaled units, all coordinates, real tokens). If the written loops amplified errors geometrically, the state
error would blow up with the number of loops; if they need near-exact values, accuracy falls while the error stays
small. Writes results/e6/written_noise.json and figures/e6_written_noise.png.

    python scripts/e6_noise.py                 (all tasks, ~10 min on a laptop CPU)
    python scripts/e6_noise.py --plot-only
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fig_e2 import GRAY, INK, MUTED, SIZE_LABEL, trivial_rate  # noqa: E402
from src import data, state_sup  # noqa: E402
from src.looped import LoopedNet, n_loops  # noqa: E402
from src.train import TEST_SEED  # noqa: E402

EPS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
EPS_RAMP = ["#c9def7", "#8fbcef", "#4f97e3", "#1f6ec9", "#0d3f80"]  # light (small noise) -> dark (large)
OUT = os.path.join(ROOT, "results", "e6", "written_noise.json")


@torch.no_grad()
def run(net, tok, L, eps, s, gen):
    B, T, _ = tok.shape
    R = torch.tensor([n_loops(net.cfg["loops"], int(n)) for n in L])
    h, mask = net.embed(tok), net.attn_mask(L, T)
    valid = (torch.arange(T)[None, :] < L[:, None])[..., None].double()
    for t in range(int(R.max())):
        x = h
        for l in range(len(net.heads)):
            x = net.layer(l, x, mask)
        if eps > 0:
            x = x + torch.randn(x.shape, generator=gen, dtype=x.dtype) * eps * s * valid
        h = torch.where((t < R)[:, None, None], x, h)
    return h, h[torch.arange(B), L - 1] @ net.p("out.W") + net.p("out.b")


def measure(task, seeds=(0, 1)):
    net = LoopedNet.from_name(task)
    s = state_sup.state_scale(net, task, torch.device("cpu"))
    check = data.SIZES[task]["check"]
    sizes = sorted(set(check[::max(1, len(check) // 4)] + [check[-1]] + data.SIZES[task]["ood"]))
    res = {"sizes": sizes, "check_max": check[-1], "eps": {}}
    clean = {}
    for n in sizes:
        ex = data.make_set(task, [n], 100 if n < 200 else 40, seed=TEST_SEED * 100003 + n)
        tok, L, y = data.collate(ex)
        h0, lg0 = run(net, tok, L, 0.0, s, None)
        clean[n] = (tok, L, y, h0, float((lg0.argmax(-1) == y).double().mean()))
    res["clean_acc"] = [clean[n][4] for n in sizes]
    for eps in EPS:
        acc, err = [], []
        for n in sizes:
            tok, L, y, h0, _ = clean[n]
            valid = torch.arange(tok.shape[1])[None, :] < L[:, None]
            a, e = [], []
            for sd in seeds:
                h1, lg1 = run(net, tok, L, eps, s, torch.Generator().manual_seed(sd))
                a.append(float((lg1.argmax(-1) == y).double().mean()))
                d = ((h1 - h0) / s) ** 2
                e.append(float(d.mean(-1)[valid].mean().sqrt()) if torch.isfinite(d).all() else float("inf"))
            acc.append(float(np.mean(a)))
            err.append(float(np.median(e)))
        res["eps"][f"{eps:g}"] = {"acc": acc, "err": err}
        print(task, f"eps={eps:g}", " ".join(f"{n}:{e:.2g}/{a:.2f}" for n, e, a in zip(sizes, err, acc)), flush=True)
    return res


def plot(allres):
    tasks = [t for t in ("parity", "chains", "graph") if t in allres]
    fig, axes = plt.subplots(2, len(tasks), figsize=(3.6 * len(tasks), 5.6), squeeze=False, sharex="col")
    for j, t in enumerate(tasks):
        r, sizes = allres[t], allres[t]["sizes"]
        for i in range(2):
            axes[i, j].axvspan(min(sizes) / 1.15, r["check_max"], color="#f3f3f3", lw=0, zorder=0)
        axes[0, j].plot(sizes, [trivial_rate(t, n) for n in sizes], color=GRAY, ls="--", lw=1,
                        label="trivial (fixed answer)")
        axes[0, j].plot(sizes, r["clean_acc"], color=INK, lw=1.2, label="no noise")
        for k, eps in enumerate(EPS):
            d = r["eps"][f"{eps:g}"]
            axes[0, j].plot(sizes, d["acc"], color=EPS_RAMP[k], lw=1.8, marker="o", ms=3, label=f"noise {eps:g}")
            axes[1, j].plot(sizes, np.minimum(d["err"], 1e6), color=EPS_RAMP[k], lw=1.8, marker="o", ms=3)
        axes[0, j].set_title(t, fontsize=10, color=INK)
        axes[0, j].set_ylim(-0.03, 1.05)
        axes[1, j].set_yscale("log")
        axes[1, j].set_xscale("log", base=2)
        axes[1, j].set_xlabel(f"input size ({SIZE_LABEL[t]})")
        for i in range(2):
            axes[i, j].spines[["top", "right"]].set_visible(False)
            axes[i, j].grid(alpha=0.25, lw=0.6)
    axes[0, 0].set_ylabel("accuracy")
    axes[1, 0].set_ylabel("final-state RMS error (scaled units)")
    axes[0, -1].legend(frameon=False, fontsize=7.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.text(0.5, -0.03, "The written network, with Gaussian noise of the given size (scaled units: each coordinate "
             "divided by its largest training-range value) added to every token's state after every loop.\n"
             "Gray band: training range. Accuracy: mean over 2 noise seeds; error: median. 100 inputs per size "
             "(40 above 200).", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "figures", "e6_written_noise.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="parity,chains,graph")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    allres = json.load(open(OUT)) if os.path.exists(OUT) else {}
    if not a.plot_only:
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        for t in a.tasks.split(","):
            allres[t] = measure(t)
            json.dump(allres, open(OUT, "w"), indent=1)
    plot(allres)


if __name__ == "__main__":
    main()
