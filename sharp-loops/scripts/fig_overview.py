"""Overview diagram for the report: what a looped transformer is, and how the experiments fit together.

  figures/overview.png

    python scripts/fig_overview.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fig_e2 import INK, MUTED  # noqa: E402

BLUE, ORANGE, TEAL, YELLOW, LIGHT = "#257de0", "#f47230", "#00b894", "#f2a600", "#efefef"


def box(ax, x, y, w, h, text, fc=LIGHT, ec="#c8c8c8", fs=8, color=INK, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.3)


def arrow(ax, a, b, color=MUTED, style="-|>", rad=0.0, lw=1.2):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=10, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}"))


fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"width_ratios": [1, 1.55]})
for ax in (a1, a2):
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.grid(False)

# (a) the looped transformer
a1.text(0, 5.7, "a  A looped transformer", fontsize=10, color=INK, fontweight="bold")
box(a1, 0.3, 2.4, 2.0, 1.0, "input\n(bits, chain,\nor graph)")
box(a1, 3.3, 2.2, 2.6, 1.4, "the same block\n(attention + MLP)", fc="#e3effc", ec=BLUE)
box(a1, 7.0, 2.4, 2.2, 1.0, "answer")
arrow(a1, (2.35, 2.9), (3.25, 2.9))
arrow(a1, (5.95, 2.9), (6.95, 2.9))
arrow(a1, (5.5, 3.7), (3.7, 3.7), rad=0.9, color=BLUE)
a1.text(4.6, 4.75, "repeat R times\n(R grows with the input)", ha="center", fontsize=7.5, color=BLUE)
a1.text(0.3, 1.2, "Written (LoopedWSP): weights set by hand.\n  Exact on inputs far longer than checked.",
        fontsize=7.8, color=INK)
a1.text(0.3, 0.2, "Trained by gradient descent: good on training\n  lengths, fails on longer inputs.",
        fontsize=7.8, color=INK)

# (b) the experiments
a2.text(0, 5.7, "b  What we did", fontsize=10, color=INK, fontweight="bold")
box(a2, 0.0, 3.9, 2.6, 1.2, "written network\n(E0: reproduced,\n100% at every size)", fc="#e3effc", ec=BLUE)
box(a2, 0.0, 0.9, 2.6, 1.2, "fresh network\n(random weights)", fc="#fff1e6", ec=ORANGE)
box(a2, 3.6, 4.55, 3.0, 0.9, "E1  soften its weights,\nno training", fs=7.6)
box(a2, 3.6, 3.35, 3.0, 0.9, "E4  train starting from it\n(+ controls, tuning)", fs=7.6)
box(a2, 3.6, 1.75, 3.0, 0.9, "E6  train a fresh network to\ncopy its step-by-step states", fs=7.6)
box(a2, 3.6, 0.55, 3.0, 0.9, "E2  train from scratch with the\nbest known recipes (+ E3)", fs=7.6)
box(a2, 7.35, 3.35, 2.45, 2.1, "E5  why do the\ntrained ones fail?\n(failure analysis)", fc="#e6f8f3", ec=TEAL, fs=7.6)
for y in (5.0, 3.8):
    arrow(a2, (2.65, 4.5), (3.55, y))
arrow(a2, (2.65, 4.3), (3.55, 2.2), rad=0.15)
arrow(a2, (2.65, 1.5), (3.55, 1.0))
arrow(a2, (2.65, 1.5), (3.55, 2.1))
for y in (3.8, 1.0):
    arrow(a2, (6.65, y), (7.35, 4.0 if y > 2 else 3.6), rad=-0.1 if y > 2 else 0.1, color=TEAL)
a2.text(7.4, 1.6, "Question: is it the very large,\nsharp weights that let the written\n"
        "networks handle long inputs, and\ndoes training keep or lose them?", fontsize=7.4, color=MUTED)

fig.tight_layout()
fig.savefig(os.path.join(ROOT, "figures", "overview.png"), dpi=200, bbox_inches="tight")
print("wrote figures/overview.png")
