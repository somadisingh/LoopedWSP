"""Parity tie check (Dec 19 audit, A19): in the equal sweep several recipes reach validation accuracy 1.000, and
best.pt is the first checkpoint at the maximum. For every seed-0 sweep run within 0.005 of its arm's best validation
score, the longer-input accuracy of best.pt and last.pt, so the reported recipe can be seen against the tied ones.
Writes results/e2/parity_ties.md.

    python scripts/e2_ties.py
"""
import glob
import json
import os
import statistics as st
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import e2_grid  # noqa: E402

rows = {}
for p in glob.glob(os.path.join(e2_grid.OUT, "sweep", "sweep_parity_*", "log.json")):
    L = json.load(open(p))
    if "test" not in L:
        continue
    name = os.path.basename(os.path.dirname(p))
    arm = name.split("_")[2]
    hist = [r for r in L["history"] if r["max_train_size"] == 20]
    modes = [m for m in ("b", "rule", "once") if f"val_{m}" in hist[0]]
    val = max(max(r[f"val_{m}"] for m in modes) for r in hist)
    first = next(r["step"] for r in hist if max(r[f"val_{m}"] for m in modes) == val)
    m = modes[0]
    ood = {ck: st.mean(r["acc"] for r in L["test"][ck][m] if r["ood"] and r["size"] >= 64) for ck in ("best", "last")}
    ood.update({ck + "32": next(r["acc"] for r in L["test"][ck][m] if r["size"] == 32) for ck in ("best", "last")})
    rows.setdefault(arm, []).append((val, name, first, L["config"]["steps"], ood))
lines = ["| arm | run (seed 0) | val (best) | step of best.pt | 32 bits, best.pt | 32 bits, last.pt | 64-512 bits, best.pt |"
         " 64-512 bits, last.pt |", "|---|---|---|---|---|---|---|---|"]
for arm, rs in sorted(rows.items()):
    top = max(r[0] for r in rs)
    for val, name, first, steps, ood in sorted(rs, key=lambda r: r[1]):
        if val >= top - 0.005:
            lines.append(f"| {arm} | {name} | {val:.3f} | {first}/{steps} | {ood['best32']:.2f} | {ood['last32']:.2f} | "
                         f"{ood['best']:.3f} | {ood['last']:.3f} |")
open(os.path.join(e2_grid.OUT, "parity_ties.md"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
