"""E1: softening dose-response. Divide one component of a written network by tau (no training) and measure accuracy
against input size. Tests H1: softening breaks long inputs before short ones.

One JSON line per (component, tau, size, seed) cell in results/e1/<task>.jsonl, with the predictions and targets.
Cells already in the file are skipped, so the script can be stopped and restarted.

    python scripts/e1_soften.py --task graph [--per-size 100] [--seeds 0 1 2]
"""
import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import data, evaluate, looped, sharpen  # noqa: E402

TAUS = [1, 1.5, 2, 3, 5, 7, 10, 20, 50, 100]
SIZES = {  # a subset of the check range plus the long sizes (parity 512 is left out: 30 s per cell)
    "parity": [4, 8, 12, 16, 20, 32, 64, 128, 256],
    "chains": [2, 4, 6, 8, 12, 16, 24, 32, 48, 60],
    "graph": [4, 6, 8, 10, 12, 16, 24, 32, 40, 48],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=data.TASKS)
    ap.add_argument("--per-size", type=int, default=100)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = os.path.join(ROOT, "results", "e1", args.task + ".jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    done = set()
    if os.path.exists(out):
        for line in open(out):
            r = json.loads(line)
            done.add((r["component"], r["tau"], r["size"], r["seed"]))
    net = looped.LoopedNet.from_name(args.task)
    comps = [c for c in sharpen.groups(net) if c != "readout"]
    plan = [(c, t) for c in comps for t in TAUS if not (t == 1 and c != "attn")] + [("readout", 100)]
    # input sets: E1 seed s uses data seed 1000 + s (E0 used 0..), fixed across components and taus
    sets = {(n, s): data.make_set(args.task, [n], args.per_size, seed=(1000 + s) * 100003 + n)
            for n in SIZES[args.task] for s in args.seeds}
    with open(out, "a") as f:
        for comp, tau in plan:
            t0 = time.time()
            saved = sharpen.soften(net, comp, tau)
            accs = []
            for n in SIZES[args.task]:
                for s in args.seeds:
                    if (comp, tau, n, s) in done:
                        continue
                    exs = sets[n, s]
                    r = evaluate.evaluate(net, exs, stats=True)
                    f.write(json.dumps({"task": args.task, "component": comp, "tau": tau, "size": n, "seed": s,
                                        "acc": r["acc"], "majority": evaluate.majority_rate(exs), "attn": r["attn"],
                                        "preds": r["preds"], "targets": [e["target"] for e in exs]}) + "\n")
                    f.flush()
                    accs.append(r["acc"])
            sharpen.restore(net, saved)
            if accs:
                print(f"{args.task} {comp:8s} tau={tau:<5} mean acc {sum(accs) / len(accs):.3f} "
                      f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
