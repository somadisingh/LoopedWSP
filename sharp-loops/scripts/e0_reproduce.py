"""E0: the written networks, run by our PyTorch runner, are exact at every size, including far beyond the check range.

Writes results/e0/accuracy.json: per task and size, accuracy, the trivial majority-answer rate, and attention
sharpness (mean largest weight and entropy per head).

    python scripts/e0_reproduce.py [--per-size 200] [--seed 0]
"""
import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src import data, evaluate, looped  # noqa: E402

EXTRA = {"parity": [], "chains": [63], "graph": [64]}  # largest sizes the vocabularies allow


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-size", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tasks", nargs="+", default=list(data.TASKS))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "e0", "accuracy.json"))
    args = ap.parse_args()
    torch.set_num_threads(4)
    res = {}
    for task in args.tasks:
        net = looped.LoopedNet.from_name(task)
        sizes = data.SIZES[task]["check"] + data.SIZES[task]["ood"] + EXTRA[task]
        res[task] = []
        for n in sizes:
            t0 = time.time()
            exs = data.make_set(task, [n], args.per_size, seed=args.seed * 100003 + n)
            r = evaluate.evaluate(net, exs, stats=True)
            row = {"size": n, "acc": r["acc"], "n": r["n"], "majority": evaluate.majority_rate(exs),
                   "tokens_mean": sum(len(e["tokens"]) for e in exs) / len(exs), "attn": r["attn"],
                   "ood": n not in data.SIZES[task]["check"]}
            res[task].append(row)
            print(f"{task:7s} n={n:4d} acc={r['acc']:.3f} majority={row['majority']:.2f} "
                  f"({time.time() - t0:.1f}s)", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump({"per_size": args.per_size, "seed": args.seed, "results": res}, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
