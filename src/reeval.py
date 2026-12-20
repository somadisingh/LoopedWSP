"""Re-evaluate a finished E2 run (inference only, Dec 19 audit): the same fixed test sets as src/train.py, for best.pt
and last.pt, now also logging per size
  by_target       accuracy per answer class (graph: reachable / unreachable / by distance)
  majority_fixed  the fixed trivial predictor of evaluate.fixed_majority (the old "majority" is fitted to the test set)
  maxconf         looped arms: maximum-confidence loop count (Fan et al. 2025, Eq. 2), see train.maxconf

    python -m src.reeval --run results/e2/graph_fan_s0 --name e2b_graph_fan_s0 --out results/e2b
"""
import argparse
import json
import os
import time
from types import SimpleNamespace

import torch

from . import data
from .evaluate import fixed_majority
from .models import task_spec
from .train import TEST_SEED, build, by_target, loop_modes, maxconf, pick_device, predict


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="results/e2b")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args(argv)
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, "log.json")
    if os.path.exists(log_path) and "test" in json.load(open(log_path)):
        print(f"{a.name}: already finished, skipping", flush=True)
        return
    cfg = json.load(open(os.path.join(a.run, "log.json")))["config"]
    args = SimpleNamespace(**cfg)
    device = pick_device(a.device)
    spec = task_spec(args.task)
    model = build(args, spec).to(device)
    check = data.SIZES[args.task]["check"]
    sizes = sorted(set(check[::max(1, len(check) // 4)] + [check[-1]] + data.SIZES[args.task]["ood"]))
    tests = {n: data.make_set(args.task, [n], args.test_per_size, seed=TEST_SEED * 100003 + n) for n in sizes}
    t0, log = time.time(), {"run": a.run, "config": cfg, "test": {}}
    for ck in ("best", "last"):
        model.load_state_dict(torch.load(os.path.join(a.run, ck + ".pt"), map_location=device))
        log["test"][ck] = {}
        for m, fn in loop_modes(args).items():
            rows = []
            for n in sizes:
                preds, loss = predict(model, tests[n], device, fn, batch_size=50)
                rows.append({"size": n, "acc": sum(p == e["target"] for p, e in zip(preds, tests[n])) / len(preds),
                             "loss": loss, "majority_fixed": fixed_majority(args.task, n, tests[n]),
                             "ood": n > check[-1], "by_target": by_target(preds, tests[n])})
            log["test"][ck][m] = rows
        if args.arm != "nonlooped":
            log["test"][ck]["maxconf"] = []
            for n in sizes:
                R = int(model.default_loops(torch.tensor([max(len(e["tokens"]) for e in tests[n])])).max())
                log["test"][ck]["maxconf"].append({"size": n, "ood": n > check[-1], "rule_R": R,
                                                   **maxconf(model, tests[n], device, T_max=2 * R + 4)})
    log["time"] = time.time() - t0
    json.dump(log, open(log_path, "w"), indent=1)
    for m, rows in log["test"]["best"].items():
        print(f"{a.name} best {m}: " + " ".join(f"{r['size']}:{r['acc']:.2f}" for r in rows), flush=True)


if __name__ == "__main__":
    main()
