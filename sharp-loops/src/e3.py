"""E3: test-time sharpening of a trained E2 model. No training: the best checkpoint is evaluated at every test size
with sharper attention.

  temperature t < 1   logits / t in every attention layer
  logn                logits * max(1, log n_keys / log n_train): sharper only beyond the training length
                      (Scalable-Softmax style; n_keys per query row, i.e. the prefix length under a causal mask)
  hard                attention puts equal weight on the arg-max keys only
  *_first / *_last    the same, in the first or the last layer only

Writes <out>/<name>/log.json with {"test": {"setting|loop mode": [{size, acc, majority, ood, preds, ...}]}};
graph rows also give accuracy on reachable and unreachable queries separately and the share of "unreachable"
answers, since "unreachable" is the majority answer at long sizes.

    python -m src.e3 --run results/e2/graph_fan_s0 --name graph_fan_s0 --out results/e3
"""
import argparse
import json
import os
import time

import torch

from . import data
from .evaluate import majority_rate
from .models import AttnOptions, Baseline, task_spec
from .train import TEST_SEED, pick_device

SETTINGS = {"plain": {}, "t0.5": {"temperature": 0.5}, "t0.25": {"temperature": 0.25}, "t0.1": {"temperature": 0.1},
            "logn": {"logn": True}, "logn_t0.5": {"logn": True, "temperature": 0.5}, "hard": {"hard": True},
            "t0.5_first": {"temperature": 0.5, "layers": "first"}, "t0.5_last": {"temperature": 0.5, "layers": "last"},
            "logn_first": {"logn": True, "layers": "first"}, "logn_last": {"logn": True, "layers": "last"},
            "hard_first": {"hard": True, "layers": "first"}, "hard_last": {"hard": True, "layers": "last"}}


@torch.no_grad()
def predict(model, examples, device, R_fn, opts, batch_size=50):
    """Predictions in the order of `examples` (batched by length)."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["tokens"]))
    preds = [None] * len(examples)
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        tok, L, y = data.collate([examples[j] for j in idx], device)
        for j, p in zip(idx, model(tok, L, R=R_fn(model, L), opts=opts).argmax(-1).tolist()):
            preds[j] = p
    return preds


def row(task, n, exs, preds, ood):
    tg = [e["target"] for e in exs]
    r = {"size": n, "acc": sum(p == t for p, t in zip(preds, tg)) / len(tg), "majority": majority_rate(exs),
         "ood": ood, "preds": preds}
    if task == "graph":
        unr = data.io(task)["unreachable"]
        reach = [(p, t) for p, t in zip(preds, tg) if t != unr]
        unrq = [(p, t) for p, t in zip(preds, tg) if t == unr]
        r["acc_reachable"] = sum(p == t for p, t in reach) / max(1, len(reach))
        r["acc_unreachable"] = sum(p == t for p, t in unrq) / max(1, len(unrq))
        r["frac_said_unreachable"] = sum(p == unr for p in preds) / len(preds)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="an E2 run directory (with log.json and best.pt)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="results/e3")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--test-per-size", type=int, default=200)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    out = os.path.join(args.out, args.name)
    os.makedirs(out, exist_ok=True)
    src_log = json.load(open(os.path.join(args.run, "log.json")))
    cfg = src_log["config"]
    device = pick_device(args.device)
    spec = task_spec(cfg["task"])
    model = Baseline(spec, d=cfg["d"], heads=cfg["heads"], layers=cfg["layers"], looped=cfg["arm"] != "nonlooped")
    model.load_state_dict(torch.load(os.path.join(args.run, args.ckpt + ".pt"), map_location="cpu"))
    model.to(device).eval()
    check = data.SIZES[cfg["task"]]["check"]
    # training length for log-n scaling: the most tokens seen at the largest training size, so that no input inside
    # the training range is changed by it
    ref = data.make_set(cfg["task"], [check[-1]], 500, seed=1)
    train_len = max(len(e["tokens"]) for e in ref)
    if cfg["arm"] == "yang":
        modes = {"b": lambda m, L: cfg["b"], "rule": lambda m, L: m.default_loops(L)}
    elif cfg["arm"] == "fan":
        modes = {"rule": lambda m, L: m.default_loops(L)}
    else:
        modes = {"once": lambda m, L: None}
    sizes = sorted(set(check[::max(1, len(check) // 4)] + [check[-1]] + data.SIZES[cfg["task"]]["ood"]))
    tests = {n: data.make_set(cfg["task"], [n], args.test_per_size, seed=TEST_SEED * 100003 + n) for n in sizes}
    t0 = time.time()
    res = {}
    layer_sets = {"first": {0}, "last": {cfg["layers"] - 1}, None: None}
    for sname, kw in SETTINGS.items():
        kw = dict(kw)
        opts = AttnOptions(train_len=train_len, layers=layer_sets[kw.pop("layers", None)], **kw)
        for mname, fn in modes.items():
            res[f"{sname}|{mname}"] = [row(cfg["task"], n, tests[n], predict(model, tests[n], device, fn, opts),
                                           n > check[-1]) for n in sizes]
        print(sname, " ".join(f"{r['size']}:{r['acc']:.2f}" for r in res[f"{sname}|{list(modes)[0]}"]), flush=True)
    json.dump({"source": args.run, "config": cfg, "train_len": train_len, "test": res, "time": time.time() - t0},
              open(os.path.join(out, "log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
