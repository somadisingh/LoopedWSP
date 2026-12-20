"""E4 controls (Dec 19 audit), inference only, on finished e4b runs.

--mode control  (one run): is the loss of long inputs specific to the gradient step? With D = theta_end - theta_start
                per tensor, evaluate (accuracy per test size, loss on a fresh training-range batch):
                  trained            theta_end
                  frac_f             theta_start + f * D, f in 0.01, 0.1, 0.3
                  gauss_i            theta_start + Gaussian noise with the same norm as D in every tensor (5 draws)
                  shuffle_i          theta_start + D with its entries shuffled inside every tensor (5 draws)
                  readout_c          the start with only the readout scaled by c (a path that lowers the loss without
                                     touching the computation), c in 1.5, 3
--mode dose     (one run): the same comparison at matched norms, so it does not sit at a floor: f * D against
                Gaussian displacements with norm f * ||D|| per tensor (3 draws), f in 0.003 .. 1; and D split into the
                entries that are nonzero in the written network ("support") and those that are exactly zero ("zeros").
--mode fresh    (every e4b run of a task): start and end loss on 4096 fresh training-range inputs (the e4b logs judge
                "trained" on one fixed batch of 256, which can miss rare inputs with very large loss).

    python -m src.e4_control --mode control --run results/e4b/e4b_parity_exact_r10_sgd_k0.01_s0 --name ... --out results/e4c
    python -m src.e4_control --mode fresh --task graph --runs results/e4b --name e4f_graph --out results/e4c
"""
import argparse
import glob
import json
import math
import os
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from . import data, looped
from .train import TEST_SEED
from .warmstart import init_params

FRESH_SEED = 8_000_000
DEV = torch.device("cpu")  # set in main(); random draws are made on the CPU so they match across devices


@torch.no_grad()
def loss_acc(net, examples, batch=128):
    tot, correct = 0.0, 0
    for i in range(0, len(examples), batch):
        tok, L, y = data.collate(examples[i:i + batch], DEV)
        lg = net(tok, L)
        tot += float(F.cross_entropy(lg, y, reduction="sum"))
        correct += int((lg.argmax(-1) == y).sum())
    return tot / len(examples), correct / len(examples)


def start_net(cfg):
    net = looped.LoopedNet.from_name(cfg["task"])
    init_params(net, SimpleNamespace(**cfg), torch.Generator().manual_seed(10_000 + cfg["seed"]))
    return net.to(DEV)


def fresh_set(task, k=4096):
    check = data.SIZES[task]["check"]
    return data.make_set(task, check, -(-k // len(check)), seed=FRESH_SEED)


def tests_for(task, per_size=200):
    check = data.SIZES[task]["check"]
    sizes = sorted(set(check[::max(1, len(check) // 4)] + [check[-1]] + data.SIZES[task]["ood"]))
    return {n: data.make_set(task, [n], per_size, seed=TEST_SEED * 100003 + n) for n in sizes}


def evaluate(net, fresh, tests, check_max):
    loss, _ = loss_acc(net, fresh)
    acc = {n: loss_acc(net, ex)[1] for n, ex in tests.items()}
    ins = [a for n, a in acc.items() if n <= check_max]
    ood = [a for n, a in acc.items() if n > check_max]
    return {"fresh_loss": loss, "acc": acc, "acc_range": sum(ins) / len(ins), "acc_longer": sum(ood) / len(ood)}


def control(a):
    cfg = json.load(open(os.path.join(a.run, "log.json")))["config"]
    task = cfg["task"]
    check_max = data.SIZES[task]["check"][-1]
    fresh, tests = fresh_set(task), tests_for(task, a.per_size)
    net0 = start_net(cfg)
    theta0 = {k: v.detach().clone() for k, v in net0.named_arrays().items()}
    end = torch.load(os.path.join(a.run, "last.pt"), map_location="cpu")
    net = looped.LoopedNet.from_name(task)
    net.load_state_dict(end)
    net.to(DEV)
    theta1 = {k: v.detach().clone() for k, v in net.named_arrays().items()}
    D = {k: theta1[k] - theta0[k] for k in theta0}
    if not all(torch.isfinite(d).all() for d in D.values()):
        return {"skipped": "non-finite trained weights"}

    def with_delta(delta):
        with torch.no_grad():
            for k, p in net.named_arrays().items():
                p.copy_(theta0[k] + delta.get(k, 0.0))
        return evaluate(net, fresh, tests, check_max)

    gen = torch.Generator().manual_seed(123)
    res = {"start": with_delta({}), "trained": with_delta(D),
           "D_norm": {k: float(d.norm()) for k, d in D.items()},
           "D_rel": {k: float(d.norm() / theta0[k].norm().clamp_min(1e-300)) for k, d in D.items()}}
    for f in (0.01, 0.1, 0.3):
        res[f"frac_{f}"] = with_delta({k: f * d for k, d in D.items()})
    for i in range(5):
        g = {}
        for k, d in D.items():
            r = torch.randn(d.shape, generator=gen, dtype=d.dtype).to(DEV)
            g[k] = r * (d.norm() / r.norm().clamp_min(1e-300))
        res[f"gauss_{i}"] = with_delta(g)
        sh = {k: d.flatten()[torch.randperm(d.numel(), generator=gen).to(DEV)].view_as(d) for k, d in D.items()}
        res[f"shuffle_{i}"] = with_delta(sh)
    for c in (1.5, 3.0):
        res[f"readout_{c}"] = with_delta({k: (c - 1) * theta0[k] for k in theta0 if k.startswith("out.")})
    return res


def dose(a):
    cfg = json.load(open(os.path.join(a.run, "log.json")))["config"]
    task = cfg["task"]
    check_max = data.SIZES[task]["check"][-1]
    fresh_, tests = fresh_set(task), tests_for(task, a.per_size)
    theta0 = {k: v.detach().clone() for k, v in start_net(cfg).named_arrays().items()}
    net = looped.LoopedNet.from_name(task)
    net.load_state_dict(torch.load(os.path.join(a.run, "last.pt"), map_location="cpu"))
    net.to(DEV)
    D = {k: v.detach() - theta0[k] for k, v in net.named_arrays().items()}
    if not all(torch.isfinite(d).all() for d in D.values()):
        return {"skipped": "non-finite trained weights"}
    written = {k: v.to(DEV) for k, v in looped.LoopedNet.from_name(task).named_arrays().items()}

    def with_delta(delta):
        with torch.no_grad():
            for k, p in net.named_arrays().items():
                p.copy_(theta0[k] + delta.get(k, 0.0))
        return evaluate(net, fresh_, tests, check_max)

    gen = torch.Generator().manual_seed(321)
    res = {"start": with_delta({}), "dose": {}}
    for f in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0):
        row = {"D": with_delta({k: f * d for k, d in D.items()}), "gauss": []}
        for i in range(3):
            g = {}
            for k, d in D.items():
                r = torch.randn(d.shape, generator=gen, dtype=d.dtype).to(DEV)
                g[k] = r * (f * d.norm() / r.norm().clamp_min(1e-300))
            row["gauss"].append(with_delta(g))
        res["dose"][str(f)] = row
    sup = {k: (written[k] != 0).to(d.dtype) for k, d in D.items()}
    res["support_only"] = with_delta({k: d * sup[k] for k, d in D.items()})
    res["zeros_only"] = with_delta({k: d * (1 - sup[k]) for k, d in D.items()})
    res["norm_share_zeros"] = float(sum((d * (1 - sup[k])).pow(2).sum() for k, d in D.items())
                                    / sum(d.pow(2).sum() for d in D.values()).clamp_min(1e-300))
    return res


def fresh(a):
    out = {}
    fs = fresh_set(a.task)
    for d in sorted(glob.glob(os.path.join(a.runs, f"{a.prefix}{a.task}_*"))):
        try:
            log = json.load(open(os.path.join(d, "log.json")))
        except (OSError, ValueError):
            continue
        if "test" not in log or log.get("invalid"):
            continue
        cfg = log["config"]
        l0, acc0 = loss_acc(start_net(cfg), fs)
        net = looped.LoopedNet.from_name(a.task)
        net.load_state_dict(torch.load(os.path.join(d, "last.pt"), map_location="cpu"))
        net.to(DEV)
        finite = all(torch.isfinite(p).all() for p in net.named_arrays().values())
        l1, acc1 = loss_acc(net, fs) if finite else (float("nan"), 0.0)
        out[os.path.basename(d)] = {"fresh_loss_start": l0, "fresh_loss_end": l1, "fresh_acc_start": acc0,
                                    "fresh_acc_end": acc1, "finite": finite}
        print(os.path.basename(d), f"{l0:.3g} -> {l1:.3g}", flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["control", "fresh", "dose"])
    ap.add_argument("--run")
    ap.add_argument("--task")
    ap.add_argument("--runs", default="results/e4b")
    ap.add_argument("--prefix", default="e4b_")
    ap.add_argument("--per-size", type=int, default=200)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="results/e4c")
    ap.add_argument("--device", default="auto", help="auto: cuda if available (float64 on an A100), else cpu")
    a = ap.parse_args(argv)
    global DEV
    DEV = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else
                       ("cpu" if a.device == "auto" else a.device))
    torch.set_num_threads(int(os.environ.get("E4C_THREADS", "2")))  # 6 runs share a 12-core job
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, "log.json")
    if os.path.exists(log_path) and "test" in json.load(open(log_path)):
        print(f"{a.name}: already finished, skipping", flush=True)
        return
    t0 = time.time()
    res = {"control": control, "fresh": fresh, "dose": dose}[a.mode](a)
    json.dump({"mode": a.mode, "run": a.run, "task": a.task, "device": str(DEV), "test": res, "time": time.time() - t0},
              open(log_path, "w"), indent=1)
    print(f"{a.name}: done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
