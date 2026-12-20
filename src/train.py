"""Train one from-scratch baseline (E2) and evaluate it across input sizes.

    python -m src.train --task graph --arm fan --seed 0 --steps 20000 --out results/e2

Arms: yang (fixed b loops, loss over the last T), fan (loop count from the input, loss at the final loop),
nonlooped. Training inputs are drawn on the fly from the check range (sizes uniform); validation and test sets are
fixed by seed. Model selection uses in-distribution validation accuracy only (with --select acc_loss, ties are
broken by validation loss). Writes <out>/<run>/log.json and best.pt / last.pt.

Options added after the Dec 19 audit (defaults reproduce the earlier grids):
  --schedule fan_paper      constant lr until the curriculum reaches the largest training size, then cosine to 0
                            (Fan et al. 2025, App. F); --curriculum-interval N: one more size every N steps
  --ema D                   evaluate and save an exponential moving average of the weights (Fan et al.: 0.9999)
  --select acc_loss         keep the checkpoint with the best (val accuracy, -val loss), not the first at max accuracy
  --maxconf                 looped arms: also test with the maximum-confidence loop count (Fan et al. Eq. 2): per
                            test size, the t in 1..T_max with the lowest mean cross-entropy against the model's own
                            predictions over the whole test set
The final test also logs, per size: majority_fixed (see evaluate.fixed_majority) and accuracy per answer class
("by_target": {answer: [correct, count]}), which gives graph reachable / unreachable / by-distance accuracy.
"""
import copy
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from . import data
from .evaluate import fixed_majority, majority_rate
from .models import Baseline, n_params, task_spec

# Loop counts for the yang arm: b = the most loops the written network's rule gives inside the check range.
YANG_B = {"parity": 20, "chains": 10, "graph": 32}
NEAR_OOD = {"parity": 24, "chains": 10, "graph": 14}  # one size just above the check range, logged during training
TEST_SEED, VAL_SEED = 2000, 3000


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build(args, spec):
    return Baseline(spec, d=args.d, heads=args.heads, layers=args.layers, looped=args.arm != "nonlooped")


def loop_modes(args):
    """How to choose R at evaluation: {name: function(model, lengths) -> R or None}."""
    if args.arm == "nonlooped":
        return {"once": lambda m, L: None}
    rule = lambda m, L: m.default_loops(L)
    if args.arm == "fan":
        return {"rule": rule}
    return {"b": lambda m, L: args.b, "rule": rule}


@torch.no_grad()
def predict(model, examples, device, R_fn, batch_size=100, opts=None):
    """Predictions (in the order of `examples`) and the mean cross-entropy."""
    was = model.training
    model.eval()
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["tokens"]))
    preds, loss = [0] * len(examples), 0.0
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        tok, L, y = data.collate([examples[j] for j in idx], device)
        logits = model(tok, L, R=R_fn(model, L), opts=opts)
        loss += float(F.cross_entropy(logits.float(), y, reduction="sum"))
        for j, p in zip(idx, logits.argmax(-1).tolist()):
            preds[j] = p
    model.train(was)
    return preds, loss / len(examples)


def accuracy(model, examples, device, R_fn, batch_size=100, opts=None, with_loss=False):
    preds, loss = predict(model, examples, device, R_fn, batch_size, opts)
    acc = sum(p == e["target"] for p, e in zip(preds, examples)) / len(examples)
    return (acc, loss) if with_loss else acc


def by_target(preds, examples):
    out = {}
    for p, e in zip(preds, examples):
        c = out.setdefault(str(e["target"]), [0, 0])
        c[0] += int(p == e["target"])
        c[1] += 1
    return out


@torch.no_grad()
def maxconf(model, examples, device, T_max, batch_size=50):
    """Maximum-confidence loop count (Fan et al. 2025, Eq. 2) over the whole set: t* = argmin_t mean CE(logits_t,
    argmax logits_t). Returns accuracy at t*, t*, and the best accuracy over t (an oracle, for reference)."""
    was = model.training
    model.eval()
    ce, correct = torch.zeros(T_max), torch.zeros(T_max)
    for i in range(0, len(examples), batch_size):
        tok, L, y = data.collate(examples[i:i + batch_size], device)
        _, extra = model(tok, L, R=T_max, readout_loops=list(range(1, T_max + 1)))
        for t, lg in enumerate(extra):
            lp = torch.log_softmax(lg.float(), -1)
            ce[t] += float(-lp.max(-1).values.sum())
            correct[t] += float((lg.argmax(-1) == y).sum())
    model.train(was)
    t = int(ce.argmin())
    return {"acc": float(correct[t]) / len(examples), "t": t + 1, "oracle_acc": float(correct.max()) / len(examples),
            "oracle_t": int(correct.argmax()) + 1}


def save(obj, path):
    """Write atomically, so a job cancelled mid-write never leaves a broken file."""
    torch.save(obj, path + ".tmp")
    os.replace(path + ".tmp", path)


def lr_at(step, args, t_full=0):
    if getattr(args, "schedule", "cosine") == "fan_paper":  # constant until the whole training range is in, then cosine to 0
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        if step < t_full:
            return args.lr
        return args.lr * 0.5 * (1 + math.cos(math.pi * (step - t_full) / max(1, args.steps - t_full)))
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    p = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=data.TASKS)
    ap.add_argument("--arm", required=True, choices=["yang", "fan", "nonlooped"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--b", type=int, default=None, help="yang: loops in training (default: per task)")
    ap.add_argument("--T", type=int, default=None, help="yang: loss over the last T loops (default: 3b/4)")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--val-size", type=int, default=1000)
    ap.add_argument("--test-per-size", type=int, default=200)
    ap.add_argument("--max-test-size", type=int, default=None, help="skip test sizes above this (quick runs)")
    ap.add_argument("--curriculum", type=float, default=0.0,
                    help="if > 0: training sizes grow from the smallest to the whole check range over this "
                         "fraction of the steps (the same schedule for every arm)")
    ap.add_argument("--curriculum-interval", type=int, default=0,
                    help="if > 0: start at the smallest size and add the next size every this many steps")
    ap.add_argument("--schedule", default="cosine", choices=["cosine", "fan_paper"])
    ap.add_argument("--ema", type=float, default=0.0, help="if > 0: evaluate/save an EMA of the weights")
    ap.add_argument("--select", default="acc", choices=["acc", "acc_loss"])
    ap.add_argument("--maxconf", action="store_true", help="looped arms: also test with max-confidence stopping")
    ap.add_argument("--stop-after", type=int, default=None, help="testing only: stop after this step")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/e2")
    ap.add_argument("--name", default=None)
    args = ap.parse_args(argv)
    if args.arm == "yang":
        args.b = args.b or YANG_B[args.task]
        args.T = args.T or max(1, round(0.75 * args.b))
    name = args.name or f"{args.task}_{args.arm}_L{args.layers}_d{args.d}_s{args.seed}"
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    log_path, state_path = os.path.join(out, "log.json"), os.path.join(out, "state.pt")
    if os.path.exists(log_path) and "test" in json.load(open(log_path)):
        print(f"{name}: already finished, skipping", flush=True)
        return

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    spec = task_spec(args.task)
    model = build(args, spec).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    ema = copy.deepcopy(model).requires_grad_(False) if args.ema > 0 else None
    evm = ema if ema is not None else model  # the model that is evaluated and saved
    check = data.SIZES[args.task]["check"]
    val = data.make_set(args.task, check, -(-args.val_size // len(check)), seed=VAL_SEED + args.seed)
    near = data.make_set(args.task, [NEAR_OOD[args.task]], 200, seed=VAL_SEED + 100 + args.seed)
    modes = loop_modes(args)
    log = {"config": vars(args), "device": str(device), "n_params": n_params(model), "history": [], "resumed": []}
    start, best, elapsed = 0, -1.0, 0.0
    if os.path.exists(state_path):  # resume after a cancelled job: model, optimizer, data stream, history
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        if ema is not None:
            ema.load_state_dict(st["ema"])
        rng.setstate(st["rng"])
        torch.set_rng_state(st["torch_rng"].cpu())
        start, best, elapsed, log = st["step"], st["best"], st["elapsed"], st["log"]
        log["resumed"].append(start)
        print(f"{name}: resumed at step {start}", flush=True)
    print(f"{name}: {log['n_params']} parameters on {device}", flush=True)

    def sizes_at(step):
        if args.curriculum_interval > 0:
            return check[:min(len(check), 1 + step // args.curriculum_interval)]
        if args.curriculum <= 0:
            return check
        frac = min(1.0, (step + 1) / (args.curriculum * args.steps))
        return check[:max(1, math.ceil(frac * len(check)))]

    t_full = next((t for t in range(args.steps) if sizes_at(t)[-1] == check[-1]), 0)
    if isinstance(best, float):
        best = (best,)
    t0, run_loss = time.time() - elapsed, 0.0
    for step in range(start, args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args, t_full)
        allowed = sizes_at(step)
        batch = [data.make_example(args.task, rng.choice(allowed), rng) for _ in range(args.batch)]
        tok, L, y = data.collate(batch, device)
        if args.arm == "yang":
            logits, extra = model(tok, L, R=args.b, readout_loops=list(range(args.b - args.T + 1, args.b + 1)))
            loss = sum(F.cross_entropy(lg, y) for lg in extra) / len(extra)
        else:  # fan: R from the input; nonlooped: one pass
            loss = F.cross_entropy(model(tok, L), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - args.ema)
        run_loss = run_loss + loss.detach()  # no GPU sync per step
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            row = {"step": step + 1, "loss": float(run_loss) / args.eval_every, "grad_norm": float(gnorm),
                   "max_train_size": allowed[-1], "time": time.time() - t0}
            run_loss = 0.0
            for m, fn in modes.items():
                row[f"val_{m}"], row[f"val_loss_{m}"] = accuracy(evm, val, device, fn, with_loss=True)
                row[f"near_{m}"] = accuracy(evm, near, device, fn)
            log["history"].append(row)
            # select only once the whole check range is in training, so curriculum runs are not picked early
            if allowed[-1] != check[-1]:
                score = (-1.0,)
            elif args.select == "acc_loss":  # Yang: the trained mode b only (no second try with the rule)
                m = "b" if "b" in modes else next(iter(modes))
                score = (row[f"val_{m}"], -row[f"val_loss_{m}"])
            else:
                score = (max(row[f"val_{m}"] for m in modes),)
            if score > best:
                best = score
                save(evm.state_dict(), os.path.join(out, "best.pt"))
            st = {"model": model.state_dict(), "opt": opt.state_dict(), "rng": rng.getstate(),
                  "torch_rng": torch.get_rng_state(), "step": step + 1, "best": best,
                  "elapsed": time.time() - t0, "log": log}
            if ema is not None:
                st["ema"] = ema.state_dict()
            save(st, state_path)
            print(json.dumps(row), flush=True)
            json.dump(log, open(log_path, "w"), indent=1)
            if args.stop_after is not None and step + 1 >= args.stop_after:
                return
    save(evm.state_dict(), os.path.join(out, "last.pt"))

    # final test on fixed sets: a few check-range sizes plus every OOD size, for the best and last checkpoints
    sizes = check[::max(1, len(check) // 4)] + [check[-1]] + data.SIZES[args.task]["ood"]
    sizes = sorted(set(n for n in sizes if args.max_test_size is None or n <= args.max_test_size))
    tests = {n: data.make_set(args.task, [n], args.test_per_size, seed=TEST_SEED * 100003 + n) for n in sizes}
    log["test"] = {}
    for ck in ("best", "last"):
        model.load_state_dict(torch.load(os.path.join(out, ck + ".pt"), map_location=device))
        log["test"][ck] = {}
        for m, fn in modes.items():
            rows = []
            for n in sizes:
                preds, _ = predict(model, tests[n], device, fn, batch_size=50)
                rows.append({"size": n, "acc": sum(p == e["target"] for p, e in zip(preds, tests[n])) / len(preds),
                             "majority": majority_rate(tests[n]),
                             "majority_fixed": fixed_majority(args.task, n, tests[n]), "ood": n > check[-1],
                             "by_target": by_target(preds, tests[n])})
            log["test"][ck][m] = rows
        if args.maxconf and args.arm != "nonlooped":
            log["test"][ck]["maxconf"] = []
            for n in sizes:
                R = int(model.default_loops(torch.tensor([max(len(e["tokens"]) for e in tests[n])])).max())
                r = maxconf(model, tests[n], device, T_max=2 * R + 4)
                log["test"][ck]["maxconf"].append({"size": n, "ood": n > check[-1], "rule_R": R, **r})
    log["train_time"] = time.time() - t0
    json.dump(log, open(log_path, "w"), indent=1)
    for m, rows in log["test"]["best"].items():
        print(f"test (best, R={m}): " + " ".join(f"{r['size']}:{r['acc']:.2f}" for r in rows), flush=True)


if __name__ == "__main__":
    main()
