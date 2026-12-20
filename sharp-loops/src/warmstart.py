"""E4: train the written architecture starting from (or near) the written weights, and watch what happens to
accuracy beyond the training range.

Starting points (--init):
  interp   theta_0 = (1 - alpha) * theta_written + alpha * theta_random, where theta_random has the same shape and,
           tensor by tensor, the same root-mean-square size as theta_written (a random direction at the written
           scale). alpha = 0 is the written network itself; alpha = 1 is a random network of the written architecture
           (the LoopedWSP "reset and retrain" baseline). Tensors that mix huge and small entries (the parity position
           table reaches 1.7e7) have their small entries swamped, so even alpha = 1e-6 can break the start.
  mult     theta_0 = theta_written * (1 + alpha * eps), eps ~ N(0, 1) per entry: every entry moves by the same
           relative amount, so small alpha keeps the written computation (used by the second E4 grid).
  soften   the written weights with every attention query matrix divided by tau (E1's softening), which already
           fails on long inputs: does training on short inputs re-sharpen attention?

Optimisation: Adam with a per-tensor step size proportional to the tensor's written RMS size (the written weights
span 1e-1 to 1e7, so one absolute step size would freeze some tensors and scramble others), or SGD with heavy-ball
momentum (--momentum). The SGD step can be set relative to the curvature at the start: --lr-rel k gives
lr = k * 2 (1 + momentum) / lambda_max, so k = 1 is the stability bound on a quadratic. Decay: --wd (decoupled,
shrinks by lr * wd per step, so it vanishes with the step size) or --shrink s (every weight times (1 - s) per step,
independent of the step size). The log records the loss on one fixed batch before and after training, the curvature
estimate's convergence, and the full test at step 0, so "kept" can be told apart from "did not move". Loss: cross entropy on the answer at the
final loop, R from the written loop rule. float64 throughout (logits reach ~1e13).

    python -m src.warmstart --task graph --init interp --alpha 0.03 --wd 0.01 --seed 0 --out results/e4
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F

from . import curvature, data, looped
from .train import pick_device, save

TEST_SEED, VAL_SEED = 2000, 3000
TRACK_OOD = {"parity": [64, 512], "chains": [24, 48], "graph": [24, 40]}  # long sizes tracked during training


@torch.no_grad()
def accuracy(net, examples, device, batch_size=100, stats=None):
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["tokens"]))
    correct = 0
    for i in range(0, len(order), batch_size):
        tok, L, y = data.collate([examples[j] for j in order[i:i + batch_size]], device)
        correct += int((net(tok, L, stats=stats).argmax(-1) == y).sum())
    return correct / len(examples)


def init_params(net, args, gen):
    """Set the starting point in place; returns {key: written tensor} for distance tracking."""
    written = {k: v.detach().clone() for k, v in net.named_arrays().items()}
    with torch.no_grad():
        for k, p in net.named_arrays().items():
            if args.init == "interp" and args.alpha > 0:
                rms = p.pow(2).mean().sqrt()
                r = torch.randn(p.shape, generator=gen, dtype=p.dtype).to(p.device) * (rms if rms > 0 else 1.0)
                p.copy_((1 - args.alpha) * p + args.alpha * r)
            elif args.init == "mult" and args.alpha > 0:
                p.mul_(1 + args.alpha * torch.randn(p.shape, generator=gen, dtype=p.dtype).to(p.device))
            elif args.init == "soften" and k.endswith(".Wq"):
                p.div_(args.tau)
            if k.startswith("out.") and args.readout_scale != 1.0:
                p.mul_(args.readout_scale)
    return written


def weight_report(net, written):
    """Relative distance from the written weights and relative size, per component group."""
    groups = {"attn_q": ".Wq", "attn_kvo": (".Wk", ".Wv", ".Wo"), "mlp": (".W1", ".b1", ".W2", ".b2"),
              "emb": "emb.", "out": "out."}
    rep = {}
    with torch.no_grad():
        for g, pat in groups.items():
            pats = pat if isinstance(pat, tuple) else (pat,)
            keys = [k for k in written if any(s in k for s in pats)]
            if not keys:
                continue
            w = torch.cat([written[k].flatten() for k in keys])
            c = torch.cat([net.p(k).detach().flatten() for k in keys])
            rep[g] = {"dist": float((c - w).norm() / w.norm().clamp_min(1e-300)),
                      "scale": float(c.norm() / w.norm().clamp_min(1e-300))}
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=data.TASKS)
    ap.add_argument("--init", default="interp", choices=["interp", "mult", "soften"])
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--shrink", type=float, default=0.0,
                    help="multiply every weight by (1 - shrink) after each step (decay independent of the step size)")
    ap.add_argument("--momentum", type=float, default=0.9, help="sgd only")
    ap.add_argument("--lr-rel", type=float, default=None,
                    help="sgd only: lr = k * 2 (1 + momentum) / |lambda_max| at the start (k = 1: quadratic stability bound)")
    ap.add_argument("--curv-batch", type=int, default=256)
    ap.add_argument("--curv-iters", type=int, default=200)
    ap.add_argument("--opt", default="adam", choices=["adam", "sgd"],
                    help="adam: per-tensor step size lr * written RMS; sgd: plain SGD with momentum 0.9, step lr")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--sgd-c", type=float, default=None,
                    help="sgd only: set lr = c * 2 / lambda_max at the starting point (c < 1: inside the stable range)")
    ap.add_argument("--lr-max", type=float, default=1.0,
                    help="cap on the --sgd-c step size (a nearly flat start would otherwise get a huge step)")
    ap.add_argument("--readout-scale", type=float, default=1.0,
                    help="multiply out.W and out.b by this at the start (answers unchanged; the written margin of 1 "
                         "logit becomes this many, so the start is closer to a loss minimum)")
    ap.add_argument("--trainable", default="all", choices=["all", "support", "readout", "support_readout"],
                    help="support: only entries that are nonzero in the written network move (so Adam cannot move "
                         "exact zeros); readout: only the out.* tensors move; support_readout: both")
    ap.add_argument("--warmup", type=int, default=0, help="linear learning-rate warm-up over this many steps")
    ap.add_argument("--clip", type=float, default=None, help="clip the (masked) gradient norm to this value")
    ap.add_argument("--spike-guard", type=float, default=None,
                    help="if the minibatch loss exceeds this multiple of its running mean, skip the update and "
                         "halve the learning rate for the rest of the run")
    ap.add_argument("--train-max", type=int, default=None,
                    help="also train on the longer test sizes up to this size (default: training range only)")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--test-per-size", type=int, default=200)
    ap.add_argument("--max-test-size", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/e4")
    ap.add_argument("--name", default=None)
    args = ap.parse_args(argv)
    lr_tag = (f"c{args.sgd_c:g}" if args.sgd_c is not None else f"k{args.lr_rel:g}" if args.lr_rel is not None
              else f"{args.lr:g}")
    name = args.name or (f"{args.task}_{args.init}_a{args.alpha:g}_t{args.tau:g}_r{args.readout_scale:g}_{args.opt}"
                         f"{lr_tag}_wd{args.wd:g}_s{args.seed}")
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    log_path, state_path = os.path.join(out, "log.json"), os.path.join(out, "state.pt")
    if os.path.exists(log_path) and "test" in json.load(open(log_path)):
        print(f"{name}: already finished, skipping", flush=True)
        return

    device = pick_device(args.device)
    if device.type == "mps":
        device = torch.device("cpu")  # no float64 on MPS
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    net = looped.LoopedNet.from_name(args.task).to(device)
    written = init_params(net, args, torch.Generator().manual_seed(10_000 + args.seed))
    curv = lambda: curvature.top_eigenvalue(net, args.task, batch=args.curv_batch, iters=args.curv_iters, seed=args.seed)
    c0 = curv()
    lam0, loss0 = c0["lam"], c0["loss"]
    if (args.sgd_c is not None or args.lr_rel is not None) and args.opt != "sgd":
        raise SystemExit("--sgd-c / --lr-rel need --opt sgd")
    if args.sgd_c is not None:
        args.lr = min(args.sgd_c * 2.0 / max(abs(lam0), 1e-30), args.lr_max)
    if args.lr_rel is not None:
        args.lr = args.lr_rel * 2.0 * (1 + args.momentum) / abs(lam0) if math.isfinite(lam0) and lam0 != 0 else float("nan")
    print(f"{name}: lambda_max at start {lam0:.3e} (converged {c0['converged']}, {c0['iters']} iters, "
          f"asymmetry {c0['sym']:.1e}), loss {loss0:.4g}, lr {args.lr:.3e}", flush=True)
    groups = []
    for k, p in net.named_arrays().items():
        rms = float(written[k].pow(2).mean().sqrt())
        lr = args.lr * (rms if rms > 0 else 1.0) if args.opt == "adam" else args.lr
        groups.append({"params": [p], "lr": lr, "base_lr": lr, "weight_decay": args.wd * args.lr / lr, "key": k})
    if args.opt == "adam":
        opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-8)  # tiny gradients (saturated attention) -> tiny steps
    else:  # decoupled decay for SGD too: every tensor shrinks by (1 - lr * wd) per step
        for g in groups:
            g["weight_decay"] = 0.0
        opt = torch.optim.SGD(groups, momentum=args.momentum)
    check = data.SIZES[args.task]["check"]
    train_sizes = check + [n for n in data.SIZES[args.task]["ood"] if args.train_max and n <= args.train_max]
    masks = None
    if args.trainable != "all":
        def mask(k, w):
            sup, ro = (w != 0).to(w.dtype), torch.full_like(w, float(k.startswith("out.")))
            return {"support": sup, "readout": ro, "support_readout": torch.maximum(sup, ro)}[args.trainable]
        masks = {k: mask(k, w) for k, w in written.items()}
    val = data.make_set(args.task, check, -(-300 // len(check)), seed=VAL_SEED + args.seed)
    track = {n: data.make_set(args.task, [n], 100, seed=VAL_SEED + 200 + n) for n in TRACK_OOD[args.task]}
    probe = data.make_set(args.task, [TRACK_OOD[args.task][-1]], 50, seed=VAL_SEED + 999)

    def evaluate_now(step, loss):
        st = looped.AttnStats()
        row = {"step": step, "loss": loss, "val": accuracy(net, val, device),
               "ood": {str(n): accuracy(net, ex, device) for n, ex in track.items()}}
        accuracy(net, probe, device, stats=st)
        s = st.summary()
        row["probe_max_weight"] = sum(v["max_weight"] for v in s.values()) / max(1, len(s))
        row["weights"] = weight_report(net, written)
        return row

    log = {"config": vars(args), "device": str(device), "history": [], "resumed": [],
           "lambda_max": {"start": lam0}, "curvature": {"start": c0}, "start_loss": loss0}
    sizes = sorted(set(check[::max(1, len(check) // 4)] + [check[-1]] + data.SIZES[args.task]["ood"]))
    sizes = [n for n in sizes if args.max_test_size is None or n <= args.max_test_size]

    def full_test():
        return [{"size": n, "acc": accuracy(net, data.make_set(args.task, [n], args.test_per_size,
                                                                seed=TEST_SEED * 100003 + n), device, 50),
                 "ood": n > check[-1]} for n in sizes]

    if not math.isfinite(args.lr):  # curvature estimate failed: record why and mark the run finished
        log["invalid"] = "non-finite lambda_max at the start"
        log["test0"] = full_test()
        log["test"] = []
        json.dump(log, open(log_path, "w"), indent=1)
        print(f"{name}: invalid ({log['invalid']})", flush=True)
        return
    start, elapsed = 0, 0.0
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location=device, weights_only=False)
        net.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        rng.setstate(st["rng"])
        start, elapsed, log = st["step"], st["elapsed"], st["log"]
        log["resumed"].append(start)
    else:
        log["test0"] = full_test()
        log["history"].append(evaluate_now(0, None))
        print(json.dumps(log["history"][-1]), flush=True)
    t0, run_loss, nonfinite = time.time() - elapsed, 0.0, 0
    lr_scale, loss_ema, spikes = log.get("lr_scale", 1.0), log.get("loss_ema"), log.get("spikes", 0)
    for step in range(start, args.steps):
        frac = step / max(1, args.steps)
        for g in opt.param_groups:  # cosine decay to 10%
            g["lr"] = g["base_lr"] * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac))) * lr_scale
            if args.warmup:
                g["lr"] *= min(1.0, (step + 1) / args.warmup)
            if args.opt == "adam":
                g["weight_decay"] = args.wd * args.lr / g["base_lr"]
        batch = [data.make_example(args.task, rng.choice(train_sizes), rng) for _ in range(args.batch)]
        tok, L, y = data.collate(batch, device)
        loss = F.cross_entropy(net(tok, L), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if masks is not None:
            for k, p in net.named_arrays().items():
                if p.grad is not None:
                    p.grad.mul_(masks[k])
        if args.clip:
            torch.nn.utils.clip_grad_norm_([p for p in net.parameters() if p.grad is not None], args.clip)
        ok = all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
        if ok and args.spike_guard:
            lv = float(loss.detach())
            if loss_ema is not None and step >= 50 and lv > args.spike_guard * loss_ema:
                ok, lr_scale, spikes = False, lr_scale * 0.5, spikes + 1  # skip and calm down
                nonfinite -= 1  # not a non-finite step
            else:
                loss_ema = lv if loss_ema is None else 0.98 * loss_ema + 0.02 * lv
        if ok:
            opt.step()
            if args.opt == "sgd" and args.wd > 0:
                with torch.no_grad():
                    for g in opt.param_groups:
                        for p in g["params"]:
                            p.mul_(1 - g["lr"] * args.wd)
            if args.shrink > 0:
                with torch.no_grad():
                    for p in net.parameters():
                        p.mul_(1 - args.shrink)
        else:
            nonfinite += 1  # skip the update; counted in the log
        run_loss += float(loss.detach()) if torch.isfinite(loss) else 0.0
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            row = evaluate_now(step + 1, run_loss / args.eval_every)
            row["skipped_nonfinite"], row["time"] = nonfinite, time.time() - t0
            row["spikes"], row["lr_scale"] = spikes, lr_scale
            log["lr_scale"], log["loss_ema"], log["spikes"] = lr_scale, loss_ema, spikes
            run_loss = 0.0
            log["history"].append(row)
            save({"model": net.state_dict(), "opt": opt.state_dict(), "rng": rng.getstate(), "step": step + 1,
                  "elapsed": time.time() - t0, "log": log}, state_path)
            json.dump(log, open(log_path, "w"), indent=1)
            print(json.dumps({k: row[k] for k in ("step", "loss", "val", "ood", "probe_max_weight")}), flush=True)
    save(net.state_dict(), os.path.join(out, "last.pt"))
    try:
        c1 = curv()
        log["curvature"]["end"] = c1
        log["lambda_max"]["end"] = c1["lam"]
        log["end_loss"] = c1["loss"]  # same fixed batch as start_loss
    except RuntimeError as e:  # non-finite weights
        log["lambda_max"]["end"] = str(e)[:200]
        log["end_loss"] = float("nan")
    log["test"] = full_test()
    log["train_time"] = time.time() - t0
    json.dump(log, open(log_path, "w"), indent=1)
    print("test: " + " ".join(f"{r['size']}:{r['acc']:.2f}" for r in log["test"]), flush=True)


if __name__ == "__main__":
    main()
