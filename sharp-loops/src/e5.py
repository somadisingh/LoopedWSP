"""E5: failure analysis of a trained E2 model (inference only).

  loops      looped models: accuracy after every loop t = 1 .. 4 R(n) (R = the written loop rule), at the largest
             training size and at longer sizes ("overthinking" curves)
  attention  attention sharpness at every test size: mean largest weight per query row, and entropy divided by
             log(number of keys) (0 = one-hot, 1 = uniform)
  errors     every prediction at the longer sizes, with what the error looks like:
             chains: does the wrong answer equal the value of an earlier variable of the chain (stopped early)?
             graph:  predicted "unreachable" vs a distance, and whether a distance is too short or too long

    python -m src.e5 --run results/e2/graph_fan_s0 --name e5_graph_fan_s0 --out results/e5
"""
import argparse
import json
import math
import os
import re
import time

import torch

from . import data
from .models import Baseline, task_spec
from .train import TEST_SEED, pick_device

MULTS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]


class Sharpness:
    """Running attention-sharpness means over real query rows with at least 2 keys. Takes baseline attention
    (append: B, heads, T, T, one call per layer in order) and written-network attention (add: one head, B, T, T, with
    the mask of active query rows). Per head and layer, over all rows and over the answer row only (the last real
    token, which the readout uses): the mean largest weight, and entropy / log(number of keys) (0 = one key,
    1 = uniform). summary() -> {"layer": {L0: ..}, "head": {L0h0: ..}, "ans_head": {L0h0: ..}}."""

    def __init__(self, lengths, causal):
        self.L, self.causal, self.s = lengths, causal, {}
        self.calls, self.n_layers = 0, 1

    def _reduce(self, l, a, head0=0, extra_ok=None):
        if a.dim() == 3:
            a = a.unsqueeze(1)
        B, H, T = a.shape[0], a.shape[1], a.shape[-1]
        q = torch.arange(T, device=a.device)
        real = q[None, :] < self.L[:, None]                                   # (B, T) real query rows
        if extra_ok is not None:
            real = real & extra_ok.bool()
        nk = torch.minimum(q[None, :] + 1, self.L[:, None]) if self.causal else self.L[:, None].expand(B, T)
        ok = real & (nk >= 2)
        ans = ok & (q[None, :] == (self.L - 1)[:, None])
        amax = a.max(-1).values                                                # (B, H, T)
        ent = -(a * torch.log(a.clamp_min(1e-30))).sum(-1) / torch.log(nk.clamp_min(2).to(a.dtype))[:, None, :]
        for h in range(H):
            for kind, m in (("all", ok), ("ans", ans)):
                w = m.to(a.dtype)
                acc = self.s.setdefault((kind, l, head0 + h), [0.0, 0.0, 0.0])
                acc[0] += float((amax[:, h] * w).sum())
                acc[1] += float((ent[:, h] * w).sum())
                acc[2] += float(w.sum())

    def append(self, a):
        self._reduce(self.calls % self.n_layers, a.detach())
        self.calls += 1

    def add(self, l, i, a, ok=None):
        self._reduce(l, a.detach(), head0=i, extra_ok=ok)

    def summary(self):
        res = {"layer": {}, "head": {}, "ans_head": {}}
        per_layer = {}
        for (kind, l, h), (m, e, n) in sorted(self.s.items()):
            stat = {"max_weight": m / max(n, 1), "norm_entropy": e / max(n, 1)}
            res["head" if kind == "all" else "ans_head"][f"L{l}h{h}"] = stat
            if kind == "all":
                t = per_layer.setdefault(l, [0.0, 0.0, 0.0])
                t[0], t[1], t[2] = t[0] + m, t[1] + e, t[2] + n
        res["layer"] = {f"L{l}": {"max_weight": m / max(n, 1), "norm_entropy": e / max(n, 1)}
                        for l, (m, e, n) in sorted(per_layer.items())}
        return res


def chain_values(text):
    """Values of the chain's variables in hop order (root first), and the queried variable."""
    stmts, query = text.split("; ? ")
    val, parent = {}, {}
    for st in stmts.split("; "):
        lhs, rhs = st.split(" = ")
        m = re.fullmatch(r"(x\d+) ([+-]) (\d+)", rhs)
        if m:
            parent[lhs] = (m.group(1), int(m.group(3)) * (1 if m.group(2) == "+" else -1))
        else:
            val[lhs] = int(rhs)
    order, v = [query], query
    while v in parent:
        v = parent[v][0]
        order.append(v)
    order.reverse()
    for v in order[1:]:
        val[v] = val[parent[v][0]] + parent[v][1]
    return [val[v] for v in order]


def error_kind(task, ex, pred):
    if pred == ex["target"]:
        return "correct"
    if task == "chains":
        vals = chain_values(ex["text"])
        hits = [k for k, x in enumerate(vals[:-1]) if x == pred]
        return f"earlier_hop_{len(vals) - 1 - max(hits)}_back" if hits else ("off_by_le3" if abs(pred - ex["target"]) <= 3
                                                                           else "other")
    if task == "graph":
        unr = data.io(task)["unreachable"]
        if pred == unr:
            return "said_unreachable"
        if ex["target"] == unr:
            return "said_distance_when_unreachable"
        return "distance_too_short" if pred < ex["target"] else "distance_too_long"
    return "wrong"


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="results/e5")
    ap.add_argument("--ckpt", default="best")
    ap.add_argument("--per-size", type=int, default=100)
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    out = os.path.join(args.out, args.name)
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(os.path.join(args.run, "log.json")))["config"]
    task, device = cfg["task"], pick_device(args.device)
    spec = task_spec(task)
    looped = cfg["arm"] != "nonlooped"
    model = Baseline(spec, d=cfg["d"], heads=cfg["heads"], layers=cfg["layers"], looped=looped)
    model.load_state_dict(torch.load(os.path.join(args.run, args.ckpt + ".pt"), map_location="cpu"))
    model.to(device).eval()
    check, ood = data.SIZES[task]["check"], data.SIZES[task]["ood"]
    sizes = sorted(set(check[::max(1, len(check) // 4)] + [check[-1]] + ood))
    tests = {n: data.make_set(task, [n], args.per_size, seed=TEST_SEED * 100003 + n + 7) for n in sizes}
    causal = spec["mask"] == "causal"
    t0 = time.time()
    res = {"source": args.run, "config": cfg, "attention": {}, "acc": {}, "errors": {}, "loops": {}}

    def batches(exs):
        for i in range(0, len(exs), args.batch):
            yield exs[i:i + args.batch]

    for n in sizes:
        sh, correct, recs = Sharpness(None, causal), 0, []
        sh.n_layers = cfg["layers"]
        for b in batches(tests[n]):
            tok, L, y = data.collate(b, device)
            sh.L, sh.calls = L, 0
            pred = model(tok, L, opts=None, stats=sh).argmax(-1).tolist()
            for ex, p in zip(b, pred):
                correct += p == ex["target"]
                if n > check[-1]:
                    r = {"target": ex["target"], "pred": p, "kind": error_kind(task, ex, p)}
                    if task == "chains":  # the chain's values in hop order, for chance rates of each error kind
                        r["vals"] = chain_values(ex["text"])
                    recs.append(r)
        res["attention"][n] = sh.summary()
        res["acc"][n] = correct / len(tests[n])
        if recs:
            res["errors"][n] = recs
    if looped:
        curve_sizes = [check[-1]] + ood[:max(1, len(ood) // 2)]
        for n in curve_sizes:
            hits = {m: 0 for m in MULTS}
            by_t, R_sum = None, 0
            for b in batches(tests[n]):
                tok, L, y = data.collate(b, device)
                Rn = model.default_loops(L)
                Rmax = int(math.ceil(max(MULTS) * int(Rn.max())))
                logits, extra = model(tok, L, R=Rmax, readout_loops=list(range(1, Rmax + 1)))
                P = torch.stack(extra, 0).argmax(-1)                          # (Rmax, B)
                ok = (P == y[None, :]).float()
                by_t = ok.sum(1) if by_t is None else by_t[:len(ok)] + ok.sum(1)[:len(by_t)]
                for m in MULTS:
                    t = (m * Rn.float()).round().clamp(1, Rmax).long() - 1
                    hits[m] += int(ok[t, torch.arange(len(b), device=device)].sum())
                R_sum += int(Rn.sum())
            res["loops"][n] = {"rule_R": int(round(R_sum / len(tests[n]))), "b": cfg.get("b"),
                               "acc_at_mult": {str(m): hits[m] / len(tests[n]) for m in MULTS},
                               "acc_by_loop": (by_t / len(tests[n])).tolist()}
    res["test"] = res["acc"]  # marks the run finished for scripts/e2_grid.py
    res["time"] = time.time() - t0
    json.dump(res, open(os.path.join(out, "log.json"), "w"))
    print(args.name, "acc", {n: round(a, 2) for n, a in res["acc"].items()}, f"{res['time']:.0f}s", flush=True)
    for n, d in res["loops"].items():
        print("  loops n", n, d["acc_at_mult"], flush=True)


if __name__ == "__main__":
    main()
