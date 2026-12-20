"""E6 (Idea 3): train a fresh looped model with the written network's per-loop hidden states as extra targets, then
test it on longer inputs exactly like E2.

    python -m src.state_sup --task graph --student wsp --sup all --seed 0 --out results/e6

The written network (float64, frozen) is the teacher. For every training input it gives its hidden state of every token
after every loop, S_0 (the embedding) .. S_R, with R from the written loop rule. Targets are divided per dimension by
a fixed scale s (the largest |value| of that dimension over training-range inputs, at least 1), so every target is in
[-1, 1] inside the training range.

Students
  std       the E2 Fan model (pre-LN looped block with input injection, d 128, R from the rule) plus a linear head that
            maps its hidden state after each loop to the written state.
  wsp       the written network's own architecture (same width, heads, MLP sizes, loop rule, no LayerNorm), randomly
            initialised, working in the scaled coordinates h / s. Its input encoding is the written one (frozen), so
            it starts exactly at S_0 / s and only the loop block and readout are learned.
  wsp_gain  wsp with a learnable log-scale per parameter tensor (W = exp(g) V), so Adam can reach the very large
            weights the written solution uses without millions of steps.

Supervision
  ans       answer only (cross entropy at the last loop): the from-scratch baseline for that student.
  final     + mean squared error to the written state after the last loop (every token).
  all       + mean squared error to the written state after every loop (process supervision, free running).
  step      teacher forcing (wsp students only): one loop applied to the written state S_t must give S_{t+1}, for every
            t; the readout is trained on the written final state. Tested free running like every other arm.

Logs (as train.py) plus, on every test size: final-state error and, for wsp students, one-step error from the written
states (did the student learn the loop body on longer inputs, even if errors pile up when it runs free?).
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from torch import nn

from . import data
from .evaluate import majority_rate
from .looped import LoopedNet, n_loops
from .models import Baseline, n_params, task_spec
from .train import NEAR_OOD, TEST_SEED, VAL_SEED, lr_at, pick_device, save

SCALE_SEED = 4000


# ---------------------------------------------------------------------------------------------------- the teacher
@torch.no_grad()
def teacher_states(net, tok, L):
    """Written-network states of every token: (B, Rmax + 1, T, d) float64 (index 0 = embedding), and R (B,).
    Inputs whose R loops are done keep their state, as in LoopedNet.forward."""
    B, T, _ = tok.shape
    R = torch.tensor([n_loops(net.cfg["loops"], int(n)) for n in L], device=tok.device)
    h = net.embed(tok)
    mask = net.attn_mask(L, T)
    S = [h]
    for t in range(int(R.max())):
        x = h
        for l in range(len(net.heads)):
            x = net.layer(l, x, mask)
        h = torch.where((t < R)[:, None, None], x, h)
        S.append(h)
    return torch.stack(S, 1), R


@torch.no_grad()
def state_scale(net, task, device):
    """Per-dimension scale: max |state| over training-range inputs (all tokens, all loops), at least 1."""
    ex = data.make_set(task, data.SIZES[task]["check"], 20, seed=SCALE_SEED)
    s = torch.ones(net.cfg["d_model"], dtype=torch.float64, device=device)
    for i in range(0, len(ex), 50):
        tok, L, _ = data.collate(ex[i:i + 50], device)
        S, _ = teacher_states(net, tok, L)
        valid = torch.arange(tok.shape[1], device=device)[None, :] < L[:, None]
        s = torch.maximum(s, S.abs().amax(1)[valid].amax(0))
    return s


# ---------------------------------------------------------------------------------------------------- students
class WSPStudent(nn.Module):
    """The written architecture with fresh weights, in scaled coordinates z = h / s (see module doc)."""

    def __init__(self, teacher, scale, gain=False, init=0.5, dtype=torch.float64):
        super().__init__()
        self.cfg, self.heads, self.fields, self.gain = teacher.cfg, teacher.heads, teacher.fields, gain
        self.register_buffer("scale", scale.to(dtype))
        for f in self.fields:  # frozen written input encoding, scaled
            self.register_buffer("emb_" + f, (teacher.p("emb." + f).detach() / scale).to(dtype))
        self.w = nn.ParameterDict()
        self.g = nn.ParameterDict()
        for k in teacher.keys:
            if k.startswith("emb."):
                continue
            shape = tuple(teacher.p(k).shape)
            v = torch.zeros(shape, dtype=dtype)
            if len(shape) == 2:
                nn.init.normal_(v, std=init / math.sqrt(shape[0]))
            name = k.replace(".", "_")
            self.w[name] = nn.Parameter(v)
            if gain:
                self.g[name] = nn.Parameter(torch.zeros((), dtype=dtype))

    def p(self, key):
        name = key.replace(".", "_")
        return self.w[name] * torch.exp(self.g[name]) if self.gain else self.w[name]

    def default_loops(self, lengths):
        return torch.tensor([n_loops(self.cfg["loops"], int(n)) for n in lengths], device=lengths.device)

    def embed(self, tokens):
        B, T, _ = tokens.shape
        if self.cfg["position_field"]:
            pos = torch.arange(T, device=tokens.device).expand(B, T)
            tokens = torch.cat([tokens, pos[..., None]], dim=-1)
        return sum(getattr(self, "emb_" + f)[tokens[..., i]] for i, f in enumerate(self.fields))

    attn_mask = LoopedNet.attn_mask

    def layer(self, l, h, mask):
        if self.heads[l]:
            Q, K, V = h @ self.p(f"L{l}.Wq"), h @ self.p(f"L{l}.Wk"), h @ self.p(f"L{l}.Wv")
            outs, q0, v0 = [], 0, 0
            for dk, dv in self.heads[l]:
                s = Q[..., q0:q0 + dk] @ K[..., q0:q0 + dk].transpose(-1, -2) / math.sqrt(dk) + mask[:, 0]
                outs.append(torch.softmax(s, dim=-1) @ V[..., v0:v0 + dv])
                q0, v0 = q0 + dk, v0 + dv
            h = h + torch.cat(outs, dim=-1) @ self.p(f"L{l}.Wo")
        return h + torch.relu(h @ self.p(f"L{l}.W1") + self.p(f"L{l}.b1")) @ self.p(f"L{l}.W2") + self.p(f"L{l}.b2")

    def block(self, h, mask):
        for l in range(len(self.heads)):
            h = self.layer(l, h, mask)
        return h

    def readout(self, h, lengths):
        last = h[torch.arange(h.shape[0], device=h.device), (lengths - 1).clamp(min=0)]
        return last @ self.p("out.W") + self.p("out.b")

    def mask(self, lengths, T):
        return self.attn_mask(lengths, T)

    def forward(self, tokens, lengths, R=None, opts=None, return_states=False):
        B, T, _ = tokens.shape
        if R is None:
            R = self.default_loops(lengths)
        if isinstance(R, int):
            R = torch.full((B,), R, device=tokens.device)
        h = self.embed(tokens)
        mask = self.mask(lengths, T)
        states = []
        for t in range(int(R.max())):
            h = torch.where((t < R)[:, None, None], self.block(h, mask), h)
            if return_states:
                states.append(h)
        logits = self.readout(h, lengths)
        return (logits, torch.stack(states, 1)) if return_states else logits


class StdStudent(nn.Module):
    """E2 Fan model plus a linear head from its hidden state to the scaled written state."""

    def __init__(self, spec, d_teacher, d=128, heads=4, layers=2):
        super().__init__()
        self.base = Baseline(spec, d=d, heads=heads, layers=layers, looped=True)
        self.state_head = nn.Linear(d, d_teacher)

    def default_loops(self, lengths):
        return self.base.default_loops(lengths)

    def forward(self, tokens, lengths, R=None, opts=None, return_states=False):
        if not return_states:
            return self.base(tokens, lengths, R=R, opts=opts)
        logits, H = self.base(tokens, lengths, R=R, opts=opts, return_states=True)
        return logits, self.state_head(H)


# ---------------------------------------------------------------------------------------------------- losses
def loop_mask(R, Rmax, L, T):
    """(B, Rmax, T) bool: loop t (1-based index t+1) is one of the input's R loops, and the token is real."""
    dev = R.device
    loops = torch.arange(Rmax, device=dev)[None, :] < R[:, None]
    toks = torch.arange(T, device=dev)[None, :] < L[:, None]
    return loops[:, :, None] & toks[:, None, :]


def masked_mse(pred, target, m):
    """Mean over valid (input, loop, token) entries and all dimensions."""
    return ((pred - target) ** 2).mean(-1)[m].mean()


def one_step(student, Z, L, chunk=None):
    """The student's loop block applied to every written state S_t / s, t = 0 .. Rmax - 1: (B, Rmax, T, d).
    chunk: most sequences per call (attention memory grows with T^2)."""
    B, Rmax, T, d = Z.shape[0], Z.shape[1] - 1, Z.shape[2], Z.shape[3]
    x = Z[:, :-1].reshape(B * Rmax, T, d)
    mask = student.mask(L, T)  # (B, 1, T, T); row i of x belongs to input i // Rmax
    chunk = chunk or B * Rmax
    out = []
    for i in range(0, B * Rmax, chunk):
        rows = torch.arange(i, min(i + chunk, B * Rmax), device=x.device)
        out.append(student.block(x[rows], mask[rows // Rmax]))
    return torch.cat(out).view(B, Rmax, T, d)


def losses(args, student, teacher, scale, tok, L, y):
    """Total loss and its parts for one batch."""
    S, R = teacher_states(teacher, tok, L)
    Z = (S / scale).to(student_dtype(student))  # scaled targets, (B, Rmax + 1, T, d)
    B, Rmax, T = S.shape[0], S.shape[1] - 1, S.shape[2]
    parts = {}
    if args.sup == "step":
        parts["state"] = masked_mse(one_step(student, Z, L), Z[:, 1:], loop_mask(R, Rmax, L, T))
        final = Z[torch.arange(B, device=tok.device), R]
        parts["ce"] = F.cross_entropy(student.readout(final, L), y)
    else:
        logits, H = student(tok, L, return_states=True)
        parts["ce"] = F.cross_entropy(logits, y)
        if args.sup == "all":
            parts["state"] = masked_mse(H, Z[:, 1:], loop_mask(R, Rmax, L, T))
        elif args.sup == "final":
            idx = torch.arange(B, device=tok.device)
            toks = torch.arange(T, device=tok.device)[None, :] < L[:, None]
            parts["state"] = ((H[idx, R - 1] - Z[idx, R]) ** 2).mean(-1)[toks].mean()
    total = parts["ce"] + args.state_weight * parts.get("state", 0.0)
    return total, parts


def student_dtype(student):
    return next(student.parameters()).dtype


# ---------------------------------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(student, teacher, scale, examples, device, sup, batch_size=50):
    """Accuracy, final-state error (RMS over tokens and dimensions, scaled units; only if the student was trained on
    states) and one-step error from the written states (wsp students)."""
    student.eval()
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["tokens"]))
    correct, fin, step, n = 0, [], [], 0
    is_wsp = isinstance(student, WSPStudent)
    T = max(len(e["tokens"]) for e in examples)
    Rm = n_loops(teacher.cfg["loops"], T)
    hid = teacher.cfg["d_model"] if is_wsp else student.state_head.in_features
    batch_size = max(1, min(batch_size, int(4e8 // (Rm * T * hid))))  # all loop states are kept in memory
    for i in range(0, len(order), batch_size):
        tok, L, y = data.collate([examples[j] for j in order[i:i + batch_size]], device)
        logits, H = student(tok, L, return_states=True)
        correct += int((logits.argmax(-1) == y).sum())
        S, R = teacher_states(teacher, tok, L)
        Z = (S / scale).to(H.dtype)
        B, T = tok.shape[0], tok.shape[1]
        idx = torch.arange(B, device=device)
        toks = torch.arange(T, device=device)[None, :] < L[:, None]
        if sup != "ans":
            fin.append(((H[idx, R - 1] - Z[idx, R]) ** 2).mean(-1)[toks])
        if is_wsp:
            nxt = one_step(student, Z, L, chunk=max(1, int(1e8 // (T * T))))
            step.append(((nxt - Z[:, 1:]) ** 2).mean(-1)[loop_mask(R, Z.shape[1] - 1, L, T)])
        n += B
    student.train()
    rms = lambda v: float(torch.cat(v).mean().sqrt()) if v else None
    return {"acc": correct / n, "state_rms": rms(fin), "step_rms": rms(step)}


# ---------------------------------------------------------------------------------------------------- main
def build(args, teacher, scale, device):
    if args.student == "std":
        return StdStudent(task_spec(args.task), teacher.cfg["d_model"], d=args.d).to(device)
    return WSPStudent(teacher, scale, gain=args.student == "wsp_gain", init=args.init).to(device)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=data.TASKS)
    ap.add_argument("--student", required=True, choices=["std", "wsp", "wsp_gain"])
    ap.add_argument("--sup", required=True, choices=["ans", "final", "all", "step"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=128, help="std student width")
    ap.add_argument("--init", type=float, default=0.5, help="wsp students: weight std = init / sqrt(fan_in)")
    ap.add_argument("--state-weight", type=float, default=1.0)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=None, help="default: 0.01 for std (as E2), 0 for wsp students")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--curriculum", type=float, default=0.5)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--val-size", type=int, default=1000)
    ap.add_argument("--test-per-size", type=int, default=200)
    ap.add_argument("--max-test-size", type=int, default=None)
    ap.add_argument("--stop-after", type=int, default=None, help="testing only: stop after this step")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="results/e6")
    ap.add_argument("--name", default=None)
    args = ap.parse_args(argv)
    if args.sup == "step" and args.student == "std":
        ap.error("step supervision needs a wsp student (the std student does not live in the written state space)")
    if args.wd is None:
        args.wd = 0.01 if args.student == "std" else 0.0
    name = args.name or f"e6_{args.task}_{args.student}_{args.sup}_lr{args.lr:g}_s{args.seed}"
    out = os.path.join(args.out, name)
    os.makedirs(out, exist_ok=True)
    log_path, state_path = os.path.join(out, "log.json"), os.path.join(out, "state.pt")
    if os.path.exists(log_path) and "test" in json.load(open(log_path)):
        print(f"{name}: already finished, skipping", flush=True)
        return

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device(args.device)
    if device.type == "mps":  # no float64 on MPS
        device = torch.device("cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    teacher = LoopedNet.from_name(args.task).to(device)
    for p in teacher.parameters():
        p.requires_grad_(False)
    scale = state_scale(teacher, args.task, device)
    student = build(args, teacher, scale, device)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    check = data.SIZES[args.task]["check"]
    val = data.make_set(args.task, check, -(-args.val_size // len(check)), seed=VAL_SEED + args.seed)
    near = data.make_set(args.task, [NEAR_OOD[args.task]], 200, seed=VAL_SEED + 100 + args.seed)
    log = {"config": vars(args), "device": str(device), "n_params": n_params(student),
           "scale": scale.tolist(), "history": [], "resumed": []}
    start, best, elapsed, skipped = 0, -1.0, 0.0, 0
    if os.path.exists(state_path):
        st = torch.load(state_path, map_location=device, weights_only=False)
        student.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        rng.setstate(st["rng"])
        torch.set_rng_state(st["torch_rng"].cpu())
        start, best, elapsed, log, skipped = st["step"], st["best"], st["elapsed"], st["log"], st.get("skipped", 0)
        log["resumed"].append(start)
        print(f"{name}: resumed at step {start}", flush=True)
    print(f"{name}: {log['n_params']} parameters on {device}", flush=True)

    def sizes_at(step):
        if args.curriculum <= 0:
            return check
        frac = min(1.0, (step + 1) / (args.curriculum * args.steps))
        return check[:max(1, math.ceil(frac * len(check)))]

    t0 = time.time() - elapsed
    run = {"loss": 0.0, "ce": 0.0, "state": 0.0}
    for step in range(start, args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        allowed = sizes_at(step)
        batch = [data.make_example(args.task, rng.choice(allowed), rng) for _ in range(args.batch)]
        tok, L, y = data.collate(batch, device)
        loss, parts = losses(args, student, teacher, scale, tok, L, y)
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            skipped += 1  # count and skip, never step on a non-finite loss
            continue
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(student.parameters(), args.clip)
        if not torch.isfinite(gnorm):
            skipped += 1
            continue
        opt.step()
        run["loss"] = run["loss"] + loss.detach()  # no GPU sync per step
        run["ce"] = run["ce"] + parts["ce"].detach()
        run["state"] = run["state"] + (parts["state"].detach() if "state" in parts else 0.0)
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            row = {"step": step + 1, **{k: float(v) / args.eval_every for k, v in run.items()}, "grad_norm": float(gnorm),
                   "max_train_size": allowed[-1], "skipped_nonfinite": skipped, "time": time.time() - t0}
            run = {k: 0.0 for k in run}
            ev = evaluate(student, teacher, scale, val, device, args.sup)
            row["val_rule"], row["val_state_rms"], row["val_step_rms"] = ev["acc"], ev["state_rms"], ev["step_rms"]
            row["near_rule"] = evaluate(student, teacher, scale, near, device, args.sup)["acc"]
            log["history"].append(row)
            score = row["val_rule"] if allowed[-1] == check[-1] else -1.0
            if score > best:
                best = score
                save(student.state_dict(), os.path.join(out, "best.pt"))
            save({"model": student.state_dict(), "opt": opt.state_dict(), "rng": rng.getstate(),
                  "torch_rng": torch.get_rng_state(), "step": step + 1, "best": best, "skipped": skipped,
                  "elapsed": time.time() - t0, "log": log}, state_path)
            print(json.dumps(row), flush=True)
            json.dump(log, open(log_path, "w"), indent=1)
            if args.stop_after is not None and step + 1 >= args.stop_after:
                return
    save(student.state_dict(), os.path.join(out, "last.pt"))
    if not os.path.exists(os.path.join(out, "best.pt")):  # never reached the full range with a finite score
        save(student.state_dict(), os.path.join(out, "best.pt"))

    sizes = check[::max(1, len(check) // 4)] + [check[-1]] + data.SIZES[args.task]["ood"]
    sizes = sorted(set(n for n in sizes if args.max_test_size is None or n <= args.max_test_size))
    tests = {n: data.make_set(args.task, [n], args.test_per_size, seed=TEST_SEED * 100003 + n) for n in sizes}
    log["test"] = {}
    for ck in ("best", "last"):
        student.load_state_dict(torch.load(os.path.join(out, ck + ".pt"), map_location=device))
        log["test"][ck] = [{"size": n, **evaluate(student, teacher, scale, tests[n], device, args.sup),
                            "majority": majority_rate(tests[n]), "ood": n > check[-1]} for n in sizes]
    log["train_time"] = time.time() - t0
    json.dump(log, open(log_path, "w"), indent=1)
    print("test (best): " + " ".join(f"{r['size']}:{r['acc']:.2f}" for r in log["test"]["best"]), flush=True)


if __name__ == "__main__":
    main()
