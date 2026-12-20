"""E5 probe of the E4 runs: what did training do to the written network's computation?

For every E4 run of one task, on the same inputs (largest training size and two longer sizes), compare the trained
network with the written one:
  acc          accuracy (argmax of the readout; the readout scale does not change it)
  attention    sharpness (mean largest weight, entropy / log #keys) per layer, as in src/e5.py
  state drift  last-token residual state after every loop, trained vs written: per dimension
               ||s_trained - s_written|| / ||s_written|| (absolute RMS where the written dimension is always 0),
               summarised over all dimensions and over the dimensions the readout uses ("kept": drift < 0.1)
  margin       where the answer's logit gap moved, split exactly into two parts: gap(trained) = gap(written,
               scaled by the run's readout scale r) + d_state + d_readout, with d_state = (s_trained - s_written) W_trained
               and d_readout = s_written (W_trained - r W_written) + bias change, both taken between the target and the
               trained network's strongest other answer. "flips_state" / "flips_readout": the share of inputs whose
               gap the state part / the readout part alone would push below 0, or make non-finite (a state that
               overflowed counts as flipped). The split is order dependent (the interaction term goes to the state
               part); "*_rev" gives the other order: d_state = (s_trained - s_written) r W_written,
               d_readout = s_trained (W_trained - r W_written) + bias change. "nonfinite": share of inputs whose
               trained final state is not finite. "lost": share whose trained gap is < 0 or not finite.
The written network's own sharpness is stored once as "written".

    python -m src.e5_probe --task chains --runs results/e4 --name e5p_chains --out results/e5
"""
import argparse
import glob
import json
import os
import time

import torch

from . import data, looped
from .e5 import Sharpness
from .train import TEST_SEED, pick_device


def run_net(net, exs, device, causal, batch=50):
    sh, correct, states, ys = Sharpness(None, causal), 0, [], []
    for i in range(0, len(exs), batch):
        tok, L, y = data.collate(exs[i:i + batch], device)
        sh.L = L
        logits, S = net(tok, L, stats=sh, return_states=True)
        correct += int((logits.argmax(-1) == y).sum())
        states.append(S)
        ys.append(y)
    return correct / len(exs), sh.summary(), states, ys


def margin_split(net, written, S_run, S_ref, ys, r):
    """Per-input logit-gap change split into the state part and the readout part (see the module docstring)."""
    W_r, b_r, W_w, b_w = net.p("out.W"), net.p("out.b"), written.p("out.W"), written.p("out.b")
    d_state, d_read, gap_w, ds_rev, dr_rev, bad = [], [], [], [], [], []
    for Sr, Sw, y in zip(S_run, S_ref, ys):
        sr, sw = Sr[:, -1], Sw[:, -1]                        # final state (inputs are frozen after their R loops)
        run = sr @ W_r + b_r
        other = run.clone()
        other[torch.arange(len(y)), y] = float("-inf")
        c = other.argmax(-1)
        idx = torch.arange(len(y))
        pick = lambda M: M[idx, y] - M[idx, c]
        gap_w.append(pick(r * (sw @ W_w + b_w)))
        d_state.append(pick((sr - sw) @ W_r))
        d_read.append(pick(sw @ (W_r - r * W_w) + (b_r - r * b_w)))
        ds_rev.append(pick((sr - sw) @ (r * W_w)))
        dr_rev.append(pick(sr @ (W_r - r * W_w) + (b_r - r * b_w)))
        bad.append(~torch.isfinite(sr).all(-1))
    g, ds, dr = torch.cat(gap_w), torch.cat(d_state), torch.cat(d_read)
    dsr, drr, bad = torch.cat(ds_rev), torch.cat(dr_rev), torch.cat(bad)
    flip = lambda x: float((~(x >= 0)).double().mean())  # below 0, or NaN / inf
    return {"gap_written_median": float(g.median()),
            "d_state_rel_median": float((ds.abs() / g.abs().clamp_min(1e-300)).median()),
            "d_readout_rel_median": float((dr.abs() / g.abs().clamp_min(1e-300)).median()),
            "flips_state": flip(g + ds), "flips_readout": flip(g + dr),
            "flips_state_rev": flip(g + dsr), "flips_readout_rev": flip(g + drr),
            "nonfinite": float(bad.double().mean()), "lost": flip(g + ds + dr)}


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--runs", default="results/e4")
    ap.add_argument("--prefix", default="e4_", help="run directories are <runs>/<prefix><task>_*")
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="results/e5")
    ap.add_argument("--per-size", type=int, default=50)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    out = os.path.join(args.out, args.name)
    os.makedirs(out, exist_ok=True)
    device = pick_device(args.device)
    if device.type == "mps":
        device = torch.device("cpu")  # float64
    task = args.task
    check, ood = data.SIZES[task]["check"], data.SIZES[task]["ood"]
    sizes = [check[-1]] + ood[:2]
    tests = {n: data.make_set(task, [n], args.per_size, seed=TEST_SEED * 100003 + n + 11) for n in sizes}
    written = looped.LoopedNet.from_name(task).to(device)
    causal = written.cfg["mask"] == "causal"
    read_dims = (written.p("out.W").abs().sum(1) > 0).nonzero().flatten()
    ref = {n: run_net(written, tests[n], device, causal) for n in sizes}
    res = {"task": task, "sizes": sizes, "read_dims": read_dims.tolist(),
           "written": {n: {"acc": ref[n][0], "attention": ref[n][1]} for n in sizes}, "runs": {}}
    t0 = time.time()
    dirs = sorted(d for d in glob.glob(os.path.join(args.runs, f"{args.prefix}{task}_*")) if os.path.exists(d + "/last.pt"))
    for d in dirs:
        net = looped.LoopedNet.from_name(task)
        sd = torch.load(d + "/last.pt", map_location="cpu")
        net.load_state_dict(sd)
        net.to(device)
        if not all(torch.isfinite(p).all() for p in net.parameters()):
            res["runs"][os.path.basename(d)] = {"nonfinite": True}
            continue
        entry = {}
        r = json.load(open(d + "/log.json"))["config"].get("readout_scale", 1.0)
        for n in sizes:
            acc, att, S, ys = run_net(net, tests[n], device, causal)
            num = sum(((a - b) ** 2).sum((0, 1)) for a, b in zip(S, ref[n][2]))      # per dimension
            den = sum((b ** 2).sum((0, 1)) for b in ref[n][2])
            cnt = sum(b.shape[0] * b.shape[1] for b in ref[n][2])
            rel = torch.where(den > 0, (num / den.clamp_min(1e-300)).sqrt(), (num / cnt).sqrt())
            rel = torch.nan_to_num(rel, nan=float("inf"))
            entry[n] = {"acc": acc, "attention": att,
                        "drift_median": float(rel.median()), "drift_max": float(rel.max()),
                        "drift_read_dims": float(rel[read_dims].median()) if len(read_dims) else None,
                        "drift_per_dim": rel.tolist(),
                        "frac_dims_kept": float((rel < 0.1).float().mean()),
                        "margin": margin_split(net, written, S, ref[n][2], ys, r)}
        res["runs"][os.path.basename(d)] = entry
    res["test"] = True  # marks the run finished for scripts/e2_grid.py
    res["time"] = time.time() - t0
    json.dump(res, open(os.path.join(out, "log.json"), "w"))
    print(args.name, len(res["runs"]), "runs", f"{res['time']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
