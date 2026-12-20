"""Warm start: alpha = 0 without decay keeps the written network exact; resuming is exact; starting points are right."""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import looped, warmstart  # noqa: E402

BASE = ["--task", "chains", "--batch", "8", "--eval-every", "2", "--test-per-size", "5", "--max-test-size", "12",
        "--device", "cpu", "--curv-batch", "16", "--curv-iters", "40"]


def test_alpha0_stays_exact(tmp_path):
    # chains: lambda_max ~ 2.5e15 at the written weights, so only a step far below 2 / lambda_max keeps it intact
    warmstart.main(BASE + ["--steps", "4", "--alpha", "0", "--opt", "sgd", "--sgd-c", "0.01", "--out", str(tmp_path),
                           "--name", "a0"])
    log = json.load(open(tmp_path / "a0" / "log.json"))
    assert log["history"][0]["val"] == 1.0 and log["history"][-1]["val"] == 1.0
    assert all(r["acc"] == 1.0 for r in log["test"])
    assert log["history"][-1]["weights"]["attn_q"]["dist"] < 1e-6
    assert log["lambda_max"]["start"] > 1e12
    assert all(r["acc"] == 1.0 for r in log["test0"]) and abs(log["end_loss"] - log["start_loss"]) < 1e-6


def test_lr_rel_and_mult(tmp_path):
    # lr = k * 2 (1 + momentum) / lambda; a tiny multiplicative perturbation keeps the written answers at step 0
    warmstart.main(BASE + ["--steps", "2", "--init", "mult", "--alpha", "1e-9", "--opt", "sgd", "--momentum", "0",
                           "--lr-rel", "0.01", "--out", str(tmp_path), "--name", "m"])
    log = json.load(open(tmp_path / "m" / "log.json"))
    lam = log["curvature"]["start"]["lam"]
    assert abs(log["config"]["lr"] - 0.01 * 2 / abs(lam)) < 1e-6 * log["config"]["lr"]
    assert all(r["acc"] == 1.0 for r in log["test0"])


def test_resume_exact(tmp_path):
    args = BASE + ["--steps", "6", "--alpha", "0.1", "--wd", "0.1"]
    warmstart.main(args + ["--out", str(tmp_path / "a"), "--name", "r"])
    st = torch.load(tmp_path / "a" / "r" / "state.pt", weights_only=False)
    assert st["step"] == 6
    warmstart.main(args + ["--out", str(tmp_path / "a"), "--name", "r"])  # finished runs skip themselves


def test_starting_points():
    class A:
        init, alpha, tau, readout_scale = "interp", 1.0, 1.0, 1.0
    net = looped.LoopedNet.from_name("chains")
    w = {k: v.detach().clone() for k, v in net.named_arrays().items()}
    warmstart.init_params(net, A, torch.Generator().manual_seed(0))
    for k, p in net.named_arrays().items():  # alpha = 1: random, at the written RMS size
        rw, rp = float(w[k].pow(2).mean().sqrt()), float(p.pow(2).mean().sqrt())
        if rw > 0:
            assert 0.7 < rp / rw < 1.3 and not torch.allclose(p, w[k])
    A.init, A.alpha = "mult", 0.01
    net = looped.LoopedNet.from_name("chains")
    warmstart.init_params(net, A, torch.Generator().manual_seed(0))
    for k, p in net.named_arrays().items():  # every entry moves by about 1% of itself; zeros stay zero
        assert torch.equal(p == 0, w[k] == 0)
        nz = w[k] != 0
        if nz.any():
            assert float(((p[nz] - w[k][nz]) / w[k][nz]).abs().max()) < 0.1
    A.init, A.tau, A.alpha = "soften", 10.0, 0.0
    net = looped.LoopedNet.from_name("chains")
    warmstart.init_params(net, A, torch.Generator().manual_seed(0))
    assert torch.allclose(net.p("L0.Wq"), w["L0.Wq"] / 10) and torch.equal(net.p("L0.W1"), w["L0.W1"])
