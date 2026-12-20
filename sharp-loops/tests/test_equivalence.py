"""E0 check: the PyTorch runner computes the same function as the upstream numpy runner.

For each task, 500 seeded inputs over a spread of sizes (inside and beyond the check range). We compare
(a) the predicted answer, (b) the logits (relative error), and (c) the predicted answer against the true answer.
Set SHARP_N to use fewer inputs for a quick run.
"""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data, looped  # noqa: E402
from src.data import wsp  # noqa: E402

N = int(os.environ.get("SHARP_N", 500))
SIZES = {"parity": [2, 5, 10, 20, 40, 64], "chains": [1, 3, 6, 8, 16, 32], "graph": [3, 6, 9, 12, 24, 32]}


def numpy_logits(net, toks):
    """Last-position logits from the upstream runner, following run.generate up to its first argmax."""
    c = net["cfg"]
    R = wsp.loops(c["loops"], len(toks), len(toks))
    if c["mask"] == "causal":
        caches = [[wsp.Cache() for _ in net["layers"]] for _ in range(R)]
        for i, tk in enumerate(toks):
            lg = wsp.forward(net, [tk], i, R, caches)
    else:
        lg = wsp.forward(net, toks, 0, R)
    return lg[-1]


@pytest.mark.parametrize("task", data.TASKS)
def test_torch_matches_numpy(task):
    per = -(-N // len(SIZES[task]))  # at least N inputs in total
    exs = data.make_set(task, SIZES[task], per, seed=1234)
    np_net = wsp.load(task)
    t_net = looped.LoopedNet.from_name(task)
    ref = np.stack([numpy_logits(np_net, e["tokens"]) for e in exs])
    # the upstream end-to-end path (generate + answer) must agree with our use of it
    for e in exs[:: max(1, len(exs) // 25)]:
        assert wsp.answer(task, np_net["cfg"]["io"], wsp.generate(np_net, e["tokens"])) == e["answer"]
    preds = []
    with torch.no_grad():
        for i in range(0, len(exs), 64):
            tok, L, _ = data.collate(exs[i:i + 64])
            preds.append(t_net(tok, L).numpy())
    out = np.concatenate(preds)
    target = np.array([e["target"] for e in exs])
    assert (ref.argmax(-1) == target).all(), "numpy runner is wrong on some input"
    assert (out.argmax(-1) == ref.argmax(-1)).all(), "torch and numpy disagree on the answer"
    scale = np.abs(ref).max(-1, keepdims=True)
    rel = np.abs(out - ref).max(-1, keepdims=True) / scale
    print(f"{task}: {len(exs)} inputs, max relative logit error {rel.max():.2e}")
    assert rel.max() < 1e-6


@pytest.mark.parametrize("task", data.TASKS)
def test_padding_and_mixed_lengths(task):
    """A batch of mixed sizes gives the same logits as running each input alone."""
    exs = data.make_set(task, SIZES[task][:4], 4, seed=7)
    net = looped.LoopedNet.from_name(task)
    with torch.no_grad():
        tok, L, _ = data.collate(exs)
        batched = net(tok, L)
        alone = torch.cat([net(*data.collate([e])[:2]) for e in exs])
    assert torch.allclose(batched, alone, rtol=1e-9, atol=1e-9 * float(alone.abs().max()))


def test_gradients_flow():
    """The module is differentiable end to end (needed for the warm-start experiments)."""
    net = looped.LoopedNet.from_name("chains")
    tok, L, y = data.collate(data.make_set("chains", [3], 4, seed=0))
    loss = torch.nn.functional.cross_entropy(net(tok, L), y)
    loss.backward()
    assert all(p.grad is not None for p in net.parameters())
