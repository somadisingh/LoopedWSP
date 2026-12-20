"""Baseline models: padding does not change answers, per-input loop counts work, test-time options are consistent."""
import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data  # noqa: E402
from src.models import AttnOptions, Baseline, n_params, task_spec  # noqa: E402

torch.manual_seed(0)


def model(task, looped=True, layers=2):
    m = Baseline(task_spec(task), d=32, heads=4, layers=layers, looped=looped).double()
    for p in m.parameters():  # larger weights than the 0.02 init, so differences would show
        torch.nn.init.normal_(p, std=0.3)
    return m.eval()


@pytest.mark.parametrize("task", data.TASKS)
@pytest.mark.parametrize("looped", [True, False])
def test_padding_invariance(task, looped):
    exs = data.make_set(task, [3, 5, 8], 3, seed=1)
    m = model(task, looped)
    with torch.no_grad():
        tok, L, _ = data.collate(exs)
        batched = m(tok, L)
        alone = torch.cat([m(*data.collate([e])[:2]) for e in exs])
    assert torch.allclose(batched, alone, atol=1e-9)


def test_per_input_loops_and_truncated_readout():
    exs = data.make_set("graph", [4, 9], 2, seed=2)
    m = model("graph")
    tok, L, _ = data.collate(exs)
    with torch.no_grad():
        R = m.default_loops(L)
        mixed = m(tok, L, R=R)
        for i in range(len(exs)):  # each input alone with its own loop count
            single = m(tok[i:i + 1], L[i:i + 1], R=int(R[i]))
            assert torch.allclose(mixed[i], single[0], atol=1e-9)
        last, extra = m(tok, L, R=6, readout_loops=[4, 5, 6])
        assert torch.allclose(extra[-1], last) and torch.allclose(extra[0], m(tok, L, R=4))


def test_attention_options():
    exs = data.make_set("chains", [4], 4, seed=3)  # every input has 6 tokens
    m = model("chains")
    tok, L, _ = data.collate(exs)
    with torch.no_grad():
        plain = m(tok, L)
        # log-n scaling is the identity when n equals the training length, and temperature changes the output
        assert torch.allclose(m(tok, L, opts=AttnOptions(logn=True, train_len=6)), plain, atol=1e-9)
        assert not torch.allclose(m(tok, L, opts=AttnOptions(temperature=2.0)), plain, atol=1e-6)
        stats = []
        m(tok, L, R=2, stats=stats)  # 2 loops x 2 layers
        assert len(stats) == 4 and torch.allclose(stats[0].sum(-1), torch.ones_like(stats[0].sum(-1)))
        hard = []
        m(tok, L, R=1, opts=AttnOptions(hard=True), stats=hard)
        a = hard[0]
        assert torch.allclose(a.sum(-1), torch.ones_like(a.sum(-1)))
        nz = a[a > 0]
        k = (a > 0).sum(-1, keepdim=True).expand_as(a)[a > 0]
        assert torch.allclose(nz, 1.0 / k.to(nz.dtype))  # uniform over the arg-max keys


def test_manual_path_matches_fused():
    exs = data.make_set("parity", [6], 4, seed=4)
    m = model("parity")
    tok, L, _ = data.collate(exs)
    with torch.no_grad():
        assert torch.allclose(m(tok, L), m(tok, L, stats=[]), atol=1e-9)


def test_param_counts_match():
    spec = task_spec("graph")
    assert n_params(Baseline(spec, layers=2, looped=True)) == n_params(Baseline(spec, layers=2, looped=False))


def test_gradients():
    exs = data.make_set("parity", [5, 9], 4, seed=5)
    m = model("parity").train()
    tok, L, y = data.collate(exs)
    torch.nn.functional.cross_entropy(m(tok, L), y).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())
