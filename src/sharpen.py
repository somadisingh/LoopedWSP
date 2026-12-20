"""Softening the written networks without training (experiment E1).

Every operation divides a group of parameters by tau >= 1 and leaves the rest unchanged.

- attn:      every attention query matrix Wq. This is exactly attention at temperature tau (logits / tau).
- attn_L<l>: the same for one layer only, to find which layer's attention is fragile.
- mlp:       every MLP parameter (W1, b1, W2, b2), shrunk towards 0 like weight decay would.
- emb:       the embedding tables (the residual stream starts smaller).
- all:       every parameter (uniform shrinkage towards 0, the direction weight decay pulls).
- readout:   out.W and out.b. The answer is an argmax, so this must change nothing (a negative control).
"""
import re

import torch


def groups(net):
    """Component name -> list of npz keys."""
    keys = net.keys
    g = {
        "attn": [k for k in keys if k.endswith(".Wq")],
        "mlp": [k for k in keys if re.search(r"\.(W1|b1|W2|b2)$", k)],
        "emb": [k for k in keys if k.startswith("emb.")],
        "all": list(keys),
        "readout": [k for k in keys if k.startswith("out.")],
    }
    attn_layers = sorted({k.split(".")[0] for k in g["attn"]})
    if len(attn_layers) > 1:
        for L in attn_layers:
            g["attn_" + L] = [L + ".Wq"]
    return g


@torch.no_grad()
def soften(net, component, tau):
    """Divide the component's parameters by tau, in place. Returns the original values for restore()."""
    saved = {}
    for k in groups(net)[component]:
        p = net.p(k)
        saved[k] = p.detach().clone()
        p.div_(tau)
    return saved


@torch.no_grad()
def restore(net, saved):
    for k, v in saved.items():
        net.p(k).copy_(v)
