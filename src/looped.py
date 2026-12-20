"""PyTorch version of the LoopedWSP generic looped transformer (batched, differentiable, float64 by default).

It computes the same function as third_party/loopedwsp_run.py for networks whose answer is one token read from the
last position (parity, chains, graph):

    h   = sum over fields f of E_f[token_f]            (plus a position table when the config has one)
    repeat R times, for each layer of the ONE shared block:
        h += concat_heads(softmax(q k^T / sqrt(d_k) + mask) v) W_o
        h += relu(h W1 + b1) W2 + b2
    logits = h[last] W_out + b_out

Batches mix inputs of different lengths: shorter rows are padded on the right, padded keys are masked out, and each
input gets its own loop count R (its hidden state is frozen once its R loops are done), so every input is computed
exactly as it would be alone.
"""
import json
import math
import os

import numpy as np
import torch
from torch import nn

WEIGHTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "weights")


def load_arrays(name, weights_dir=WEIGHTS):
    """Config dict and dense float64 numpy arrays (keys like 'emb.tok', 'L0.Wq', 'out.W') of a LoopedWSP network."""
    cfg = json.load(open(os.path.join(weights_dir, name + ".json")))
    z = np.load(os.path.join(weights_dir, name + ".npz"))
    arrays = {}
    for key in sorted({k.rsplit(".", 1)[0] for k in z.files}):
        shape = tuple(int(s) for s in z[key + ".shape"])
        a = np.zeros(math.prod(shape))
        a[z[key + ".idx"].astype(np.int64)] = z[key + ".val"]
        arrays[key] = a.reshape(shape)
    return cfg, arrays


def n_loops(rule, n_tokens):
    """Loop count R from the config rule (same formula as the numpy runner, for a single forward call)."""
    n = n_tokens
    return rule["const"] + rule["lin"] * -(-n // rule["div"]) + rule["log2"] * math.ceil(math.log2(max(n, 2)))


class LoopedNet(nn.Module):
    """A LoopedWSP network as a torch module. Parameter names are the npz keys with '.' replaced by '_'."""

    def __init__(self, cfg, arrays, dtype=torch.float64):
        super().__init__()
        if cfg["readout"] != "last" or cfg["max_new"] != 1:
            raise ValueError("only single-answer, last-position networks are supported")
        self.cfg = cfg
        self.fields = list(cfg["fields"])  # with a position field, the last field is the position
        self.heads = [list(map(tuple, hs)) for hs in cfg["layers"]]
        self.keys = list(arrays)
        self.params = nn.ParameterDict(
            {k.replace(".", "_"): nn.Parameter(torch.tensor(v, dtype=dtype)) for k, v in arrays.items()})

    @classmethod
    def from_name(cls, name, dtype=torch.float64, weights_dir=WEIGHTS):
        cfg, arrays = load_arrays(name, weights_dir)
        return cls(cfg, arrays, dtype)

    def p(self, key):
        return self.params[key.replace(".", "_")]

    def named_arrays(self):
        """Current parameters as {npz key: tensor}."""
        return {k: self.p(k) for k in self.keys}

    # ------------------------------------------------------------------------------------------------- forward pass
    def embed(self, tokens):
        B, T, _ = tokens.shape
        if self.cfg["position_field"]:
            pos = torch.arange(T, device=tokens.device).expand(B, T)
            tokens = torch.cat([tokens, pos[..., None]], dim=-1)
        h = 0
        for f, field in enumerate(self.fields):
            h = h + self.p("emb." + field)[tokens[..., f]]
        return h

    def attn_mask(self, lengths, T):
        """Additive mask (B, 1, T, T): -inf on padded keys, and on later keys under the causal mask."""
        dev = lengths.device
        key_pad = torch.arange(T, device=dev)[None, :] >= lengths[:, None]          # (B, T)
        bad = key_pad[:, None, None, :].expand(-1, 1, T, T)
        if self.cfg["mask"] == "causal":
            bad = bad | torch.ones(T, T, dtype=torch.bool, device=dev).triu(1)
        elif self.cfg["mask"] != "none":
            raise ValueError("mask " + self.cfg["mask"] + " not supported")
        dtype = next(self.parameters()).dtype
        return torch.zeros(bad.shape, dtype=dtype, device=dev).masked_fill(bad, float("-inf"))

    def layer(self, l, h, mask, stats=None, query_ok=None):
        heads = self.heads[l]
        if heads:
            Q, K, V = h @ self.p(f"L{l}.Wq"), h @ self.p(f"L{l}.Wk"), h @ self.p(f"L{l}.Wv")
            outs, q0, v0 = [], 0, 0
            for i, (dk, dv) in enumerate(heads):
                s = Q[..., q0:q0 + dk] @ K[..., q0:q0 + dk].transpose(-1, -2) / math.sqrt(dk) + mask[:, 0]
                a = torch.softmax(s, dim=-1)
                if stats is not None:
                    stats.add(l, i, a, query_ok)
                outs.append(a @ V[..., v0:v0 + dv])
                q0, v0 = q0 + dk, v0 + dv
            h = h + torch.cat(outs, dim=-1) @ self.p(f"L{l}.Wo")
        return h + torch.relu(h @ self.p(f"L{l}.W1") + self.p(f"L{l}.b1")) @ self.p(f"L{l}.W2") + self.p(f"L{l}.b2")

    def forward(self, tokens, lengths, R=None, stats=None, return_states=False):
        """tokens (B, T, F) long, lengths (B,) long, R (B,) long or None (config rule). Returns logits (B, V)."""
        B, T, _ = tokens.shape
        if R is None:
            R = torch.tensor([n_loops(self.cfg["loops"], int(n)) for n in lengths], device=tokens.device)
        h = self.embed(tokens)
        mask = self.attn_mask(lengths, T)
        query_ok = torch.arange(T, device=tokens.device)[None, :] < lengths[:, None]
        last = (lengths - 1).clamp(min=0)
        states = []
        for t in range(int(R.max())):
            active = (t < R)
            if stats is not None:
                stats.loop = t
            h_new = h
            for l in range(len(self.heads)):
                h_new = self.layer(l, h_new, mask, stats, query_ok & active[:, None])
            h = torch.where(active[:, None, None], h_new, h)
            if return_states:
                states.append(h[torch.arange(B), last])
        logits = h[torch.arange(B), last] @ self.p("out.W") + self.p("out.b")
        return (logits, torch.stack(states, 1)) if return_states else logits


class AttnStats:
    """Running means of attention sharpness per (layer, head) over real query rows of active inputs:
    the largest attention weight in the row, and the row's entropy (nats)."""

    def __init__(self):
        self.sums, self.loop = {}, 0

    def add(self, l, i, a, ok):
        with torch.no_grad():
            m = ok.to(a.dtype)
            amax = a.max(-1).values
            ent = -(a * torch.log(a.clamp_min(1e-300))).sum(-1)
            s = self.sums.setdefault((l, i), [0.0, 0.0, 0.0])
            s[0] += float((amax * m).sum())
            s[1] += float((ent * m).sum())
            s[2] += float(m.sum())

    def summary(self):
        return {f"L{l}h{i}": {"max_weight": s[0] / max(s[2], 1), "entropy": s[1] / max(s[2], 1)}
                for (l, i), s in sorted(self.sums.items())}
