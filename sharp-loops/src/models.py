"""Baseline transformers trained from scratch (experiment E2), on the same tokens and answers as the written networks.

Each input token has several fields (e.g. graph: type, from-node, to-node). As in the written networks, every field
has its own embedding table and the token's embedding is their sum. No position encoding is used (graph and chains
inputs are sets; parity uses a causal mask, which carries position implicitly), so nothing in the input
representation is tied to the training lengths. The answer is read from the last position.

Arms:
  looped (Yang et al. 2024)   one block of `layers` pre-LN layers, applied R times with input injection
                              h <- block(h + e); trained with a fixed loop count b and the loss averaged over the
                              last T loops.
  looped (Fan et al. 2024)    the same model, but R depends on the input (R = the written network's loop rule, e.g.
                              R = number of tokens) during training and testing; loss at the final loop.
  nonlooped                   `layers` distinct pre-LN layers applied once (same parameter count as the looped
                              block when `layers` match; deeper variants have more parameters).

Attention keeps a few test-time knobs for experiment E3: a temperature, log-n logit scaling (Scalable-Softmax style,
Nakanishi 2025; logits times max(1, log n_keys / log n_train), so inputs within the training range are unchanged)
and hard attention (uniform over the arg-max keys), applied to every layer or to chosen layers only.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from .looped import load_arrays, n_loops


def task_spec(task):
    """Fields (vocabulary sizes), output size, mask and loop rule, read from the written network's config."""
    cfg, arrays = load_arrays(task)
    fields = [f for f in cfg["fields"] if not (cfg["position_field"] and f == cfg["fields"][-1])]
    return {"task": task, "vocab": [arrays["emb." + f].shape[0] for f in fields], "n_fields": len(fields),
            "n_out": arrays["out.W"].shape[1], "mask": cfg["mask"], "loops": cfg["loops"]}


class AttnOptions:
    """Test-time attention settings (E3). Defaults give ordinary softmax attention."""

    def __init__(self, temperature=1.0, logn=False, hard=False, train_len=None, layers=None):
        self.temperature, self.logn, self.hard, self.train_len = temperature, logn, hard, train_len
        self.layers = layers  # None: every layer; else a set of layer indices

    def applies(self, idx):
        return self.layers is None or idx in self.layers


class Attention(nn.Module):
    def __init__(self, d, heads, idx=0):
        super().__init__()
        self.h, self.dk, self.idx = heads, d // heads, idx
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)

    def forward(self, x, mask, opts, n_keys, stats=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dk).permute(2, 0, 3, 1, 4)
        if opts is not None and not opts.applies(self.idx):
            opts = None
        plain = opts is None or (opts.temperature == 1.0 and not opts.logn and not opts.hard)
        if plain and stats is None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        else:
            s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dk)
            if opts is not None:
                s = s / opts.temperature
                if opts.logn:  # sharpen by log n / log n_train beyond the training length only
                    s = s * (torch.log(n_keys.to(s.dtype)) / math.log(opts.train_len)).clamp_min(1.0)
            s = s + mask
            if opts is not None and opts.hard:
                top = s.max(-1, keepdim=True).values
                a = (s >= top - 1e-6 * top.abs().clamp_min(1.0)).to(s.dtype)
                a = a / a.sum(-1, keepdim=True)
            else:
                a = torch.softmax(s, -1)
            if stats is not None:
                stats.append(a.detach())
            out = a @ v
        return self.proj(out.transpose(1, 2).reshape(B, T, D))


class Layer(nn.Module):
    """Pre-LN transformer layer (GPT-2 style)."""

    def __init__(self, d, heads, mlp_ratio=4, idx=0):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, heads, idx)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(), nn.Linear(mlp_ratio * d, d))

    def forward(self, x, mask, opts, n_keys, stats=None):
        x = x + self.attn(self.ln1(x), mask, opts, n_keys, stats)
        return x + self.mlp(self.ln2(x))


class Baseline(nn.Module):
    """Looped (shared block, input injection) or non-looped transformer over multi-field tokens."""

    def __init__(self, spec, d=128, heads=4, layers=2, looped=True):
        super().__init__()
        self.spec, self.looped = spec, looped
        self.emb = nn.ModuleList(nn.Embedding(v, d) for v in spec["vocab"])
        self.layers = nn.ModuleList(Layer(d, heads, idx=i) for i in range(layers))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, spec["n_out"])
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def default_loops(self, lengths):
        """Per-input loop count from the written network's rule (R = n tokens, or n - 1 for parity)."""
        return torch.tensor([n_loops(self.spec["loops"], int(n)) for n in lengths], device=lengths.device)

    def mask(self, lengths, T, dtype):
        dev = lengths.device
        bad = (torch.arange(T, device=dev)[None, :] >= lengths[:, None])[:, None, None, :]
        if self.spec["mask"] == "causal":
            bad = bad | torch.ones(T, T, dtype=torch.bool, device=dev).triu(1)
        else:
            bad = bad.expand(-1, 1, T, T)
        return torch.zeros(bad.shape, dtype=dtype, device=dev).masked_fill(bad, float("-inf"))

    def readout(self, h, lengths):
        last = h[torch.arange(h.shape[0], device=h.device), lengths - 1]
        return self.head(self.ln_f(last))

    def forward(self, tokens, lengths, R=None, readout_loops=None, opts=None, stats=None, return_states=False):
        """tokens (B, T, F) long, lengths (B,) long.
        Looped: R is an int (same for every input) or a (B,) tensor (per input; frozen after its R loops).
        readout_loops: list of loop indices t (1-based, all <= min R) at which to also return logits.
        Returns logits (B, V) at each input's final loop, and the list of extra logits if readout_loops is given.
        return_states (looped only): also return the hidden state of every token after each loop, (B, max R, T, d)."""
        tokens = tokens[..., :self.spec["n_fields"]]
        B, T, _ = tokens.shape
        e = sum(emb(tokens[..., f]) for f, emb in enumerate(self.emb))
        mask = self.mask(lengths, T, e.dtype)
        # number of keys each query row sees (for log-n scaling), shaped to broadcast over (B, heads, T, T):
        # all real tokens (full mask) or the row's prefix (causal)
        if self.spec["mask"] == "causal":
            q = torch.arange(T, device=lengths.device)
            n_keys = torch.minimum(q[None, :] + 1, lengths[:, None]).clamp(min=2)[:, None, :, None]
        else:
            n_keys = lengths.clamp(min=2)[:, None, None, None]
        if not self.looped:
            h = e
            for layer in self.layers:
                h = layer(h, mask, opts, n_keys, stats)
            return self.readout(h, lengths)
        if R is None:
            R = self.default_loops(lengths)
        if isinstance(R, int):
            R = torch.full((B,), R, device=tokens.device)
        h, extra, states = torch.zeros_like(e), [], []
        want = set(readout_loops or [])
        for t in range(1, int(R.max()) + 1):
            x = h + e
            for layer in self.layers:
                x = layer(x, mask, opts, n_keys, stats)
            h = torch.where((t <= R)[:, None, None], x, h)
            if t in want:
                extra.append(self.readout(h, lengths))
            if return_states:
                states.append(h)
        logits = self.readout(h, lengths)
        if return_states:
            return logits, torch.stack(states, 1)
        return (logits, extra) if readout_loops is not None else logits


def n_params(model):
    return sum(p.numel() for p in model.parameters())
