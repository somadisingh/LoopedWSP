"""Accuracy and attention-sharpness measurements on fixed input sets."""
import functools
from collections import Counter

import torch

from . import data
from .looped import AttnStats


@torch.no_grad()
def evaluate(net, examples, batch_size=100, stats=False):
    """Accuracy on a list of examples (any mix of sizes). With stats=True also mean max-attention and entropy."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["tokens"]))  # less padding
    correct, preds = 0, [None] * len(examples)
    st = AttnStats() if stats else None
    for i in range(0, len(order), batch_size):
        idx = order[i:i + batch_size]
        tok, L, y = data.collate([examples[j] for j in idx])
        p = net(tok, L, stats=st).argmax(-1)
        correct += int((p == y).sum())
        for j, pj in zip(idx, p.tolist()):
            preds[j] = pj
    out = {"acc": correct / len(examples), "n": len(examples), "preds": preds}
    if stats:
        out["attn"] = st.summary()
    return out


def majority_rate(examples):
    """Accuracy of always giving the most common answer OF THIS SET. Biased upward on small sets (an in-sample
    oracle: parity 0.55 on 200 inputs where chance is 0.50); kept for old logs. Use fixed_majority."""
    return Counter(e["target"] for e in examples).most_common(1)[0][1] / len(examples)


_MODE = {}


@functools.lru_cache(maxsize=None)
def trivial_rate(task, n, k=4000):
    """Expected accuracy of the fixed trivial predictor at size n: 0.5 for parity (exact), otherwise the share of the
    most common answer in a large independent sample. The baseline line of the figures."""
    if task == "parity":
        return 0.5
    from . import data
    big = data.make_set(task, [n], k, seed=7_000_000 + 1009 * n)
    return Counter(e["target"] for e in big).most_common(1)[0][1] / k


def fixed_majority(task, n, examples, k=4000):
    """Accuracy on `examples` of always giving the answer that is most common at size n in a large independent
    sample (k inputs, its own seed): a fixed trivial predictor, not fitted to the test set."""
    if (task, n) not in _MODE:
        from . import data
        big = data.make_set(task, [n], k, seed=7_000_000 + 1009 * n)
        _MODE[task, n] = Counter(e["target"] for e in big).most_common(1)[0][0]
    return sum(e["target"] == _MODE[task, n] for e in examples) / len(examples)
