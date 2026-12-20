"""Seeded inputs, answers and batches for parity, chains and graph search.

The generators follow LoopedWSP's run.random_input (same distributions) but take an explicit random.Random, so every
split is reproducible. Prompt encoding and the reference answers reuse the upstream functions (run.prompt, run.truth).
"""
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party"))
import loopedwsp_run as wsp  # noqa: E402

TASKS = ("parity", "chains", "graph")

# Input sizes. "check" is the range we treat as the training/checking range; "ood" are the longer test sizes.
# parity: number of bits; chains: number of hops; graph: number of nodes (ids come from 0..63, so at most 64).
SIZES = {
    "parity": {"check": list(range(2, 21)), "ood": [32, 64, 128, 256, 512]},
    "chains": {"check": list(range(1, 9)), "ood": [12, 16, 24, 32, 48, 60]},
    "graph": {"check": list(range(3, 13)), "ood": [16, 24, 32, 40, 48]},
}

_IO = {}


def io(task):
    """The task's io block from its config (vocabulary ids for BOS, queries, 'unreachable', ...)."""
    if task not in _IO:
        _IO[task] = json.load(open(os.path.join(wsp.NETS, task + ".json")))["io"]
    return _IO[task]


def random_text(task, n, rng):
    """One random input string of size n (same distribution as run.random_input, but seeded)."""
    if task == "parity":
        return "".join(rng.choice("01") for _ in range(n))
    ids = rng.sample(range(64), 64)
    if task == "chains":
        x, st = rng.randint(0, 99), [f"x{ids[0]} = "]
        st[0] += str(x)
        for i in range(1, n + 1):
            d = rng.choice((1, -1)) * rng.randint(1, 9)
            d = d if 0 <= x + d <= 99 else -d
            x += d
            st.append(f"x{ids[i]} = x{ids[i - 1]} {'+-'[d < 0]} {abs(d)}")
        rng.shuffle(st)
        return "; ".join(st) + f"; ? x{ids[n]}"
    if task == "graph":
        edges = set()
        while len(edges) < min(round(1.5 * n), n * (n - 1)):
            edges.add(tuple(rng.sample(ids[:n], 2)))
        # sorted() before the shuffle makes the edge order depend only on rng (set order is not part of the seed)
        edges = sorted(edges)
        rng.shuffle(edges)
        return " ".join(f"{u}>{v}" for u, v in edges) + " ? %d %d" % tuple(rng.sample(ids[:n], 2))
    raise ValueError(task)


def answer_id(task, answer):
    """Output id the network should produce for a truth string ('0', '57', 'unreachable', ...)."""
    if answer == "unreachable":
        return io(task)["unreachable"]
    return int(answer)


def make_example(task, n, rng):
    text = random_text(task, n, rng)
    toks = wsp.prompt(task, io(task), text)
    ans = wsp.truth(task, toks, io(task))
    return {"text": text, "tokens": toks, "answer": ans, "target": answer_id(task, ans), "size": n}


def make_set(task, sizes, per_size, seed):
    """A fixed list of examples: per_size inputs at each size, from one seed."""
    rng = random.Random(seed)
    return [make_example(task, n, rng) for n in sizes for _ in range(per_size)]


def collate(examples, device="cpu"):
    """Right-padded token tensor (B, T, F), lengths (B,), targets (B,)."""
    T = max(len(e["tokens"]) for e in examples)
    F = len(examples[0]["tokens"][0])
    tok = torch.zeros(len(examples), T, F, dtype=torch.long)
    for i, e in enumerate(examples):
        tok[i, :len(e["tokens"])] = torch.tensor(e["tokens"], dtype=torch.long)
    lengths = torch.tensor([len(e["tokens"]) for e in examples], dtype=torch.long)
    target = torch.tensor([e["target"] for e in examples], dtype=torch.long)
    return tok.to(device), lengths.to(device), target.to(device)


def route_length(example):
    """Shortest-path length of a graph example (None if unreachable)."""
    return None if example["answer"] == "unreachable" else int(example["answer"])
