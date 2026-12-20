"""Generators are reproducible, and their answers agree with independent solvers written from the input text."""
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import data  # noqa: E402


@pytest.mark.parametrize("task", data.TASKS)
def test_seeded(task):
    a = data.make_set(task, [4, 8], 5, seed=3)
    b = data.make_set(task, [4, 8], 5, seed=3)
    c = data.make_set(task, [4, 8], 5, seed=4)
    assert [e["text"] for e in a] == [e["text"] for e in b]
    assert [e["text"] for e in a] != [e["text"] for e in c]


def solve_text(task, text):
    """Answer computed directly from the text, without the upstream prompt/truth functions."""
    if task == "parity":
        return str(text.count("1") % 2)
    if task == "chains":
        *stmts, q = [s.strip() for s in text.split(";")]
        env, defs = {}, {}
        for s in stmts:
            lhs, rhs = [x.strip() for x in s.split("=")]
            defs[lhs] = rhs
        while len(env) < len(defs):
            for lhs, rhs in defs.items():
                m = re.fullmatch(r"(x\d+) ([+-]) (\d+)", rhs)
                if lhs in env:
                    continue
                if m is None:
                    env[lhs] = int(rhs)
                elif m[1] in env:
                    env[lhs] = env[m[1]] + (int(m[3]) if m[2] == "+" else -int(m[3]))
        return str(env[q.split()[1]])
    body, q = text.split("?")
    a, b = map(int, q.split())
    INF = 10 ** 9
    edges = [tuple(map(int, w.split(">"))) for w in body.split()]
    nodes = {x for e in edges for x in e} | {a, b}
    d = {(u, v): 0 if u == v else INF for u in nodes for v in nodes}
    for u, v in edges:
        d[u, v] = 1
    for k in nodes:  # Floyd-Warshall
        for i in nodes:
            for j in nodes:
                if d[i, k] + d[k, j] < d[i, j]:
                    d[i, j] = d[i, k] + d[k, j]
    return "unreachable" if d[a, b] >= INF else str(d[a, b])


@pytest.mark.parametrize("task", data.TASKS)
def test_answers_independent(task):
    sizes = {"parity": [1, 7, 33], "chains": [1, 5, 20], "graph": [3, 8, 20]}[task]
    for e in data.make_set(task, sizes, 30, seed=11):
        assert solve_text(task, e["text"]) == e["answer"]
        assert 0 <= e["target"]
