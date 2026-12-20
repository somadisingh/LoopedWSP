import json
from types import SimpleNamespace

import pytest
import torch

from src import data, state_sup
from src.looped import LoopedNet
from src.models import Baseline, task_spec


def written_in_scaled_coords(student, teacher, scale):
    """Load the written weights into a wsp student, rewritten for its coordinates z = h / s."""
    s = scale
    with torch.no_grad():
        for k in teacher.keys:
            if k.startswith("emb."):
                continue
            W = teacher.p(k).detach().clone()
            leaf = k.split(".")[1]
            if leaf in ("Wq", "Wk", "Wv", "W1") or k == "out.W":
                W = s[:, None] * W          # these read the state
            elif leaf in ("Wo", "W2"):
                W = W / s[None, :]          # these write to the state
            elif leaf == "b2":
                W = W / s
            student.w[k.replace(".", "_")].copy_(W)


@pytest.mark.parametrize("task", data.TASKS)
def test_written_weights_are_exact_in_student_coordinates(task):
    teacher = LoopedNet.from_name(task)
    scale = state_sup.state_scale(teacher, task, torch.device("cpu"))
    assert torch.all(scale >= 1)
    student = state_sup.WSPStudent(teacher, scale)
    written_in_scaled_coords(student, teacher, scale)
    ex = data.make_set(task, [data.SIZES[task]["check"][-1], data.SIZES[task]["ood"][0]], 8, seed=1)
    tok, L, y = data.collate(ex)
    lt = teacher(tok, L)
    ls, H = student(tok, L, return_states=True)
    assert torch.allclose(ls, lt, rtol=1e-9, atol=1e-6 * lt.abs().max().item())
    assert (ls.argmax(-1) == y).all()
    for sup in ("all", "final", "step"):
        args = SimpleNamespace(sup=sup, state_weight=1.0)
        _, parts = state_sup.losses(args, student, teacher, scale, tok, L, y)
        assert parts["state"] < 1e-18, (sup, float(parts["state"]))
    ev = state_sup.evaluate(student, teacher, scale, ex, torch.device("cpu"), "all")
    assert ev["acc"] == 1.0 and ev["state_rms"] < 1e-9 and ev["step_rms"] < 1e-9


def test_baseline_states_match_plain_forward():
    m = Baseline(task_spec("chains"), d=32, heads=2, layers=1)
    tok, L, _ = data.collate(data.make_set("chains", [3, 6], 4, seed=0))
    lg, H = m(tok, L, return_states=True)
    assert torch.allclose(lg, m(tok, L))
    assert H.shape[:3] == (len(L), int(m.default_loops(L).max()), tok.shape[1])


@pytest.mark.parametrize("student,sup", [("std", "all"), ("wsp", "step"), ("wsp_gain", "final"), ("wsp", "ans")])
def test_short_run_finishes(tmp_path, student, sup):
    argv = ["--task", "chains", "--student", student, "--sup", sup, "--steps", "6", "--batch", "8", "--eval-every",
            "3", "--val-size", "16", "--test-per-size", "4", "--max-test-size", "12", "--d", "16", "--warmup", "2",
            "--device", "cpu", "--out", str(tmp_path), "--name", "r"]
    state_sup.main(argv)
    log = json.load(open(tmp_path / "r" / "log.json"))
    rows = log["test"]["best"]
    assert {r["size"] for r in rows} >= {8, 12} and all(0 <= r["acc"] <= 1 for r in rows)
    assert (rows[0]["state_rms"] is None) == (sup == "ans")
    assert (rows[0]["step_rms"] is None) == (student == "std")
    state_sup.main(argv)  # finished runs skip themselves


def test_resume_is_exact(tmp_path):
    base = ["--task", "chains", "--student", "wsp", "--sup", "all", "--steps", "6", "--batch", "8", "--eval-every",
            "2", "--val-size", "16", "--test-per-size", "4", "--max-test-size", "8", "--warmup", "2", "--device",
            "cpu"]
    state_sup.main(base + ["--out", str(tmp_path / "a"), "--name", "r"])
    state_sup.main(base + ["--out", str(tmp_path / "b"), "--name", "r", "--stop-after", "2"])
    state_sup.main(base + ["--out", str(tmp_path / "b"), "--name", "r"])
    a = torch.load(tmp_path / "a" / "r" / "last.pt")
    b = torch.load(tmp_path / "b" / "r" / "last.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)
