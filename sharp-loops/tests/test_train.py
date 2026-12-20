"""The trainer resumes exactly: 6 steps in one go == 4 steps, a 'cancelled' job, then a resumed job (CPU, tiny)."""
import os
import shutil
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import train  # noqa: E402

ARGS = ["--task", "chains", "--arm", "fan", "--d", "16", "--heads", "2", "--layers", "1", "--batch", "8",
        "--warmup", "2", "--eval-every", "2", "--val-size", "16", "--test-per-size", "4", "--max-test-size", "4",
        "--device", "cpu", "--curriculum", "0.5"]


def test_resume_is_exact(tmp_path):
    train.main(ARGS + ["--steps", "6", "--out", str(tmp_path / "a"), "--name", "r"])
    # run the first 4 steps of a 6-step run: same schedule, then stop as a cancelled job would
    train.main(ARGS + ["--steps", "6", "--out", str(tmp_path / "b"), "--name", "r", "--stop-after", "4"])
    st = torch.load(tmp_path / "b" / "r" / "state.pt", weights_only=False)
    assert st["step"] == 4
    train.main(ARGS + ["--steps", "6", "--out", str(tmp_path / "b"), "--name", "r"])
    a = torch.load(tmp_path / "a" / "r" / "last.pt")
    b = torch.load(tmp_path / "b" / "r" / "last.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)
    # finished runs are skipped
    train.main(ARGS + ["--steps", "6", "--out", str(tmp_path / "b"), "--name", "r"])
