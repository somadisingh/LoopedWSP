"""E2 runs: the settings sweep and the full baseline grid. One SLURM job runs a group of runs side by side on one GPU
(the models are small, so a single run leaves an A100 mostly idle).

    python scripts/e2_grid.py --grid main --list               # runs, indices, status
    python scripts/e2_grid.py --grid main --missing            # unfinished indices, comma-separated
    python scripts/e2_grid.py --grid main --indices 0,6,12     # run these at the same time and wait
    python scripts/e2_grid.py --grid main --indices 3 --dry-run

Every run resumes from its last saved state and skips itself once finished, so a cancelled job can simply be
submitted again. Each run writes its own stdout to <run>/stdout.log.
"""
import argparse
import json
import re
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "e2")
ARMS = {
    "yang": ["--arm", "yang", "--layers", "2"],
    "fan": ["--arm", "fan", "--layers", "2"],
    "nonlooped": ["--arm", "nonlooped", "--layers", "2"],    # same parameter count as the looped block
    "nonlooped8": ["--arm", "nonlooped", "--layers", "8"],   # deeper, 4x the parameters
}
# Training recipe shared by every arm of the main grid, chosen on validation accuracy in the sweep (Dec 17):
# batch 256 fits graph search best per wall-clock second (val 0.84 at 9k steps vs 0.80 at 14k with batch 64); the
# size curriculum is as accurate and 25-50% faster; width 256 gave no gain; lr 3e-4 is best for graph and chains,
# parity needs 1e-3 at batch 256 (val 1.00 vs 0.95).
MAIN_RECIPE = ["--steps", "20000", "--batch", "256", "--curriculum", "0.5"]
MAIN_LR = {"graph": "3e-4", "chains": "3e-4", "parity": "1e-3"}
# Second pass (Dec 18, after the audit): every arm gets the same sweep, lr x batch, seed 0, 20000 steps, size
# curriculum 0.5, width 128; the recipe of each (task, arm) is picked by in-distribution validation accuracy only.
SWEEP_LR, SWEEP_BS = ("1e-4", "3e-4", "1e-3"), ("64", "256")
TASKS = ("graph", "parity", "chains")
# E4 second grid: per task, the softening that already fails on long inputs before any training (from E1)
TAU_BREAK = {"chains": "5", "graph": "10", "parity": "50"}


def sweep_name(task, arm, bs, lr, cur="0.5", d="128"):
    return f"sweep_{task}_{arm}_bs{bs}_lr{lr}_cur{cur}_d{d}"


def select_recipes():
    """(task, arm) -> (batch, lr) with the best validation score in the equal sweep, or None until the sweep for that
    (task, arm) has finished. Score: the best in-distribution validation accuracy once the whole training range is in
    the curriculum (the same rule train.py uses to keep best.pt). Ties within 0.005 go to the original recipe
    (batch 256, MAIN_LR), then to batch 256, then to the smaller lr; the rule is the same for every arm."""
    from src import data
    out = {}
    for task in TASKS:
        last = data.SIZES[task]["check"][-1]
        for arm in ARMS:
            scores = {}
            for bs in SWEEP_BS:
                for lr in SWEEP_LR:
                    try:
                        log = json.load(open(os.path.join(OUT, "sweep", sweep_name(task, arm, bs, lr), "log.json")))
                    except (OSError, ValueError):
                        log = {}
                    if "test" not in log:
                        scores = None
                        break
                    rows = [r for r in log["history"] if r.get("max_train_size") == last]
                    scores[(bs, lr)] = max(max(v for k, v in r.items() if k.startswith("val_")) for r in rows)
                if scores is None:
                    break
            if not scores:
                out[(task, arm)] = None
                continue
            top = max(scores.values())
            tied = [k for k, v in scores.items() if v >= top - 0.005]
            out[(task, arm)] = min(tied, key=lambda k: (k != ("256", MAIN_LR[task]), k[0] != "256", float(k[1])))
            out[(task, arm), "scores"] = {f"bs{b}_lr{l}": v for (b, l), v in scores.items()}
    return out


# E6 (Idea 3, state supervision): students x supervision; every (task, student, supervision) gets the same 3-value lr
# sweep at seed 0 (centred on what pilots showed each student needs), then seeds 1 and 2 of the winner.
E6_CONFIGS = [("std", "ans"), ("std", "final"), ("std", "all")] + [
    (st, sup) for st in ("wsp", "wsp_gain") for sup in ("ans", "final", "all", "step")]
E6_LR = {"std": ("1e-4", "3e-4", "1e-3"), "wsp": ("3e-3", "1e-2", "3e-2"), "wsp_gain": ("3e-3", "1e-2", "3e-2")}
E6_OUT = OUT.replace("e2", "e6")


def e6_name(task, student, sup, lr, seed):
    return f"e6_{task}_{student}_{sup}_lr{lr}_s{seed}"


def e6_args(task, student, sup, lr, seed):
    n = e6_name(task, student, sup, lr, seed)
    return n, ["--task", task, "--student", student, "--sup", sup, "--lr", lr, "--seed", str(seed), "--steps",
               "20000", "--batch", "256", "--curriculum", "0.5", "--name", n, "--out", E6_OUT]


def e6_select():
    """(task, student, sup) -> lr with the best in-distribution validation accuracy (once the whole training range is
    in the curriculum) at seed 0, or None until all three runs finished. Ties within 0.005 go to the middle lr, then
    the smaller one."""
    from src import data
    out = {}
    for task in TASKS:
        last = data.SIZES[task]["check"][-1]
        for st, sup in E6_CONFIGS:
            scores = {}
            for lr in E6_LR[st]:
                try:
                    log = json.load(open(os.path.join(E6_OUT, e6_name(task, st, sup, lr, 0), "log.json")))
                except (OSError, ValueError):
                    log = {}
                if "test" not in log:
                    scores = None
                    break
                rows = [r for r in log["history"] if r.get("max_train_size") == last]
                scores[lr] = max([r["val_rule"] for r in rows] or [0.0])
            if scores is None:
                out[(task, st, sup)] = None
                continue
            top = max(scores.values())
            tied = [lr for lr, v in scores.items() if v >= top - 0.005]
            mid = E6_LR[st][1]
            out[(task, st, sup)] = min(tied, key=lambda lr: (lr != mid, float(lr)))
            out[(task, st, sup), "scores"] = scores
    return out


# Dec 19 audit reruns.
#   fanp  Fan et al. (ICLR 2025) parity recipe as published: 1-layer block, width 256, 64 heads, batch 64, AdamW lr 1e-4
#         constant until the curriculum (one more length every 500 steps) reaches 20 bits, then cosine to 0, 100k
#         steps, EMA 0.9999, T(n) = n loops, plus their max-confidence stopping at test time; 5 seeds as in the paper.
#   e2g   graph E2 arms trained 3x longer (60k steps; whole range in from step 10k) at lr 1e-3 and 3e-3, 3 seeds each;
#         the lr of each arm is chosen on seed-0 validation (accuracy, then loss); checkpoints by (val acc, -val loss).
#   e2b   re-evaluation of the main2 models: per-answer accuracy, fixed majority, max-confidence loops.
#   e5pc  the E4 margin-split probe again, with non-finite states counted as flipped and both split orders.
FANP_ARGS = ["--task", "parity", "--arm", "fan", "--d", "256", "--heads", "64", "--layers", "1", "--batch", "64",
             "--lr", "1e-4", "--steps", "100000", "--warmup", "0", "--schedule", "fan_paper",
             "--curriculum-interval", "500", "--ema", "0.9999", "--select", "acc_loss", "--maxconf"]
E2G_LR = ("1e-3", "3e-3")
E2G_OUT = OUT.replace("e2", "e2g")


def e2g_name(arm, lr, seed):
    return f"e2g_graph_{arm}_lr{lr}_s{seed}"


def e2g_select():
    """arm -> lr with the best seed-0 validation (accuracy, then -loss, once the whole range is in), or None."""
    out = {}
    for arm in ARMS:
        best = None
        for lr in E2G_LR:
            try:
                log = json.load(open(os.path.join(E2G_OUT, e2g_name(arm, lr, 0), "log.json")))
            except (OSError, ValueError):
                log = {}
            if "test" not in log:
                best = None
                break
            m = "b" if arm == "yang" else ("once" if arm.startswith("nonlooped") else "rule")
            rows = [r for r in log["history"] if r.get("max_train_size") == 12]
            sc = max((r[f"val_{m}"], -r[f"val_loss_{m}"]) for r in rows)
            if best is None or sc > best[0]:
                best = (sc, lr)
        out[arm] = best and best[1]
    return out


def main2_name(task, arm, seed, rec):
    if rec == ("256", MAIN_LR[task]):
        return f"{task}_{arm}_s{seed}"  # same recipe as the first main grid: reuse those runs
    return f"{task}_{arm}_bs{rec[0]}_lr{rec[1]}_s{seed}"


def grid(name):
    """List of (run name, train.py arguments)."""
    runs = []
    if name == "sweep":  # training settings, chosen before the main grid (graph search is the hard task)
        seen = set()

        def add(task, arm, bs, lr, cur, d="128"):
            n = sweep_name(task, arm, bs, lr, cur, d)
            if n in seen:
                return
            seen.add(n)
            runs.append((n, ["--task", task, "--seed", "0", "--steps", "20000", "--batch", bs, "--lr", lr,
                             "--curriculum", cur, "--d", d] + ARMS[arm]))
        for bs in ("64", "256"):
            for lr in ("1e-4", "3e-4", "1e-3"):
                for cur in ("0", "0.5"):
                    add("graph", "fan", bs, lr, cur)
            for arm in ("yang", "nonlooped8"):
                add("graph", arm, bs, "3e-4", "0.5")
            for task in ("chains", "parity"):
                for lr in ("3e-4", "1e-3"):
                    add(task, "fan", bs, lr, "0.5")
        add("graph", "fan", "256", "3e-4", "0.5", d="256")
        add("graph", "fan", "256", "3e-4", "0", d="256")
        for task in TASKS:  # Dec 18: the same lr x batch sweep for every arm (runs above are reused by name)
            for arm in ARMS:
                for bs in SWEEP_BS:
                    for lr in SWEEP_LR:
                        add(task, arm, bs, lr, "0.5")
        return [(n, a + ["--name", n, "--out", os.path.join(OUT, "sweep")]) for n, a in runs]
    if name == "e4pilot":  # warm-start settings: optimiser, step size vs. 2/lambda_max, perturbation, decay
        def add(task, tag, extra):
            n = f"e4p_{task}_{tag}"
            runs.append((n, ["--task", task, "--seed", "0", "--steps", "3000", "--name", n,
                             "--out", os.path.join(OUT.replace("e2", "e4"), "pilot")] + extra))
        for task in ("graph", "chains", "parity"):
            for r in ("1", "30"):
                for c in ("0.1", "0.5", "2", "10"):
                    add(task, f"a0_r{r}_sgdc{c}", ["--alpha", "0", "--readout-scale", r, "--opt", "sgd", "--sgd-c", c])
            for lr in ("1e-7", "1e-5", "1e-3"):
                add(task, f"a0_r1_adam{lr}", ["--alpha", "0", "--opt", "adam", "--lr", lr])
            for a in ("1e-3", "1e-2", "1e-1", "1"):
                add(task, f"a{a}_adam1e-5", ["--alpha", a, "--opt", "adam", "--lr", "1e-5"])
            for a in ("1e-3", "1e-2", "1e-1"):
                add(task, f"a{a}_sgdc0.5", ["--alpha", a, "--opt", "sgd", "--sgd-c", "0.5"])
            for tau in ("5", "20"):
                add(task, f"soft{tau}_adam1e-5", ["--init", "soften", "--tau", tau, "--opt", "adam", "--lr", "1e-5"])
                add(task, f"soft{tau}_sgdc0.5", ["--init", "soften", "--tau", tau, "--opt", "sgd", "--sgd-c", "0.5"])
            add(task, "a0_r30_sgdc0.5_wd1e-2", ["--alpha", "0", "--readout-scale", "30", "--opt", "sgd", "--sgd-c", "0.5",
                                              "--wd", "1e-2"])
            add(task, "a0_r1_adam1e-5_wd1e-2", ["--alpha", "0", "--opt", "adam", "--lr", "1e-5", "--wd", "1e-2"])
        return runs
    if name == "e4":  # main warm-start grid, 3 seeds; SGD step = c * 2 / lambda_max(start), capped at 1
        def add(task, tag, seed, extra):
            n = f"e4_{task}_{tag}_s{seed}"
            runs.append((n, ["--task", task, "--seed", str(seed), "--steps", "3000", "--name", n, "--opt", "sgd",
                             "--out", OUT.replace("e2", "e4")] + extra))
        for seed in (0, 1, 2):
            for task in ("graph", "chains", "parity"):
                for r in ("1", "30"):  # (a) the stability boundary, from the exact written weights
                    for c in ("0.1", "0.3", "1", "3", "10"):
                        add(task, f"a0_r{r}_c{c}", seed, ["--alpha", "0", "--readout-scale", r, "--sgd-c", c])
                for a in ("1e-6", "1e-5", "1e-4", "1e-3", "1e-2"):  # (b) how far from the written weights can we start
                    add(task, f"a{a}_r30_c0.3", seed, ["--alpha", a, "--readout-scale", "30", "--sgd-c", "0.3"])
                for tau in ("2", "5"):  # (c) softened attention, can training re-sharpen it?
                    add(task, f"soft{tau}_r30_c0.3", seed, ["--init", "soften", "--tau", tau, "--readout-scale", "30",
                                                            "--sgd-c", "0.3"])
        return runs
    if name == "fanp":
        for seed in range(5):
            n = f"fanp_parity_s{seed}"
            runs.append((n, FANP_ARGS + ["--seed", str(seed), "--name", n, "--out", OUT.replace("e2", "e2fp")]))
        return runs
    if name == "e2g":
        for arm, extra in ARMS.items():
            for lr in E2G_LR:
                for seed in (0, 1, 2):
                    n = e2g_name(arm, lr, seed)
                    runs.append((n, ["--task", "graph", "--seed", str(seed), "--name", n, "--out", E2G_OUT,
                                     "--steps", "60000", "--batch", "256", "--lr", lr, "--curriculum", "0.1667",
                                     "--select", "acc_loss", "--maxconf"] + extra))
        return runs
    if name == "e2b":
        for n, a in grid("main2"):
            runs.append(("e2b_" + n, ["--run", os.path.join(OUT, n), "--name", "e2b_" + n,
                                      "--out", OUT.replace("e2", "e2b")]))
        return runs
    if name == "e5pc":
        for task in TASKS:
            runs.append(("e5p2_" + task, ["--task", task, "--runs", OUT.replace("e2", "e4b"), "--prefix", "e4b_",
                                          "--name", "e5p2_" + task, "--out", OUT.replace("e2", "e5b")]))
        return runs
    if name == "e4c":  # E4 controls on finished e4b runs (src/e4_control.py), results/e4c
        E4B = OUT.replace("e2", "e4b")
        for task in TASKS:
            runs.append((f"e4f_{task}", ["--mode", "fresh", "--task", task, "--runs", E4B, "--prefix", "e4b_",
                                         "--name", f"e4f_{task}", "--out", OUT.replace("e2", "e4c")]))
        for task in TASKS:
            for tag in ("exact_r10_sgd_k0.01", "exact_r10_sgd_k0.3", "exact_r10_sgd_k0.9", "exact_r10_adam1e-6",
                        "mult1e-5_r10_sgd_k0.3", f"soft{TAU_BREAK[task]}_r10_sgd_k0.3"):
                for seed in (0, 1, 2):
                    n = f"e4b_{task}_{tag}_s{seed}"
                    runs.append(("e4c_" + n[4:], ["--mode", "control", "--run", os.path.join(E4B, n),
                                                  "--name", "e4c_" + n[4:], "--out", OUT.replace("e2", "e4c")]))
        return runs
    if name == "e4t":  # Dec 19: can any setting lower the loss of an intact written solution and keep it?
        def add(task, tag, seed, extra):
            n = f"e4t_{task}_{tag}_s{seed}"
            runs.append((n, ["--task", task, "--seed", str(seed), "--steps", "3000", "--name", n,
                             "--out", OUT.replace("e2", "e4t")] + extra))
        par = ["--readout-scale", "10", "--opt", "sgd"]          # parity: the k = 0.01 train-and-lose case
        gra = ["--readout-scale", "1", "--opt", "adam"]          # graph: the Adam 1e-11 train-and-lose case
        for seed in (0, 1, 2):
            for k in ("0.001", "0.003"):
                add("parity", f"exact_r10_sgd_k{k}", seed, par + ["--lr-rel", k])
            for tag, ex in (("support", ["--trainable", "support"]), ("readout", ["--trainable", "readout"]),
                            ("long64", ["--train-max", "64"]), ("support_long64", ["--trainable", "support",
                                                                                 "--train-max", "64"])):
                add("parity", f"exact_r10_sgd_k0.01_{tag}", seed, par + ["--lr-rel", "0.01"] + ex)
            for lr in ("1e-12", "3e-12", "3e-11"):
                add("graph", f"exact_r1_adam{lr}", seed, gra + ["--lr", lr])
            for tag, ex in (("support", ["--trainable", "support"]), ("readout", ["--trainable", "readout"]),
                            ("long24", ["--train-max", "24"]), ("support_long24", ["--trainable", "support",
                                                                                 "--train-max", "24"])):
                add("graph", f"exact_r1_adam1e-11_{tag}", seed, gra + ["--lr", "1e-11"] + ex)
        return runs
    if name == "e4g":  # Dec 19: push the graph fix (written readout, Adam, 3 seeds)
        def addg(tag, seed, extra):
            n = f"e4g_graph_{tag}_s{seed}"
            runs.append((n, ["--task", "graph", "--seed", str(seed), "--steps", "3000", "--readout-scale", "1",
                             "--opt", "adam", "--name", n, "--out", OUT.replace("e2", "e4g")] + extra))
        for seed in (0, 1, 2):
            for tr, lrs in (("readout", ("1e-10", "1e-9", "1e-8", "1e-7", "1e-6", "3e-11")),
                            ("support_readout", ("1e-11", "1e-10", "1e-9", "1e-8")),
                            ("support", ("1e-10", "1e-9", "1e-8", "1e-7", "1e-6", "1e-5", "2e-8", "3e-8", "5e-8")), ("all", ("1e-10", "1e-9"))):
                for lr in lrs:
                    addg(f"{tr}_adam{lr}", seed, ["--lr", lr, "--trainable", tr])
            for lr in ("2e-8", "3e-8", "5e-8", "1e-7"):  # stabilised support runs
                wc = ["--lr", lr, "--trainable", "support", "--warmup", "300", "--clip", "1.0"]
                addg(f"support_adam{lr}_wc", seed, wc)
                addg(f"support_adam{lr}_wcg", seed, wc + ["--spike-guard", "3"])
        return runs
    if name == "e4d":  # matched-norm dose-response and support / zeros split of the two train-and-lose cases
        for task, tag in (("parity", "exact_r10_sgd_k0.01"), ("graph", "exact_r1_adam1e-11")):
            for seed in (0, 1, 2):
                n = f"e4b_{task}_{tag}_s{seed}"
                runs.append(("e4d_" + n[4:], ["--mode", "dose", "--run", os.path.join(OUT.replace("e2", "e4b"), n),
                                              "--name", "e4d_" + n[4:], "--out", OUT.replace("e2", "e4c")]))
        return runs
    if name == "e6sweep":
        for task in TASKS:
            for st, sup in E6_CONFIGS:
                for lr in E6_LR[st]:
                    runs.append(e6_args(task, st, sup, lr, 0))
        return runs
    if name == "e6":  # seeds 1, 2 of each winning lr (seed 0 is the sweep run); empty until the whole sweep finished
        sel = e6_select()
        if any(sel.get((t, st, sup)) is None for t in TASKS for st, sup in E6_CONFIGS):
            return runs
        for task in TASKS:
            for st, sup in E6_CONFIGS:
                for seed in (1, 2):
                    runs.append(e6_args(task, st, sup, sel[(task, st, sup)], seed))
        return runs
    if name == "main2":  # main grid with the recipe each arm won in the equal sweep (empty until it has finished)
        rec = select_recipes()
        if any(rec.get((t, a)) is None for t in TASKS for a in ARMS):
            return runs  # only once the whole sweep has finished, so run indices never shift
        for task in TASKS:
            for arm, extra in ARMS.items():
                r = rec.get((task, arm))
                if r is None:
                    continue
                for seed in (0, 1, 2):
                    n = main2_name(task, arm, seed, r)
                    runs.append((n, ["--task", task, "--seed", str(seed), "--name", n, "--out", OUT, "--steps", "20000",
                                     "--batch", r[0], "--lr", r[1], "--curriculum", "0.5"] + extra))
        return runs
    if name in ("e3b", "e5b"):  # E3 / E5 rerun (fixed code) on the main2 models
        for n, a in grid("main2"):
            runs.append((name[:2] + "_" + n, ["--run", os.path.join(OUT, n), "--name", name[:2] + "_" + n,
                                              "--out", OUT.replace("e2", name)]))
        return runs
    if name == "e4b":  # second warm-start grid (after the audit), 3 seeds, 3000 steps, results/e4b
        def add(task, tag, seed, extra):
            n = f"e4b_{task}_{tag}_s{seed}"
            runs.append((n, ["--task", task, "--seed", str(seed), "--steps", "3000", "--name", n,
                             "--out", OUT.replace("e2", "e4b")] + extra))
        for seed in (0, 1, 2):
            for task in TASKS:
                for r in ("1", "3", "10"):  # (a) exact written weights, SGD + momentum 0.9, step relative to the bound
                    for k in ("0.01", "0.1", "0.3", "0.6", "0.9", "1.2", "2", "5", "20"):
                        add(task, f"exact_r{r}_sgd_k{k}", seed, ["--readout-scale", r, "--opt", "sgd", "--lr-rel", k])
                for r in ("1", "10"):  # (b) Adam, step not tied to the curvature
                    for lr in ("1e-11", "1e-10", "1e-9", "1e-8", "1e-7", "1e-6", "1e-5", "1e-4"):
                        add(task, f"exact_r{r}_adam{lr}", seed, ["--readout-scale", r, "--opt", "adam", "--lr", lr])
                for a in ("1e-6", "1e-5", "1e-4", "1e-3", "1e-2", "1e-1"):  # (c) per-entry relative perturbation
                    add(task, f"mult{a}_r10_sgd_k0.3", seed, ["--init", "mult", "--alpha", a, "--readout-scale", "10",
                                                              "--opt", "sgd", "--lr-rel", "0.3"])
                for tau in ("2", TAU_BREAK[task]):  # (d) softened attention; tau_break already fails long inputs
                    base = ["--init", "soften", "--tau", tau, "--readout-scale", "10"]
                    for k in ("0.3", "0.9"):
                        add(task, f"soft{tau}_r10_sgd_k{k}", seed, base + ["--opt", "sgd", "--lr-rel", k])
                    for lr in ("1e-8", "1e-6"):
                        add(task, f"soft{tau}_r10_adam{lr}", seed, base + ["--opt", "adam", "--lr", lr])
                for sh in ("1e-6", "1e-5", "1e-4"):  # (e) uniform shrink per step (weight decay without the step size)
                    add(task, f"exact_r10_sgd_k0.3_shrink{sh}", seed, ["--readout-scale", "10", "--opt", "sgd",
                                                                        "--lr-rel", "0.3", "--shrink", sh])
        return runs
    if name == "e5pb":  # probe of the e4b runs, one job per task (ready once every e4b run of the task finished)
        for task in TASKS:
            runs.append(("e5p_" + task, ["--task", task, "--runs", OUT.replace("e2", "e4b"), "--prefix", "e4b_",
                                         "--name", "e5p_" + task, "--out", OUT.replace("e2", "e5b")]))
        return runs
    if name == "e5":  # failure analysis of every main-grid model (inference only)
        for n, a in grid("main"):
            runs.append(("e5_" + n, ["--run", os.path.join(OUT, n), "--name", "e5_" + n,
                                     "--out", OUT.replace("e2", "e5")]))
        return runs
    if name == "e5p":  # probe of the E4 warm-start runs, one job per task
        for task in ("graph", "chains", "parity"):
            runs.append(("e5p_" + task, ["--task", task, "--runs", OUT.replace("e2", "e4"), "--name", "e5p_" + task,
                                         "--out", OUT.replace("e2", "e5")]))
        return runs
    if name == "e3":  # test-time sharpening of every finished main-grid model (evaluation only)
        for n, a in grid("main"):  # all 36, so indices never shift; --missing lists only trained models
            runs.append(("e3_" + n, ["--run", os.path.join(OUT, n), "--name", "e3_" + n,
                                     "--out", OUT.replace("e2", "e3")]))
        return runs
    if name == "main":
        for task in ("graph", "parity", "chains"):
            for arm, extra in ARMS.items():
                for seed in (0, 1, 2):
                    n = f"{task}_{arm}_s{seed}"
                    runs.append((n, ["--task", task, "--seed", str(seed), "--name", n, "--out", OUT]
                                 + MAIN_RECIPE + ["--lr", MAIN_LR[task]] + extra))
        return runs
    raise SystemExit("unknown grid " + name)


def finished(args_list):
    out = args_list[args_list.index("--out") + 1]
    name = args_list[args_list.index("--name") + 1]
    p = os.path.join(out, name, "log.json")
    try:
        return "test" in json.load(open(p))
    except (OSError, ValueError):
        return False


def ready(args_list):
    """E3 runs evaluate a trained model: ready once that model's training has finished."""
    if "--runs" in args_list:  # e5pb probe: every e4b run of its task must have finished
        task = args_list[args_list.index("--task") + 1]
        return all(finished(a) for n, a in grid("e4b") if n.startswith(f"e4b_{task}_"))
    if "--run" not in args_list:
        return True
    try:
        return "test" in json.load(open(os.path.join(args_list[args_list.index("--run") + 1], "log.json")))
    except (OSError, ValueError):
        return False


MAX_ATTEMPTS = 4  # a run that is still unfinished after this many submissions is left alone (likely a bug)


def attempts(d):
    try:
        return sum(1 for _ in open(os.path.join(d, "attempts")))
    except OSError:
        return 0


def run_dir(args_list):
    return os.path.join(args_list[args_list.index("--out") + 1], args_list[args_list.index("--name") + 1])


def live_lock(d):
    """Job id holding this run, if that job is still queued or running (lock files hold a SLURM job id)."""
    try:
        job = open(os.path.join(d, "lock")).read().strip()
    except OSError:
        return None
    if job == os.environ.get("SLURM_JOB_ID"):
        return None
    try:
        alive = subprocess.run(["squeue", "-h", "-j", job], capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return job if alive else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default="main", choices=["sweep", "main", "e4pilot", "e4", "e3", "e5", "e5p", "main2",
                                                       "e3b", "e5b", "e4b", "e5pb", "e6sweep", "e6", "fanp", "e2g", "e2b", "e4c", "e4t", "e4d", "e4g",
                                                       "e5pc"])
    ap.add_argument("--indices", default=None, help="run indices to run in parallel, separated by , or + (sbatch --export splits on commas)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--missing", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--lock", default=None, metavar="JOBID",
                    help="with --indices: mark these runs as held by a just-submitted (pending) job")
    args = ap.parse_args()
    runs = grid(args.grid)
    if args.list:
        for i, (n, a) in enumerate(runs):
            print(i, n, "done" if finished(a) else "")
        return
    if args.missing:
        print(",".join(str(i) for i, (n, a) in enumerate(runs) if ready(a) and not finished(a) and not live_lock(run_dir(a))
                       and attempts(run_dir(a)) < MAX_ATTEMPTS))
        return
    if args.lock:
        for i in [int(x) for x in re.split(r"[,+]", args.indices) if x != ""]:
            d = run_dir(runs[i][1])
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "lock"), "w") as lf:
                lf.write(args.lock)
            with open(os.path.join(d, "attempts"), "a") as af:  # one line per submission
                af.write(args.lock + "\n")
        return
    procs = []
    for i in [int(x) for x in re.split(r"[,+]", args.indices) if x != ""]:
        n, a = runs[i]
        out_dir = run_dir(a)
        module = {"e5p": "src.e5_probe", "e5pb": "src.e5_probe", "e5pc": "src.e5_probe", "e2b": "src.reeval",
                  "fanp": "src.train", "e2g": "src.train", "e4c": "src.e4_control", "e4d": "src.e4_control"}.get(args.grid) or {
            "e4": "src.warmstart", "e3": "src.e3", "e5": "src.e5", "e6": "src.state_sup"}.get(args.grid[:2], "src.train")
        cmd = [sys.executable, "-m", module] + a
        print(" ".join(cmd), flush=True)
        if args.dry_run:
            continue
        holder = live_lock(out_dir)
        if holder:
            print(f"{n}: held by live job {holder}, skipping", flush=True)
            continue
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "lock"), "w") as lf:
            lf.write(os.environ.get("SLURM_JOB_ID", "local"))
        f = open(os.path.join(out_dir, "stdout.log"), "a")
        procs.append((n, subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)))
    codes = [(n, p.wait()) for n, p in procs]
    for n, c in codes:
        print(f"{n}: exit {c}", flush=True)
    sys.exit(max([c for _, c in codes] or [0]))


if __name__ == "__main__":
    main()
