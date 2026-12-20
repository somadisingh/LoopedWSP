# sharp-loops

Deep Learning Project 3: do gradient-trained looped transformers keep hand-written algorithms?

The LoopedWSP networks (Elsayed et al., 2026) are small looped transformers whose weights were written by hand
(by Claude Opus 5.5), not trained. They stay exact on inputs far longer than they were checked on. Looped transformers
trained by gradient descent usually do not. This project tests whether that gap comes from weight scale (near-hard
attention and step-like MLPs), and what training does to a hand-written solution when it starts from it.

**Report:** [`report/report.pdf`](report/report.pdf) (source: `report/report.md`, build with `report/build.sh`).
Every number in it comes from the logs under `results/` and the scripts below.

### Findings in short

- **E0:** the written networks are exact at every size we test (parity to 512 bits, chains to 63 hops, graph to 64
  nodes). Our PyTorch runner matches the original numpy runner.
- **E1:** blurring the written attention breaks long inputs first, but the real limit is that the written loops need
  near-exact internal values (E6).
- **E2/E3:** looped models trained from scratch (Yang et al., Fan et al. recipes, plus non-looped baselines) do not
  generalize far beyond the training sizes. Test-time sharpening does not help.
- **E4:** training from the written weights repairs damaged *chains* networks, but on *parity* and *graph* it lowers
  the loss and loses longer inputs. The harm comes from weights that are exactly zero in the written network.
  Freezing those zeros keeps every graph size at 100%.
- **E5/E6:** trained models fail with near-miss answers; copying the written states step by step helps only at the
  next sizes.

## Setup

```
cd sharp-loops
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

(or `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`). Everything below runs on a laptop CPU.

## Layout

| Path | What |
|---|---|
| `src/looped.py` | The generic LoopedWSP forward pass in PyTorch: batched, padded, per-input loop counts, float64, differentiable. Also attention-sharpness statistics. |
| `src/data.py` | Seeded generators for parity, chains and graph search (same distributions as upstream), size ranges, batching. |
| `src/sharpen.py` | Softening: divide one parameter group (attention Wq, MLP, embeddings, all, readout) by τ. |
| `src/evaluate.py` | Accuracy and attention statistics on a fixed input set. |
| `scripts/e0_reproduce.py` | E0: the written networks are exact at every size, run by our runner. |
| `scripts/e1_soften.py` | E1: softening dose-response (accuracy against τ and input size). |
| `scripts/fig_e1.py` | Figures and summary table for E1. |
| `src/models.py` | E2 baselines trained from scratch on the same tokens: looped (Yang: fixed b loops, loss over the last T; Fan: loops grow with the input) and non-looped, pre-LN, no position encoding. Test-time attention options for E3 (temperature, log-n scaling, hard attention). |
| `src/train.py` | One trainer for every arm: on-the-fly data from the check range (optional size curriculum), fixed validation and test sets, resumable state, final test across sizes. |
| `scripts/e2_grid.py` | The settings sweep and the main E2 grid; runs a group of runs side by side on one GPU, with per-run job locks. |
| `scripts/hpc/` | SLURM files for the NYU burst cluster: `setup.sh` (env), `submit.sh` (groups → A100 jobs spread over three accounts), `group.sbatch`, `watch.sbatch` (resubmits cancelled runs). |
| `scripts/fig_e2.py` | E2 figure (accuracy against size per arm) and summary table with 95% intervals over seeds. |
| `src/e3.py` | E3: test-time sharpening of a trained model (temperature, log-n scaling beyond the training length, hard attention; all layers or one layer); logs every prediction. |
| `src/warmstart.py`, `src/curvature.py` | E4: train the written architecture from the written weights (exact, perturbed per entry, softened), SGD with the step set relative to the curvature bound 2 (1 + momentum) / lambda_max, or Adam; logs the loss on a fixed batch before and after, the full test at step 0, and whether the eigenvalue estimate converged. |
| `src/e5.py`, `src/e5_probe.py` | E5: accuracy after every loop, attention sharpness per head (all rows and the answer row), error types; for E4 runs, hidden-state drift and where the answer margin moved (states vs. readout). |
| `scripts/fig_e3_e4.py`, `scripts/fig_e4b.py`, `scripts/fig_e5.py` | Figures and summary tables for E3, E4 (first and second grid) and E5. |
| `src/state_sup.py`, `scripts/fig_e6.py` | E6 (state supervision): fresh looped models trained with the written network's hidden state after every loop as extra targets (standard looped model with a state head, or the written architecture with fresh weights, with or without a learnable weight scale); supervision on the answer only, the final state, every loop, or one step from the written state. |
| `src/reeval.py` | Re-evaluates a finished E2 run: accuracy per answer class (graph reachable / unreachable / by distance), a fixed trivial baseline, and maximum-confidence loop counts (Fan et al. 2025, Eq. 2). |
| `src/e4_control.py` | E4 controls on finished warm starts: the trained displacement scaled by f, Gaussian or shuffled displacements of the same norm per tensor, readout-only scaling; and start/end loss on 4096 fresh inputs. |
| `scripts/e6_noise.py` | The written network with noise added to its state after every loop: accuracy and state error against noise size and input size. |
| `scripts/e2_ties.py` | Parity: longer-input accuracy of every recipe tied at the best validation score. |
| `tests/` | PyTorch vs. upstream numpy runner on 500 inputs per task; padding; gradients; generator answers checked by independent solvers. |
| `weights/` | The three LoopedWSP networks used here (copied unchanged). |
| `third_party/loopedwsp_run.py` | The upstream numpy runner (MIT), with its weights path changed. Used for prompts, reference answers and the equivalence test. |

## Data and splits

No dataset is downloaded. Inputs come from seeded generators (`src/data.py`) that follow the LoopedWSP code.
Training inputs are drawn fresh inside the training sizes (parity 2–20 bits, chains 1–8 hops, graph 3–12 nodes).
Validation is a fixed set of 1,000 inputs inside the training sizes, used only to pick learning rates and checkpoints.
Test sets are fixed by seed (200 inputs per size) and include longer inputs (parity to 512 bits, chains to 60 hops,
graph to 48 nodes).

## Reproduce

```
.venv/bin/python -m pytest -q tests                 # about 20 s
.venv/bin/python scripts/e0_reproduce.py            # about 2 min
for t in parity chains graph; do .venv/bin/python scripts/e1_soften.py --task $t; done   # about 40 min in total
.venv/bin/python scripts/fig_e1.py
```

E2 to E6 run on a GPU cluster with SLURM (NYU burst, A100s). From `sharp-loops/` on the cluster:

```
bash scripts/hpc/setup.sh                      # env + tests (uv, Python 3.12)
# one watcher submits every grid (6 runs per A100 job) and resubmits cancelled runs until all are finished
sbatch --export=ALL,GRIDS="sweep e4b main2 e3b e5b e5pb e6sweep e6 fanp e2g e2b e5pc e4c e4t e4d",GROUP=6 scripts/hpc/watch.sbatch
```

| Grid | What | Results |
|---|---|---|
| `sweep` | lr {1e-4, 3e-4, 1e-3} x batch {64, 256} for every task and arm, seed 0, 20000 steps | `results/e2/sweep/` |
| `main2` | 3 seeds of the recipe each (task, arm) won on in-distribution validation (rule in `scripts/e2_grid.py:select_recipes`) | `results/e2/` |
| `e3b`, `e5b` | E3 and E5 on the `main2` models | `results/e3b/`, `results/e5b/` |
| `e4b` | warm starts: step-size sweeps (SGD, Adam) at readout scales 1, 3, 10; perturbed, softened and shrinking starts; 3 seeds | `results/e4b/` |
| `e5pb` | state drift and margin split of the `e4b` runs | `results/e5b/e5p_*` |
| `e6sweep`, `e6` | E6: lr sweep per (task, student, supervision) at seed 0, then seeds 1 and 2 of the winner | `results/e6/` |
| `fanp` | Fan et al. 2025 parity recipe as published (1-layer block, width 256, 64 heads, batch 64, lr 1e-4, cosine after the curriculum, 100k steps, EMA 0.9999, T(n) = n, max-confidence stopping), 5 seeds | `results/e2fp/` |
| `e2g` | graph E2 arms trained 3x longer (60k steps) at lr 1e-3 and 3e-3, 3 seeds; checkpoints by (val accuracy, -val loss) | `results/e2g/` |
| `e2b` | re-evaluation of the `main2` models (`src/reeval.py`) | `results/e2b/` |
| `e5pc` | the `e5pb` probe with non-finite states counted as flipped and both orders of the split | `results/e5b/e5p2_*` |
| `e4c` | E4 controls (`src/e4_control.py`) on 6 warm-start settings per task, 3 seeds, plus fresh-batch losses of every `e4b` run | `results/e4c/` |
| `e4t` | E4 tuning from the two train-and-lose cases: smaller steps, `--trainable support/readout`, `--train-max` (also train on longer inputs), 3 seeds | `results/e4t/` |
| `e4d` | Matched-norm dose response and support/zeros split of those two cases (`src/e4_control.py --mode dose`) | `results/e4c/e4d_*` |
| `main`, `e3`, `e4`, `e4pilot`, `e5`, `e5p` | the first pass (before the audit), kept for reference | `results/e2`, `archive/first_pass/` |

The HPC scripts are specific to NYU's burst cluster (partition names, accounts, Open OnDemand); elsewhere, run the
same commands without SLURM: `python scripts/e2_grid.py --grid <grid> --list` lists the runs, and
`python scripts/e2_grid.py --grid <grid> --indices 0,1,2` runs some of them side by side on the local machine.

Training one model locally (CPU or Apple MPS; about 1 hour for 20k steps on a laptop):

```
.venv/bin/python -m src.train --task chains --arm fan --seed 0 --steps 20000 --batch 256 --lr 3e-4 --curriculum 0.5 --out results/local
```

### Settings and compute

| | E2 baselines | E4 warm starts | E6 state supervision |
|---|---|---|---|
| model | pre-LN transformer, d 128, 4 heads, 2 layers (NL8: 8), NoPE, GELU MLP x4 | the written network (float64) | `std`: E2 Fan model + state head; `wsp`: written architecture, fresh weights |
| optimizer | AdamW (0.9, 0.98), wd 0.01, warmup 1000, cosine to 0.1 lr, clip 1 | SGD momentum 0.9 at k x 2(1+0.9)/lambda_max, or Adam | AdamW, as E2 |
| steps, batch | 20k, 64 or 256 (swept), size curriculum over the first half | 3000, 64 | 20k, 256 |
| lr | swept {1e-4, 3e-4, 1e-3}, chosen on validation | k in 0.01..20; Adam 1e-11..1e-4 | swept, 3 values per setting |
| seeds | 3 (sweep: 1) | 3 | 3 |
| wall-clock, summed over runs | sweep 35 h (80 runs), main 22 h (45 runs) | 72 h (540 runs, CPU float64) | 123 h (165 runs) |

GPU runs shared one A100 4-12 at a time (`scripts/hpc/group.sbatch`), so GPU-hours are about a sixth of the summed
wall-clock. E0, E1, E3 and E5 are inference only (about 1 h each).


Then, on any machine with the logs:

```
.venv/bin/python scripts/fig_e2.py             # figures/e2_accuracy_vs_size_best.png, results/e2/summary_best.md
.venv/bin/python scripts/fig_e3_e4.py          # figures/e3_test_time_sharpening.png, results/e3b/summary.md
.venv/bin/python scripts/fig_e4b.py            # figures/e4b_*.png, results/e4b/summary.md
.venv/bin/python scripts/fig_e5.py             # figures/e5_*.png, results/e5b/summary.md
.venv/bin/python scripts/fig_e6.py             # figures/e6_*.png, results/e6/summary.md
.venv/bin/python scripts/e6_noise.py           # figures/e6_written_noise.png, results/e6/written_noise.json (~10 min, CPU)
.venv/bin/python scripts/fig_reruns.py         # figures/e2_graph_by_distance.png, figures/e2_fan_parity.png
.venv/bin/python scripts/fig_e4_final.py       # figures/e4_controls.png, e4_dose.png, e4_tradeoff.png
.venv/bin/python scripts/fig_overview.py       # figures/overview.png
.venv/bin/python scripts/e2_ties.py            # results/e2/parity_ties.md
```

Superseded first-pass results (before the audits) are in `archive/first_pass/`.

Model checkpoints (`best.pt`, `last.pt`, `state.pt`) stay on the cluster and are not part of the repository.

## Acknowledgments

The written networks and the numpy runner come from [LoopedWSP](https://mbzuai-oryx.github.io/LoopedWSP/) (MIT
license, `third_party/LOOPEDWSP_LICENSE`). A coding LLM (Claude Code, Claude Opus 5.5) helped write and test the code,
run the HPC jobs, audit the experiments, make the figures and draft the report. The author checked the code and the
results.
