# Do trained looped transformers keep hand-written algorithms?

Somaditya Singh · NYU Deep Learning, Fall 2026, Project 3 · **Report:** [`report/report.pdf`](report/report.pdf)

## Background: the original work

[LoopedWSP](https://mbzuai-oryx.github.io/LoopedWSP/) (Elsayed et al., 2026) wrote the weights of small *looped
transformers* by hand, with an LLM, instead of training them. A looped transformer runs the same block again and
again, so bigger inputs get more loops. The written networks are exact on inputs far larger than any size their
authors checked. Trained looped transformers are not: they learn the training sizes and fail on longer inputs. The
authors leave an open question: if training starts from a written network, does it keep that ability or wash it out?

## My question and why

**Why do the written networks generalize to longer inputs when trained ones do not, and what does gradient descent
do to a written solution?** My hypothesis was *sharpness*: the written networks use huge weights, so each token
attends to exactly one other token. Training on short inputs gives no reason to stay that sharp, and a small blur
could grow over many loops. I test this on three LoopedWSP tasks: **parity** (odd or even number of 1s), **chains**
(follow n pointers) and **graph** (shortest distance between two nodes).

![overview](figures/overview.png)

## What I did and what I found

| | What I did | Why | Result |
|---|---|---|---|
| **E0** | Rebuilt the LoopedWSP runner in PyTorch and checked the written networks | Every later experiment needs a correct, differentiable runner | Matches the original exactly; written networks are 100% correct at every size (parity to 512 bits, chains to 63 hops, graph to 64 nodes) |
| **E1** | Blurred one weight group of the written networks (divide by τ), no training | Tests the sharpness hypothesis directly | Blurred attention breaks long inputs first (chains τ = 5: 1.00 in range, 0.49 longer). But chains breaks at 99.99% sharp attention, so sharpness alone is not the answer |
| **E2** | Trained looped (Yang et al., Fan et al. recipes) and non-looped models from scratch, equal tuning, 3 seeds | The baseline: do trained models generalize? | No. Parity is at chance from 64 bits, even with Fan et al.'s exact recipe; chains partly reaches 12–16 hops; graph models mostly answer "unreachable" |
| **E3** | Sharpened the trained models' attention at test time | If blur is the problem, sharpening should help | It does not help longer inputs |
| **E4** | Trained *starting from* the written weights, with random-change controls of the same size | The paper's open question | Depends on the task (below) |
| **E5** | Looked at the trained models' errors and extra loops | Find out how they fail | Near-miss answers; extra loops never help |
| **E6** | Trained fresh models to copy the written network's state after every loop; added noise to the written network | Can a model learn the written steps? How precise must they be? | Helps only at the next sizes. The written loops need near-exact values: noise of 1e-4 breaks parity beyond 14 bits |

**E4 in short.** On *chains*, training repairs a damaged written network (24 hops 0.76 → 1.00), and random changes of
the same size do not. On *parity* and *graph*, training lowers the loss but loses longer inputs (parity 64–512 bits →
chance; graph 1.00 → 0.77). 99.95% (parity) and 87% (graph) of the harmful change sits on weights that are exactly
zero in the written network. Freezing those zeros, or training only the readout, keeps every graph size at 100% with
an 18–21% lower loss. No setting worked for parity.

![E4 controls](figures/e4_controls.png)
*E4: accuracy on longer inputs before training, after training, and after random changes of the same size.*

![E4 dose response](figures/e4_dose.png)
*E4: apply a fraction of the trained change (blue) or a same-size random change (orange). On graph, only the trained
direction does harm.*

![E4 tuning](figures/e4_tradeoff.png)
*E4 tuning: every run, as loss reduction against the worst accuracy over all sizes.*

![E1 softening](figures/e1_accuracy_vs_size.png)
*E1: accuracy against input size after blurring one weight group by τ.*

![E2 trained from scratch](figures/e2_accuracy_vs_size_best.png)
*E2: models trained from scratch (black: the written network).*

![E6 noise](figures/e6_written_noise.png)
*E6: the written network with noise added after every loop.*

**Bottom line.** The written networks generalize because their attention is sharp *and* their internal values are
near-exact. Trained models reach neither. Training from a written network repairs it (chains) or washes it out
(parity, graph), and the washout comes from switching on weights that the written network keeps at zero.

## Reproduce

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest -q tests                      # 38 tests, about 25 s
.venv/bin/python scripts/e0_reproduce.py                 # E0, about 2 min on a CPU
for t in parity chains graph; do .venv/bin/python scripts/e1_soften.py --task $t; done   # E1, about 40 min
```

E2–E6 ran on single A100 GPUs (NYU HPC, SLURM). `bash scripts/hpc/setup.sh` builds the environment there, and one
watcher job submits every grid and resubmits cancelled runs:

```bash
sbatch --export=ALL,GRIDS="sweep main2 e3b e5b e5pb e6sweep e6 fanp e2g e2b e5pc e4b e4c e4t e4d e4g",GROUP=6 scripts/hpc/watch.sbatch
```

Without SLURM: `python scripts/e2_grid.py --grid <grid> --list` lists a grid's runs, and
`python scripts/e2_grid.py --grid <grid> --indices 0,1,2` runs some of them on the local machine. All run logs are
in `results/`, so every figure can be redrawn without training:

```bash
for f in fig_e1 fig_e2 fig_e3_e4 fig_e4b fig_e5 fig_e6 fig_reruns fig_e4_final fig_overview; do .venv/bin/python scripts/$f.py; done
```

**Data.** No download: `src/data.py` generates inputs with fixed seeds, following the LoopedWSP code. Training
inputs are drawn fresh inside the training sizes (parity 2–20 bits, chains 1–8 hops, graph 3–12 nodes). Validation is
a fixed set of 1,000 inputs inside those sizes, used only to choose learning rates and checkpoints. Test sets are fixed
by seed (200 inputs per size) and include longer inputs (parity to 512 bits, chains to 60 hops, graph to 48 nodes).

**Settings.**

| | E2 from scratch | E4 from the written weights | E6 state copying |
|---|---|---|---|
| model | pre-LN transformer, width 128, 4 heads, 2 layers (non-looped: 2 or 8), no position encoding | the written network, float64 | E2 Fan model + state head, or the written architecture with fresh weights |
| optimizer | AdamW, wd 0.01, warm-up 1000, cosine, clip 1 | SGD (momentum 0.9) at k · 2(1+0.9)/λ_max, or Adam | AdamW |
| steps, batch | 20k (graph also 60k), batch 64 or 256 | 3000, 64 | 20k, 256 |
| learning rate | swept {1e-4, 3e-4, 1e-3}, chosen on validation | k 0.01–20; Adam 1e-12–1e-4 | swept, 3 values |
| seeds | 3 (Fan parity recipe: 5) | 3 | 3 |

**Compute.** 1,178 runs in total, on single NVIDIA A100 GPUs (NYU HPC, SLURM), about 340 hours of summed run time.
Runs shared each GPU 3–12 at a time, so the GPU time used is roughly a sixth of that. E0, E1, E3 and E5 are
inference only and also run on a laptop CPU. Model checkpoints stay on the cluster and are not in the repository.

## Layout

| Path | What |
|---|---|
| `src/looped.py`, `src/data.py` | PyTorch runner for the written networks; seeded task generators |
| `src/sharpen.py`, `src/evaluate.py` | E1 softening; accuracy and attention statistics |
| `src/models.py`, `src/train.py`, `src/reeval.py` | E2 models, trainer and re-evaluation |
| `src/e3.py` | E3 test-time sharpening |
| `src/warmstart.py`, `src/curvature.py`, `src/e4_control.py` | E4 training from the written weights, curvature, random-change controls |
| `src/e5.py`, `src/e5_probe.py` | E5 failure analysis |
| `src/state_sup.py` | E6 state supervision |
| `scripts/` | One script per experiment, the run grids (`e2_grid.py`), figure scripts (`fig_*.py`), SLURM files (`hpc/`) |
| `results/`, `figures/` | Every run's JSON log and summary tables; all figures |
| `tests/` | Runner vs. original numpy runner, generators, models, training |
| `weights/`, `third_party/` | The three LoopedWSP networks and the original numpy runner (MIT license) |
| `report/` | The report: LaTeX source (`main.tex`, also on Overleaf) and the PDF. Build with `tectonic -X compile report/main.tex` |

## Acknowledgments

The written networks and the numpy runner come from [LoopedWSP](https://mbzuai-oryx.github.io/LoopedWSP/) (MIT
license, `third_party/LOOPEDWSP_LICENSE`). A coding LLM (Claude Code) helped test the code, run the HPC
jobs and thoroughly audit the experiments performed by the author.
