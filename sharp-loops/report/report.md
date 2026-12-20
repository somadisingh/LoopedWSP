---
title: "Do trained looped transformers keep hand-written algorithms?"
subtitle: "Deep Learning, Fall 2026, Project 3"
---

<div class="authors">

**Author:** [YOUR NAME] (solo project: all work by the author)<br>
**Code:** <https://github.com/somadisingh/LoopedWSP/tree/sharp-loops/sharp-loops>

</div>

<div class="note">

**About the style.** This report uses short sentences and simple words, following the ideas of ASD-STE100
(Simplified Technical English). Each sentence gives one fact. We use a technical word only when no simple word
does the job, and we explain it the first time we use it.

</div>

## 1. Introduction

A *looped transformer* applies the same transformer block again and again. One pass of the block is one *loop*.
More loops give the model more steps of computation. So, in principle, one small model can solve inputs of any size
if it loops more on bigger inputs.

In practice, trained looped transformers do not do this. They learn the input sizes that they see in training.
On bigger inputs they fail. For example, our looped models learn the parity of 20-bit strings perfectly, but they
guess (50%) on 64-bit strings.

The LoopedWSP project (Elsayed et al., 2026) shows that the problem is not the architecture. Its authors did not
train their networks. They (with an LLM) *wrote every weight by hand*, like a program. Their written looped
transformers give exact answers at sizes far larger than any size that they checked. The authors leave an open
question: if training starts from a written network, does training keep the ability to handle bigger inputs, or
does it "wash it out"?

**Our question.** Why do the written networks generalize to longer inputs when trained ones do not? What does
gradient descent do to a written solution?

**Our hypothesis.** The written networks use very large weights. Their attention is *sharp*: each token looks at
exactly one other token. Training on short inputs does not push the weights to stay this sharp. A slightly blurred
attention costs nothing on short inputs, but the error grows over many loops and breaks long inputs.

**Summary of findings.**

1. We reproduce the paper. The written networks are exact at every size that we test (E0).
2. Sharpness is necessary but it is not the full answer. Long inputs break first when we blur the written
   attention (E1). But the real limit is that the written loops need *near-exact internal values* (E6).
3. Looped models trained from scratch with two published recipes do not generalize to longer inputs, as in the
   paper (E2). Test-time sharpening does not fix this (E3).
4. Training from the written weights depends on the task (E4). On *chains* it repairs a damaged network. On
   *parity* and *graph* it lowers the training loss but loses longer inputs. The harm comes from weights that are
   exactly zero in the written network. If we freeze those zeros, graph keeps every size at 100%.

![**Figure 1.** (a) A looped transformer: the same block runs R times. (b) Our experiments.](../figures/overview.png){width=78%}

## 2. Related work

**Looped transformers.** Yang et al. (2024) train looped transformers with *input injection* (the input is added
again at every loop) and a loss over the last loops. Fan et al. (2025) let the number of loops grow with the input
size and report length generalization on parity and other tasks. Bansal et al. (2022) study recurrent networks that
"overthink" (get worse with extra loops).

**Written networks.** Weight-Space Programming (Takehi et al., 2026) writes transformer weights by hand. LoopedWSP
(Elsayed et al., 2026) extends this to looped transformers for long algorithmic tasks. Tracr (Lindner et al., 2023)
compiles programs into transformer weights. Our work asks what gradient training does to such weights.

**Sharp attention.** Veličković et al. (2024) prove that softmax attention spreads out as the input grows, unless
the attention scores also grow. Scalable-Softmax (Nakanishi, 2025) multiplies the scores by log n to fix this. We
test this kind of fix at test time (E3).

## 3. Methods

### 3.1 Tasks and data

We use three of the LoopedWSP tasks. The generators follow the original code, with fixed random seeds.

| Task | Input | Answer | Written network | Train sizes | Test sizes (longer) |
|---|---|---|---|---|---|
| Parity | a bit string | odd or even number of 1s | width 6, n−1 loops | 2–20 bits | 21–512 bits |
| Chains | a list of pointers | the value after n hops | width 10, n loops | 1–8 hops | 12–60 hops |
| Graph | a graph and two nodes | shortest distance, or "unreachable" | width 21, 3 layers, n loops | 3–12 nodes | 16–48 nodes |

**Splits.** Training inputs are generated fresh at each step, inside the train sizes. Validation is a fixed set of
1,000 inputs inside the train sizes. We use it only to choose learning rates and checkpoints. The test sets are
fixed by seed (200 inputs per size), and we use them only for the final numbers.

**Trivial baseline.** For each size we give the accuracy of a fixed answer: 0.5 for parity, and otherwise the most
common answer at that size. On longer inputs this is 0.50 (parity), 0.02 (chains) and 0.61 (graph). Graph needs
care: most large graphs give "unreachable", so a model that always says "unreachable" gets 0.61.

### 3.2 Our implementation

We wrote a PyTorch version of the LoopedWSP runner (`src/looped.py`). It runs batches of mixed sizes, it is
differentiable, and it uses float64 numbers. Tests check that it gives the same outputs as the original numpy
runner (largest relative error: 0 to 1e-37 over 504 inputs per task).

### 3.3 Experiments

| ID | Question | What we change | Seeds |
|---|---|---|---|
| E0 | Does the paper's result hold? | input size | – |
| E1 | Does blur break long inputs first? | divide one weight group by τ = 1 … 100 (no training) | 3 |
| E2 | Do trained models generalize? | 4 model types, equal tuning | 3 (5 for Fan parity) |
| E3 | Does test-time sharpening help? | temperature, log-n scaling, hard attention | 3 |
| E4 | What does training do to a written network? | step size, optimizer, start point, trainable weights | 3 |
| E5 | Why do the trained models fail? | error types, extra loops | – |
| E6 | Does copying the written states help? | extra loss on the written hidden states | 3 |

**E2 models.** All models have width 128 and no position encoding. *Yang*: a 2-layer block, a fixed number of loops,
input injection, loss over the last 3/4 of the loops. *Fan*: the same block, with the number of loops equal to
the written network's rule (for example n loops for n hops). *Non-looped*: a normal transformer with 2 layers (same
number of weights) or 8 layers. **Fairness:** every task and model gets the same sweep (learning rate 1e-4, 3e-4,
1e-3 × batch 64, 256) on seed 0. We choose on validation only. Then we train 3 seeds for 20k steps (60k for a second
graph run). We also run the exact published Fan et al. parity recipe (100k steps, 5 seeds).

**E4 setup.** We start from the written weights and train on the train sizes for 3,000 steps. We use SGD with a
step size set relative to the local stability limit 2/λ_max (λ_max is the largest curvature of the loss), and Adam
with small learning rates. Start points: the written network, its readout scaled ×3 or ×10 (same answers, lower
loss), small random noise added (α = 1e-6 … 1e-2), or blurred (τ = 2, 5). We measure the loss on 4,096 fresh inputs,
because a fixed batch can mislead (see §4.4). **Controls:** for each trained change D, we also apply a random change
of the same size to every tensor (Gaussian, or the entries of D shuffled). If the random change does the same harm,
the gradient direction is not special.

**Compute.** All training ran on the NYU HPC cluster on single A100 GPUs (about 1,200 runs in total). Inference
experiments ran on a laptop CPU.

## 4. Results

### 4.1 E0: reproduction

The written networks score 100% at every size that we test (200 inputs per size): parity up to 512 bits, chains up
to 63 hops, graph up to 64 nodes. Our trained models also fail on longer inputs, as the paper's trained baselines
do (Table 1). **The paper's result holds.**

| | Parity | Chains | Graph |
|---|---|---|---|
| Written network (ours, longer inputs) | 1.00 | 1.00 | 1.00 |
| Trained baseline (LoopedWSP paper) | 0.54 | 0.04 | 0.00 |
| Best trained model (ours, longer inputs) | 0.55 | 0.30 | 0.64 |
| Trivial baseline (ours) | 0.50 | 0.02 | 0.61 |

<p class="cap"><b>Table 1.</b> Accuracy on inputs longer than the train sizes. Graph numbers are near the trivial
baseline because the models answer "unreachable" (§4.2).</p>

### 4.2 E1: blur the written network

We divide one group of weights by a factor τ and measure accuracy at each size (Figure 2). No training is done.

- **Attention, chains and graph:** long inputs break first, and short inputs stay at 100%. At τ = 5, chains keeps
  1.00 inside the train sizes but falls to 0.49 on longer inputs. This is what our hypothesis predicts.
- **Parity attention** is not sensitive to length in this way.
- **MLP weights and embeddings:** τ = 2 breaks every size at once. These weights hold exact thresholds, not
  sharpness.
- **Readout** (a control): τ = 100 changes nothing, because the answer does not change.

But sharpness alone does not explain the breaks. Chains breaks while its attention still puts 99.99% of its
weight on one token. Parity stays perfect with 10% of the attention spread out. The size of the blur matters less
than how the loops amplify it.

![**Figure 2.** E1: accuracy against input size after dividing one weight group by τ (no training). Gray band: sizes the network was checked on. Dashed: trivial baseline.](../figures/e1_accuracy_vs_size.png){width=100%}

### 4.3 E2 and E3: train from scratch

No trained model generalizes far beyond the train sizes (Figure 3, Table 2).

| Longer inputs | Yang | Fan | Non-looped 2 | Non-looped 8 | Trivial |
|---|---|---|---|---|---|
| Parity (21–512 bits) | 0.52 ± 0.04 | 0.48 ± 0.04 | 0.51 ± 0.04 | 0.55 ± 0.01 | 0.50 |
| Chains (12–60 hops) | 0.28 ± 0.02 | 0.21 ± 0.02 | 0.24 ± 0.01 | 0.30 ± 0.01 | 0.02 |
| Graph (16–48 nodes) | 0.63 ± 0.01 | 0.58 ± 0.12 | 0.57 ± 0.16 | 0.64 ± 0.07 | 0.61 |

<p class="cap"><b>Table 2.</b> E2, mean ± standard deviation over 3 seeds, best validation checkpoint.</p>

- **Parity:** every model is at chance from 64 bits up. All 23 recipes that fit validation (≥ 0.995) give
  0.48–0.56 at 64–512 bits. The exact Fan et al. recipe is perfect in the train sizes on 5 of 5 seeds, but at chance
  from 64 bits up. **We do not reproduce their positive parity result in our input format.** One difference
  remains: they read the answer at an extra end token, and we read it at the last bit.
- **Chains:** partial success just past the train sizes (12–16 hops), then 0.
- **Graph:** the accuracy is near the trivial rate because the models say "unreachable" too often. On reachable
  pairs the models score 0 for every distance ≥ 4 after 20k steps. With 3× more training (60k steps), the Fan model
  (loops grow with size) answers distances 4–6 on large graphs (0.55 / 0.29 / 0.16). The other models stay at ≤ 3
  (Appendix, Figure A1). Every model scores 0 from distance 7.
- **Looping gives no clear gain** over a non-looped model of the same size, except Fan on graph with long training.

![**Figure 3.** E2: accuracy against input size. Lines: mean over seeds; bands: min to max. Black: written network.](../figures/e2_accuracy_vs_size_best.png){width=88%}

**E3 (test-time sharpening).** A lower softmax temperature and hard attention break the train sizes (chains 1.00 →
0.03–0.10). Log-n scaling keeps the train sizes but does not help longer inputs (chains 0.21–0.30 → 0.06–0.07;
parity unchanged; graph reachable pairs +0.03 to +0.07). Stopping at the most confident loop (Fan et al.) also does
not help. **Sharper attention at test time does not give length generalization.**

### 4.4 E4: train from the written network

This is the paper's open question. The answer depends on the task (Figure 4).

- **Chains: training repairs.** We blur the written network (τ = 5) and then train. 24-hop accuracy goes from
  0.76 to 1.00 (3 of 3 seeds). After a small random change (α = 1e-5), training repairs 2 of 3 seeds (one seed: 48
  hops 0 → 0.92). Random changes of the same size do not repair (longer inputs 0.17 / 0.14 vs 0.49 trained).
  **The gradient direction does the repair.**
- **Parity: training lowers the loss and loses long inputs.** The fresh-input loss falls 4.5e-5 → 1.7e-5. The train
  sizes stay at 1.00. But 64–512 bits fall to chance (0.48), on 3 of 3 seeds. A random change of the same size does
  the same harm (0.49). So the written parity network is fragile in almost every direction. A better direction
  exists: scaling only the readout by 1.5 lowers the loss 150× and keeps every size at 1.00. Gradient descent does
  not find it.
- **Graph: training lowers the loss and loses long inputs.** With Adam (learning rate 1e-11) the fresh loss falls
  by 16% and longer inputs fall from 1.00 to 0.77. Here a random change of the same size leaves longer inputs at
  0.97. **On graph the gradient direction itself does the harm.**
- **A trap that we found.** In one graph setting the loss on the fixed training batch fell by 20%, but the loss on
  fresh inputs rose from 5.6e-5 to 124–248. We therefore judge every run on 4,096 fresh inputs. The two verdicts
  disagree in only 5 of 410 runs.

![**Figure 4.** E4 controls: longer-input accuracy at the start, after training, and after random changes of the same size (Gaussian, shuffled). Dots: seeds.](../figures/e4_controls.png){width=92%}

**Where is the harm?** We split each trained change into two parts: the part on weights that are *exactly zero* in
the written network, and the part on non-zero weights. 99.95% (parity) and 87% (graph) of the change is on the
zeros. The zeros-only part gives the full loss drop and the full harm. The non-zero part does nothing (Figure 5).
**Training switches on connections that the written network keeps off on purpose.**

![**Figure 5.** E4 dose response: apply a fraction f of the trained change, or a random change of the same size. Top: longer-input accuracy. Bottom: fresh loss ÷ start loss. Markers at the right: zeros-only and non-zeros-only parts.](../figures/e4_dose.png){width=66%}

**Can we train without the harm?** We tried 46 settings (3 seeds each): smaller steps, Adam vs SGD, training only
the readout, freezing the written zeros, and training on longer inputs too (Figure 6).

- **Graph: yes, with a limit.** If we freeze the written zeros, every size stays at 1.00 on 3 of 3 seeds, and the
  loss falls by up to 18%. If we train only the readout, the loss falls by 21% and every size stays at 1.00. Larger
  steps make training blow up suddenly (after 1,000–1,500 smooth steps). Warm-up, gradient clipping and a
  loss-spike guard did not prevent this. Our goal was a 50% loss drop with every size ≥ 0.99. We did not reach it.
- **Parity: no.** Every setting that lowers the loss by more than 9% loses long inputs. The best setting (readout
  only, Adam 1e-4) lowers the loss by 9% and keeps 1.00 up to 256 bits and 0.89 at 512 bits.

![**Figure 6.** E4 tuning: each run is one point. x: fresh-loss reduction. y: worst accuracy over all sizes. Shaded: our goal. Runs at the far left blew up.](../figures/e4_tradeoff.png){width=78%}

### 4.5 E5 and E6: why trained models fail

**E5 (failure cases).** Wrong answers on chains are near the right answer. They are not "stopped following the
chain too early": a wrong answer equals an earlier hop 26–29% of the time, and chance gives 25–27%. Extra loops at
test time (1.5× to 4×) never help chains, and they help parity only from below chance to chance. When a written
network loses long inputs after training, the error comes from the values that the loop computes, not from the
readout.

**E6 (copy the written states).** We train fresh models with an extra loss: match the written network's hidden
state after every loop. This helps a little at the next sizes (graph at 16 nodes: 0.73 → 0.96–0.99 on every seed;
chains at 12 hops: 0.80 → 0.90). It does not help further out (Appendix, Figure A4).

To see why, we add small noise to the written network's state after every loop (Figure 7). The error in the state
stays small, but the accuracy collapses. Parity survives noise of 1e-6 up to 256 bits, but noise of 1e-4 only up to
14 bits. **The written loops need near-exact values.** A small error misleads attention with gains of 1e3–1e5, and
the tolerance shrinks as the input grows. Trained models do not reach this precision.

![**Figure 7.** E6: the written network with noise added after every loop. Top: accuracy. Bottom: final-state error.](../figures/e6_written_noise.png){width=72%}

## 5. Discussion

**Did the results agree with our hypothesis?** In part. Blurred attention does break long inputs first (E1). But
the full answer is *precision*, not only sharpness. The written networks work because their errors stay far below
the small tolerance of their loops. Sharpness is one part of this.

**Did we reproduce the paper?** Yes. The written networks are exact, and trained models fail on longer inputs. We
did not reproduce the positive parity result of Fan et al. in our input format.

**The open question.** Training from a written network does not simply "keep" or "wash out" the solution:

- It repairs damaged chains networks, and random changes do not.
- It washes out parity and graph. The cause is that training moves the weights that the written network keeps at
  exactly zero.
- On graph, freezing those zeros (or training only the readout) keeps every size at 100%. The loss gain is small
  (18–21%), because training becomes unstable at larger steps.

**Limitations.**

- We use three small tasks and one written network per task.
- Most results use 3 seeds. Several E6 learning rates sit at the edge of the sweep.
- Our parity input format differs from Fan et al. in one detail (where we read the answer).
- Graph tests use more nodes, but routes of 8–16 steps are rare in them.
- λ_max estimates for the written networks are very large (up to 1e15) and they are not stable on every seed.

**Lessons learned.**

- Always test against a trivial baseline. Our graph models first looked good. They mostly said "unreachable".
- Judge training on fresh inputs, not on the fixed training batch.
- Random controls of the same size tell you if the gradient direction matters.
- Independent audits found real errors in our first analysis (for example, "kept" runs that never trained).
  We fixed the code and reran every affected experiment. This report gives only the corrected results.

## Acknowledgments

The written networks, their weights and the original runner come from LoopedWSP (MIT license); a copy of the runner
is in `third_party/`. **Use of a coding LLM:** we used Claude Code (Claude Opus 5.5) to help write and test the code,
run the HPC jobs, audit the experiments, make the figures and draft this report. The author checked the code and
the results, and is responsible for them.

## References

- Bansal, A., et al. (2022). End-to-end algorithm synthesis with recurrent networks: logical extrapolation without
  overthinking. *NeurIPS*.
- Elsayed, A., Heakl, A., Shaker, A., Khan, F., Khan, S., and Claude Opus 5.5 (2026). Looped Weight-Space
  Programming: LLM-written transformers for long algorithmic reasoning. Blog post, mbzuai-oryx.github.io/LoopedWSP.
- Fan, Y., Du, Y., Ramchandran, K., and Lee, K. (2025). Looped transformers for length generalization. *ICLR*.
- Lindner, D., et al. (2023). Tracr: compiled transformers as a laboratory for interpretability. *NeurIPS*.
- Nakanishi, K. M. (2025). Scalable-Softmax is superior for attention. arXiv:2501.19399.
- Takehi, R., Teoh, J., Zhang, M., and Khattab, O. (2026). Weight-Space Programming. Blog post, MIT CSAIL.
- Veličković, P., et al. (2024). Softmax is not enough (for sharp out-of-distribution). arXiv:2410.01104.
- Yang, L., Lee, K., Nowak, R., and Papailiopoulos, D. (2024). Looped transformers are better at learning learning
  algorithms. *ICLR*. arXiv:2311.12424.

<div class="appendix">

## Appendix: more figures

![**Figure A1.** E2 graph, 60k steps: accuracy on large graphs by true distance. Only the Fan model passes distance 3.](../figures/e2_graph_by_distance.png){width=80%}

![**Figure A2.** E3: test-time sharpening of the E2 models.](../figures/e3_test_time_sharpening.png){width=95%}

![**Figure A3.** E2: the exact Fan et al. parity recipe, 5 seeds.](../figures/e2_fan_parity.png){width=70%}

![**Figure A4.** E6: fresh models trained with the written states as extra targets.](../figures/e6_accuracy_vs_size.png){width=95%}

![**Figure A5.** E5: error types on chains, with a chance baseline.](../figures/e5_error_types.png){width=85%}

![**Figure A6.** E5: accuracy with extra loops at test time.](../figures/e5_overthinking.png){width=85%}

</div>
