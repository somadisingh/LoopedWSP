# Graph E2 trained 3x longer (grid e2g) vs the 20k-step models

60k steps, batch 256, whole size range from step 10k, lr chosen per arm on seed-0 validation (accuracy, then loss) from {1e-3, 3e-3}; best.pt by (val accuracy, -val loss). Mean over 3 seeds; reachable = queries with a path, balanced = mean of reachable and unreachable accuracy.

| arm | steps | lr | in range: acc / reachable / balanced | longer: acc / reachable / unreachable / balanced |
|---|---|---|---|---|
| yang | 20k | 0.001 | 0.886 / 0.852 / 0.896 | 0.625 / 0.227 / 0.878 / 0.552 |
| yang | 60k | 0.003 | 0.844 / 0.795 / 0.859 | 0.717 / 0.290 / 0.987 / 0.638 |
| fan | 20k | 0.001 | 0.891 / 0.862 / 0.900 | 0.576 / 0.237 / 0.790 / 0.514 |
| fan | 60k | 0.001 | 0.979 / 0.973 / 0.981 | 0.665 / 0.513 / 0.761 / 0.637 |
| nonlooped | 20k | 0.0003 | 0.854 / 0.808 / 0.869 | 0.567 / 0.174 / 0.816 / 0.495 |
| nonlooped | 60k | 0.001 | 0.908 / 0.882 / 0.916 | 0.674 / 0.215 / 0.966 / 0.590 |
| nonlooped8 | 20k | 0.001 | 0.916 / 0.891 / 0.924 | 0.644 / 0.257 / 0.889 / 0.573 |
| nonlooped8 | 60k | 0.001 | 0.964 / 0.956 / 0.967 | 0.594 / 0.393 / 0.721 / 0.557 |

Longer-input trivial rate (fixed answer): 0.618

