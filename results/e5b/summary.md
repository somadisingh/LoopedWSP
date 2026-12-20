# E5 summary

## Overthinking: accuracy at multiples of the written loop count R (mean over seeds)

| task | arm | size | R | 0.5R | 0.75R | 1R | 1.5R | 2R | 4R | best |
|---|---|---|---|---|---|---|---|---|---|---|
| parity | yang | 20 | 20 | 0.89 | 1.00 | 1.00 | 1.00 | 0.99 | 0.99 | 1.00 at 0.75R |
| parity | yang | 32 | 32 | 0.59 | 0.69 | 0.69 | 0.68 | 0.68 | 0.69 | 0.69 at 0.72R |
| parity | yang | 64 | 64 | 0.50 | 0.53 | 0.52 | 0.52 | 0.54 | 0.53 | 0.55 at 0.80R |
| parity | fan | 20 | 20 | 0.59 | 0.70 | 1.00 | 0.65 | 0.65 | 0.65 | 1.00 at 1.00R |
| parity | fan | 32 | 32 | 0.60 | 0.58 | 0.45 | 0.54 | 0.57 | 0.54 | 0.73 at 1.03R |
| parity | fan | 64 | 64 | 0.52 | 0.50 | 0.50 | 0.50 | 0.50 | 0.50 | 0.58 at 0.31R |
| chains | yang | 8 | 10 | 0.99 | 0.99 | 0.99 | 0.99 | 0.96 | 0.64 | 1.00 at 0.30R |
| chains | yang | 12 | 14 | 0.90 | 0.89 | 0.88 | 0.84 | 0.75 | 0.39 | 0.90 at 0.36R |
| chains | yang | 16 | 18 | 0.51 | 0.48 | 0.44 | 0.32 | 0.24 | 0.12 | 0.52 at 0.22R |
| chains | yang | 24 | 26 | 0.16 | 0.12 | 0.10 | 0.05 | 0.05 | 0.03 | 0.21 at 0.12R |
| chains | fan | 8 | 10 | 0.63 | 0.94 | 0.98 | 0.85 | 0.59 | 0.17 | 0.98 at 1.00R |
| chains | fan | 12 | 14 | 0.56 | 0.69 | 0.80 | 0.60 | 0.39 | 0.10 | 0.80 at 1.07R |
| chains | fan | 16 | 18 | 0.35 | 0.40 | 0.36 | 0.23 | 0.17 | 0.05 | 0.40 at 0.78R |
| chains | fan | 24 | 26 | 0.12 | 0.10 | 0.10 | 0.05 | 0.03 | 0.01 | 0.13 at 0.27R |
| graph | yang | 12 | 31 | 0.77 | 0.77 | 0.77 | 0.76 | 0.77 | 0.76 | 0.77 at 0.45R |
| graph | yang | 16 | 41 | 0.80 | 0.81 | 0.81 | 0.81 | 0.80 | 0.80 | 0.81 at 1.05R |
| graph | yang | 24 | 60 | 0.71 | 0.72 | 0.72 | 0.72 | 0.71 | 0.70 | 0.72 at 0.83R |
| graph | fan | 12 | 31 | 0.75 | 0.78 | 0.79 | 0.76 | 0.77 | 0.70 | 0.80 at 0.81R |
| graph | fan | 16 | 41 | 0.76 | 0.77 | 0.77 | 0.78 | 0.76 | 0.68 | 0.79 at 1.24R |
| graph | fan | 24 | 60 | 0.72 | 0.73 | 0.72 | 0.69 | 0.66 | 0.55 | 0.75 at 0.88R |

Accuracy at exactly R-2 .. R+2 loops, per seed (seed 0/1/2), and the best accuracy at 1.5R or more loops minus the accuracy at R (> 0: extra loops help that seed):

| task | arm | size | R-2 | R-1 | R | R+1 | R+2 | best at >= 1.5R minus at R |
|---|---|---|---|---|---|---|---|---|
| parity | yang | 20 | 0.99/1.00/1.00 | 0.99/1.00/1.00 | 0.99/1.00/1.00 | 0.99/1.00/1.00 | 0.99/1.00/1.00 | +0.00/+0.00/+0.00 |
| parity | yang | 32 | 0.49/0.59/0.98 | 0.49/0.59/0.98 | 0.50/0.59/0.98 | 0.50/0.59/0.98 | 0.50/0.59/0.98 | +0.00/+0.00/+0.00 |
| parity | yang | 64 | 0.53/0.50/0.54 | 0.52/0.50/0.52 | 0.52/0.50/0.54 | 0.52/0.50/0.54 | 0.52/0.50/0.55 | +0.02/+0.00/+0.05 |
| parity | fan | 20 | 0.05/1.00/0.02 | 0.51/1.00/0.29 | 1.00/1.00/1.00 | 0.97/1.00/0.72 | 0.00/1.00/0.01 | -0.42/+0.00/-0.36 |
| parity | fan | 32 | 0.35/0.61/0.40 | 0.07/0.61/0.21 | 0.29/0.60/0.47 | 0.98/0.56/0.64 | 0.98/0.57/0.58 | +0.21/+0.14/+0.02 |
| parity | fan | 64 | 0.50/0.50/0.50 | 0.50/0.50/0.50 | 0.50/0.50/0.50 | 0.50/0.50/0.50 | 0.50/0.50/0.50 | +0.00/+0.00/+0.00 |
| chains | yang | 8 | 0.97/0.99/1.00 | 0.98/0.99/1.00 | 0.98/0.99/1.00 | 0.98/0.99/1.00 | 0.98/0.99/1.00 | +0.00/+0.00/+0.00 |
| chains | yang | 12 | 0.90/0.86/0.89 | 0.89/0.86/0.89 | 0.88/0.88/0.89 | 0.88/0.89/0.90 | 0.85/0.88/0.90 | -0.07/-0.03/-0.03 |
| chains | yang | 16 | 0.59/0.39/0.44 | 0.57/0.39/0.44 | 0.53/0.38/0.42 | 0.50/0.39/0.39 | 0.48/0.36/0.40 | -0.13/-0.13/-0.11 |
| chains | yang | 24 | 0.16/0.09/0.08 | 0.16/0.09/0.08 | 0.15/0.08/0.07 | 0.13/0.08/0.07 | 0.12/0.08/0.07 | -0.08/-0.03/-0.02 |
| chains | fan | 8 | 0.98/0.87/0.96 | 1.00/0.92/0.98 | 1.00/0.96/0.99 | 0.99/0.98/0.98 | 0.98/0.94/0.99 | -0.21/-0.15/-0.05 |
| chains | fan | 12 | 0.85/0.63/0.79 | 0.85/0.71/0.82 | 0.82/0.73/0.84 | 0.81/0.75/0.83 | 0.77/0.79/0.82 | -0.27/-0.14/-0.17 |
| chains | fan | 16 | 0.43/0.31/0.40 | 0.41/0.32/0.37 | 0.41/0.30/0.36 | 0.39/0.30/0.37 | 0.35/0.29/0.36 | -0.22/-0.13/-0.03 |
| chains | fan | 24 | 0.09/0.08/0.11 | 0.09/0.08/0.11 | 0.09/0.08/0.12 | 0.08/0.09/0.13 | 0.06/0.08/0.13 | -0.07/-0.04/-0.03 |
| graph | yang | 12 | 0.80/0.73/0.77 | 0.80/0.73/0.77 | 0.80/0.72/0.77 | 0.80/0.71/0.77 | 0.80/0.71/0.77 | +0.01/+0.00/+0.04 |
| graph | yang | 16 | 0.84/0.74/0.85 | 0.84/0.74/0.85 | 0.84/0.74/0.85 | 0.83/0.75/0.85 | 0.84/0.75/0.85 | +0.01/+0.01/+0.00 |
| graph | yang | 24 | 0.71/0.75/0.69 | 0.71/0.75/0.69 | 0.71/0.75/0.69 | 0.71/0.75/0.69 | 0.71/0.75/0.69 | +0.00/+0.02/+0.02 |
| graph | fan | 12 | 0.80/0.81/0.77 | 0.79/0.81/0.76 | 0.79/0.81/0.76 | 0.79/0.81/0.76 | 0.79/0.81/0.76 | +0.01/-0.03/-0.03 |
| graph | fan | 16 | 0.80/0.78/0.74 | 0.80/0.78/0.74 | 0.80/0.78/0.74 | 0.80/0.78/0.74 | 0.80/0.78/0.74 | +0.00/+0.02/+0.01 |
| graph | fan | 24 | 0.76/0.68/0.72 | 0.76/0.68/0.72 | 0.76/0.68/0.72 | 0.76/0.69/0.72 | 0.76/0.69/0.72 | +0.00/-0.04/-0.01 |

## Attention sharpness (answer row, sharpest head; mean over seeds)

| task | model | size | max weight | normalised entropy |
|---|---|---|---|---|
| parity | yang | 20 | 0.847 | 0.137 |
| parity | yang | 32 | 0.814 | 0.163 |
| parity | yang | 64 | 0.788 | 0.148 |
| parity | fan | 20 | 0.553 | 0.389 |
| parity | fan | 32 | 0.507 | 0.418 |
| parity | fan | 64 | 0.492 | 0.429 |
| parity | nonlooped | 20 | 0.920 | 0.065 |
| parity | nonlooped | 32 | 0.870 | 0.077 |
| parity | nonlooped | 64 | 0.883 | 0.082 |
| parity | nonlooped8 | 20 | 1.000 | 0.000 |
| parity | nonlooped8 | 32 | 1.000 | 0.000 |
| parity | nonlooped8 | 64 | 1.000 | 0.000 |
| parity | written | 20 | 1.000 | 0.000 |
| parity | written | 32 | 1.000 | 0.000 |
| parity | written | 64 | 1.000 | 0.000 |
| parity | written, per layer | 20 | L0 1.00 | L0 0.00 |
| parity | written, per layer | 32 | L0 1.00 | L0 0.00 |
| parity | written, per layer | 64 | L0 1.00 | L0 0.00 |
| chains | yang | 8 | 0.270 | 0.886 |
| chains | yang | 12 | 0.202 | 0.913 |
| chains | yang | 16 | 0.177 | 0.920 |
| chains | fan | 8 | 0.255 | 0.890 |
| chains | fan | 12 | 0.197 | 0.909 |
| chains | fan | 16 | 0.165 | 0.915 |
| chains | nonlooped | 8 | 0.622 | 0.511 |
| chains | nonlooped | 12 | 0.553 | 0.560 |
| chains | nonlooped | 16 | 0.461 | 0.643 |
| chains | nonlooped8 | 8 | 0.667 | 0.507 |
| chains | nonlooped8 | 12 | 0.597 | 0.528 |
| chains | nonlooped8 | 16 | 0.529 | 0.576 |
| chains | written | 8 | 1.000 | 0.000 |
| chains | written | 12 | 1.000 | 0.000 |
| chains | written | 16 | 1.000 | 0.000 |
| chains | written, per layer | 8 | L0 1.00 | L0 0.00 |
| chains | written, per layer | 12 | L0 1.00 | L0 0.00 |
| chains | written, per layer | 16 | L0 1.00 | L0 0.00 |
| graph | yang | 12 | 0.790 | 0.212 |
| graph | yang | 16 | 0.743 | 0.249 |
| graph | yang | 24 | 0.686 | 0.292 |
| graph | fan | 12 | 0.721 | 0.257 |
| graph | fan | 16 | 0.649 | 0.321 |
| graph | fan | 24 | 0.520 | 0.418 |
| graph | nonlooped | 12 | 0.689 | 0.240 |
| graph | nonlooped | 16 | 0.664 | 0.267 |
| graph | nonlooped | 24 | 0.485 | 0.413 |
| graph | nonlooped8 | 12 | 0.916 | 0.078 |
| graph | nonlooped8 | 16 | 0.910 | 0.083 |
| graph | nonlooped8 | 24 | 0.873 | 0.123 |
| graph | written | 12 | 1.000 | 0.000 |
| graph | written | 16 | 1.000 | 0.000 |
| graph | written | 24 | 1.000 | 0.000 |
| graph | written, per layer | 12 | L0 1.00, L1 0.50, L2 1.00 | L0 0.00, L1 0.24, L2 0.00 |
| graph | written, per layer | 16 | L0 1.00, L1 0.51, L2 1.00 | L0 0.00, L1 0.22, L2 0.00 |
| graph | written, per layer | 24 | L0 1.00, L1 0.51, L2 1.00 | L0 0.00, L1 0.20, L2 0.00 |

## Error types on longer inputs (fraction of all longer inputs, pooled over sizes and seeds)

| chains arm | error rate | value of an earlier hop | within 3 of the answer | other value |
|---|---|---|---|---|
| yang | 0.76 | 0.20 | 0.09 | 0.47 |
| fan | 0.79 | 0.23 | 0.11 | 0.45 |
| nonlooped | 0.77 | 0.21 | 0.10 | 0.46 |
| nonlooped8 | 0.71 | 0.25 | 0.11 | 0.35 |

| graph arm | error rate | said unreachable (is reachable) | gave a distance (is unreachable) | distance too short | distance too long |
|---|---|---|---|---|---|
| yang | 0.32 | 0.20 | 0.06 | 0.05 | 0.02 |
| fan | 0.40 | 0.18 | 0.12 | 0.08 | 0.02 |
| nonlooped | 0.40 | 0.19 | 0.11 | 0.07 | 0.02 |
| nonlooped8 | 0.31 | 0.18 | 0.05 | 0.05 | 0.03 |

### Chains: is 'value of an earlier hop' more common than chance?

Share of wrong answers that equal some earlier value of the chain, against the share expected if the wrong answer were drawn at random (excluding the correct answer) from 0-99, or from the range of values in that chain, and the offset-matched rate: the share expected if every wrong answer were target + an offset drawn from the arm's own pool of (wrong - target) offsets, i.e. the same closeness to the target but no link to the chain (the right null: wrong answers sit near the target, and so do earlier hops).

| arm | wrong answers | observed | chance (0-99) | chance (chain range) | offset-matched |
|---|---|---|---|---|---|
| yang | 1361 | 0.260 | 0.242 | 0.563 | 0.251 |
| fan | 1416 | 0.290 | 0.237 | 0.558 | 0.271 |
| nonlooped | 1380 | 0.270 | 0.241 | 0.563 | 0.276 |
| nonlooped8 | 1286 | 0.344 | 0.248 | 0.569 | 0.329 |

### Graph: accuracy on longer inputs by true answer (distance; 64 = unreachable), pooled

| arm | d=1 | d=2 | d=3 | d=4 | d=5 | d=6 | d=7 | d=8 | d=9 | d=10 | d=11 | d=12 | unreachable |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| yang | 0.85 (102) | 0.56 (117) | 0.20 (117) | 0.00 (69) | 0.00 (63) | 0.00 (27) | 0.00 (30) | 0.00 (15) | 0.00 (15) | 0.00 (9) | 0.00 (6) | 0.00 (3) | 0.91 (927) |
| fan | 0.78 (102) | 0.49 (117) | 0.15 (117) | 0.00 (69) | 0.00 (63) | 0.00 (27) | 0.00 (30) | 0.00 (15) | 0.00 (15) | 0.00 (9) | 0.00 (6) | 0.00 (3) | 0.80 (927) |
| nonlooped | 0.68 (102) | 0.50 (117) | 0.10 (117) | 0.00 (69) | 0.00 (63) | 0.00 (27) | 0.00 (30) | 0.00 (15) | 0.00 (15) | 0.00 (9) | 0.00 (6) | 0.00 (3) | 0.83 (927) |
| nonlooped8 | 0.84 (102) | 0.56 (117) | 0.22 (117) | 0.04 (69) | 0.00 (63) | 0.04 (27) | 0.03 (30) | 0.00 (15) | 0.00 (15) | 0.00 (9) | 0.00 (6) | 0.00 (3) | 0.91 (927) |

## E4 state drift and where the answer margin moved (mean over probe sizes and seeds)

flips from states / readout: share of inputs whose logit gap the change in the hidden state alone / the change in the readout weights alone would push below 0 (src/e5_probe.py).

| task | start | seeds | dims kept | probe accuracy | flips from states | flips from readout | median state part / written gap | median readout part / written gap |
|---|---|---|---|---|---|---|---|---|
| chains | exact_r10_adam1e-10 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0044 | 0.0014 |
| chains | exact_r10_adam1e-11 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0011 | 0.00043 |
| chains | exact_r10_adam1e-4 | 3 | 0.24 | 0.01 | 0.76 | 0.24 | 24 | 23 |
| chains | exact_r10_adam1e-5 | 3 | 0.50 | 0.01 | 0.68 | 0.16 | 1.6 | 0.95 |
| chains | exact_r10_adam1e-6 | 3 | 0.50 | 0.01 | 0.31 | 0.28 | 1 | 0.7 |
| chains | exact_r10_adam1e-7 | 3 | 0.50 | 0.02 | 0.73 | 0.15 | 1.6 | 0.16 |
| chains | exact_r10_adam1e-8 | 3 | 0.90 | 0.63 | 0.35 | 0.00 | 0.8 | 0.036 |
| chains | exact_r10_adam1e-9 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.12 | 0.0083 |
| chains | exact_r10_sgd_k0.01 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00015 | 5.5e-12 |
| chains | exact_r10_sgd_k0.1 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0004 | 5.4e-11 |
| chains | exact_r10_sgd_k0.3 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00052 | 1.7e-10 |
| chains | exact_r10_sgd_k0.3_shrink1e-4 | 3 | 0.23 | 0.01 | 0.99 | 0.00 | 1.2 | 0.26 |
| chains | exact_r10_sgd_k0.3_shrink1e-5 | 3 | 0.61 | 0.00 | 1.00 | 0.00 | 1.9 | 0.03 |
| chains | exact_r10_sgd_k0.3_shrink1e-6 | 3 | 0.57 | 0.00 | 1.00 | 0.00 | 1.9 | 0.003 |
| chains | exact_r10_sgd_k0.6 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00078 | 3.3e-10 |
| chains | exact_r10_sgd_k0.9 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00063 | 5e-10 |
| chains | exact_r10_sgd_k1.2 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00067 | 6.6e-10 |
| chains | exact_r10_sgd_k2 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0013 | 1.1e-09 |
| chains | exact_r10_sgd_k20 | 3 | 0.00 | 0.00 | 0.33 | 0.00 | 1.3e+93 | 2.8e+10 |
| chains | exact_r10_sgd_k5 | 3 | 0.27 | 0.00 | 0.66 | 0.00 | 2.8 | 2.4e-06 |
| chains | exact_r1_adam1e-10 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.011 | 0.017 |
| chains | exact_r1_adam1e-11 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0091 | 0.0047 |
| chains | exact_r1_adam1e-4 | 3 | 0.27 | 0.01 | 0.54 | 0.47 | 50 | 50 |
| chains | exact_r1_adam1e-5 | 3 | 0.47 | 0.00 | 0.50 | 0.37 | 4.1 | 4.2 |
| chains | exact_r1_adam1e-6 | 3 | 0.60 | 0.01 | 0.38 | 0.29 | 1.2 | 1.1 |
| chains | exact_r1_adam1e-7 | 3 | 0.60 | 0.01 | 0.19 | 0.38 | 0.9 | 0.9 |
| chains | exact_r1_adam1e-8 | 3 | 1.00 | 0.65 | 0.34 | 0.00 | 0.83 | 0.13 |
| chains | exact_r1_adam1e-9 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.14 | 0.031 |
| chains | exact_r1_sgd_k0.01 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0018 | 4.7e-09 |
| chains | exact_r1_sgd_k0.1 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0053 | 4.8e-08 |
| chains | exact_r1_sgd_k0.3 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0067 | 1.4e-07 |
| chains | exact_r1_sgd_k0.6 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0093 | 2.7e-07 |
| chains | exact_r1_sgd_k0.9 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0069 | 4.2e-07 |
| chains | exact_r1_sgd_k1.2 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0066 | 5.7e-07 |
| chains | exact_r1_sgd_k2 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.016 | 9.6e-07 |
| chains | exact_r1_sgd_k20 | 3 | 0.70 | 0.00 | 1.00 | 0.00 | 2 | 1.3e-05 |
| chains | exact_r1_sgd_k5 | 3 | 0.77 | 0.04 | 0.96 | 0.00 | 2 | 3.2e-06 |
| chains | exact_r3_sgd_k0.01 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00058 | 2e-10 |
| chains | exact_r3_sgd_k0.1 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0014 | 2e-09 |
| chains | exact_r3_sgd_k0.3 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0018 | 6.1e-09 |
| chains | exact_r3_sgd_k0.6 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0027 | 1.2e-08 |
| chains | exact_r3_sgd_k0.9 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.002 | 1.8e-08 |
| chains | exact_r3_sgd_k1.2 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0024 | 2.3e-08 |
| chains | exact_r3_sgd_k2 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.0044 | 4e-08 |
| chains | exact_r3_sgd_k20 | 3 | 0.70 | 0.00 | 1.00 | 0.00 | 2 | 4.8e-06 |
| chains | exact_r3_sgd_k5 | 3 | 0.70 | 0.00 | 1.00 | 0.00 | 2 | 8.8e-07 |
| chains | mult1e-1_r10_sgd_k0.3 | 3 | 0.07 | 0.00 | 0.32 | 0.06 | 2.2 | 6.9e+43 |
| chains | mult1e-2_r10_sgd_k0.3 | 3 | 0.62 | 0.00 | 1.00 | 0.00 | 2 | 0.018 |
| chains | mult1e-3_r10_sgd_k0.3 | 3 | 0.80 | 0.02 | 0.94 | 0.08 | 2 | 0.03 |
| chains | mult1e-4_r10_sgd_k0.3 | 3 | 0.81 | 0.28 | 0.64 | 0.10 | 1.4 | 0.14 |
| chains | mult1e-5_r10_sgd_k0.3 | 3 | 0.90 | 0.66 | 0.34 | 0.00 | 0.81 | 0.019 |
| chains | mult1e-6_r10_sgd_k0.3 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.012 | 0.0034 |
| chains | soft2_r10_adam1e-6 | 3 | 0.44 | 0.01 | 0.23 | 0.32 | 0.92 | 0.62 |
| chains | soft2_r10_adam1e-8 | 3 | 0.93 | 0.85 | 0.14 | 0.00 | 0.51 | 0.039 |
| chains | soft2_r10_sgd_k0.3 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00055 | 2.1e-10 |
| chains | soft2_r10_sgd_k0.9 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00051 | 6.7e-10 |
| chains | soft5_r10_adam1e-6 | 3 | 0.38 | 0.01 | 0.35 | 0.17 | 1.5 | 0.44 |
| chains | soft5_r10_adam1e-8 | 3 | 0.93 | 0.47 | 0.52 | 0.00 | 1.1 | 0.034 |
| chains | soft5_r10_sgd_k0.3 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.1 | 2e-10 |
| chains | soft5_r10_sgd_k0.9 | 3 | 0.42 | 0.01 | 0.99 | 0.00 | 4.3 | 7.3e-07 |
| graph | exact_r10_adam1e-10 | 3 | 0.90 | 0.62 | 0.38 | 0.00 | 0.67 | 2.8e-05 |
| graph | exact_r10_adam1e-11 | 3 | 0.98 | 0.96 | 0.04 | 0.00 | 7.3e-05 | 0.00015 |
| graph | exact_r10_adam1e-4 | 3 | 0.13 | 0.43 | 0.40 | 0.06 | 0.96 | 0.14 |
| graph | exact_r10_adam1e-5 | 3 | 0.19 | 0.48 | 0.43 | 0.04 | 0.98 | 0.039 |
| graph | exact_r10_adam1e-6 | 3 | 0.71 | 0.31 | 0.59 | 0.04 | 1.1 | 0.023 |
| graph | exact_r10_adam1e-7 | 3 | 0.81 | 0.51 | 0.48 | 0.02 | 1.6 | 0.0014 |
| graph | exact_r10_adam1e-8 | 3 | 0.81 | 0.50 | 0.49 | 0.01 | 14 | 0.003 |
| graph | exact_r10_adam1e-9 | 3 | 0.87 | 0.25 | 0.74 | 0.07 | 2 | 0.00045 |
| graph | exact_r10_sgd_k0.01 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 1.9e-07 | 1.2e-08 |
| graph | exact_r10_sgd_k0.1 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 6.9e-06 | 1.2e-07 |
| graph | exact_r10_sgd_k0.3 | 3 | 0.00 | 0.00 | 0.33 | 0.15 | 1.9e+100 | 9.6e+131 |
| graph | exact_r10_sgd_k0.3_shrink1e-4 | 3 | 0.00 | 0.00 | 0.00 | 0.00 | nan | 0.0003 |
| graph | exact_r10_sgd_k0.3_shrink1e-5 | 3 | 0.00 | 0.00 | 0.00 | 0.00 | nan | 6e-05 |
| graph | exact_r10_sgd_k0.3_shrink1e-6 | 3 | 0.00 | 0.00 | 0.00 | 0.84 | nan | 1.6e+63 |
| graph | exact_r10_sgd_k0.6 | 3 | 0.00 | 0.18 | 0.15 | 0.16 | 3e+145 | 5.2e+77 |
| graph | exact_r10_sgd_k0.9 | 3 | 0.00 | 0.00 | 0.00 | 0.19 | nan | 8.6e+59 |
| graph | exact_r10_sgd_k1.2 | 3 | 0.00 | 0.00 | 0.00 | 0.31 | nan | 1e+39 |
| graph | exact_r10_sgd_k2 | 3 | 0.00 | 0.05 | 0.04 | 0.00 | nan | 3.4e-06 |
| graph | exact_r10_sgd_k20 | 3 | 0.00 | 0.05 | 0.12 | 0.13 | nan | 2e+69 |
| graph | exact_r10_sgd_k5 | 3 | 0.00 | 0.00 | 0.00 | 0.37 | nan | 1.3e+73 |
| graph | exact_r1_adam1e-10 | 3 | 0.90 | 0.59 | 0.41 | 0.00 | 0.67 | 0.0013 |
| graph | exact_r1_adam1e-11 | 3 | 0.98 | 0.96 | 0.04 | 0.00 | 0.0001 | 0.0014 |
| graph | exact_r1_adam1e-4 | 3 | 0.10 | 0.39 | 0.36 | 0.57 | 1.7 | 1.9 |
| graph | exact_r1_adam1e-5 | 3 | 0.25 | 0.49 | 0.41 | 0.03 | 0.87 | 0.26 |
| graph | exact_r1_adam1e-6 | 3 | 0.65 | 0.33 | 0.44 | 0.07 | 0.97 | 0.015 |
| graph | exact_r1_adam1e-7 | 3 | 0.81 | 0.52 | 0.49 | 0.02 | 2.5 | 0.0068 |
| graph | exact_r1_adam1e-8 | 3 | 0.81 | 0.54 | 0.45 | 0.01 | 14 | 0.029 |
| graph | exact_r1_adam1e-9 | 3 | 0.86 | 0.40 | 0.56 | 0.12 | 0.88 | 0.0059 |
| graph | exact_r1_sgd_k0.01 | 3 | 0.00 | 0.08 | 0.09 | 0.19 | nan | 2.8e+02 |
| graph | exact_r1_sgd_k0.1 | 3 | 0.00 | 0.19 | 0.15 | 0.17 | 1.8e+99 | 1e+10 |
| graph | exact_r1_sgd_k0.3 | 3 | 0.00 | 0.19 | 0.15 | 0.23 | 1.1e+110 | 4.4e+68 |
| graph | exact_r1_sgd_k0.6 | 3 | 0.00 | 0.00 | 0.33 | 0.00 | 1.2e+44 | 4.3e-05 |
| graph | exact_r1_sgd_k0.9 | 3 | 0.00 | 0.11 | 0.11 | 0.19 | nan | 6e+57 |
| graph | exact_r1_sgd_k1.2 | 3 | 0.00 | 0.00 | 0.00 | 0.57 | nan | 1.2e+87 |
| graph | exact_r1_sgd_k2 | 3 | 0.00 | 0.24 | 0.23 | 0.00 | nan | 1.6e-06 |
| graph | exact_r1_sgd_k20 | 3 | 0.00 | 0.00 | 0.00 | 0.42 | nan | 4.5e+120 |
| graph | exact_r1_sgd_k5 | 3 | 0.00 | 0.06 | 0.05 | 0.30 | nan | 9.6e+10 |
| graph | exact_r3_sgd_k0.01 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 7.5e-06 | 4.6e-07 |
| graph | exact_r3_sgd_k0.1 | 3 | 0.00 | 0.00 | 0.00 | 0.59 | nan | 1.1e+63 |
| graph | exact_r3_sgd_k0.3 | 3 | 0.00 | 0.06 | 0.05 | 0.00 | nan | 7.1e-07 |
| graph | exact_r3_sgd_k0.6 | 3 | 0.00 | 0.00 | 0.00 | 0.24 | nan | 1.4e+119 |
| graph | exact_r3_sgd_k0.9 | 3 | 0.00 | 0.04 | 0.09 | 0.33 | nan | 5.3e+93 |
| graph | exact_r3_sgd_k1.2 | 3 | 0.00 | 0.10 | 0.23 | 0.30 | 4.8e+104 | 1.8e+07 |
| graph | exact_r3_sgd_k2 | 3 | 0.00 | 0.00 | 0.00 | 0.41 | nan | 4.3e+93 |
| graph | exact_r3_sgd_k20 | 3 | 0.00 | 0.00 | 0.00 | 0.14 | nan | 1e+35 |
| graph | exact_r3_sgd_k5 | 3 | 0.00 | 0.00 | 0.00 | 0.19 | nan | 5.9e+42 |
| graph | mult1e-1_r10_sgd_k0.3 | 3 | 0.44 | 0.42 | 0.50 | 0.12 | 6.9e+02 | 0.07 |
| graph | mult1e-2_r10_sgd_k0.3 | 3 | 0.43 | 0.14 | 0.37 | 0.40 | 1.2 | 1e+08 |
| graph | mult1e-3_r10_sgd_k0.3 | 3 | 0.40 | 0.29 | 0.31 | 0.23 | 1 | 0.28 |
| graph | mult1e-4_r10_sgd_k0.3 | 3 | 0.31 | 0.26 | 0.38 | 0.13 | 1.5 | 0.056 |
| graph | mult1e-5_r10_sgd_k0.3 | 3 | 0.17 | 0.21 | 0.46 | 0.09 | 1.1e+144 | 0.13 |
| graph | mult1e-6_r10_sgd_k0.3 | 3 | 0.00 | 0.00 | 0.00 | 0.00 | nan | 0.00089 |
| graph | soft10_r10_adam1e-6 | 3 | 0.52 | 0.14 | 0.79 | 0.11 | 7.5 | 0.035 |
| graph | soft10_r10_adam1e-8 | 3 | 0.83 | 0.38 | 0.58 | 0.03 | 11 | 0.012 |
| graph | soft10_r10_sgd_k0.3 | 3 | 0.81 | 0.18 | 0.82 | 0.00 | 1.4 | 7.8e-12 |
| graph | soft10_r10_sgd_k0.9 | 3 | 0.38 | 0.23 | 0.44 | 0.00 | 1.1 | 0.00029 |
| graph | soft2_r10_adam1e-6 | 3 | 0.71 | 0.27 | 0.62 | 0.10 | 1 | 0.0029 |
| graph | soft2_r10_adam1e-8 | 3 | 0.81 | 0.50 | 0.49 | 0.02 | 13 | 0.0031 |
| graph | soft2_r10_sgd_k0.3 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 2.4e-05 | 3.8e-07 |
| graph | soft2_r10_sgd_k0.9 | 3 | 0.00 | 0.00 | 0.00 | 0.00 | nan | 2.9e-06 |
| parity | exact_r10_adam1e-10 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 8.7e-05 | 4.9e-07 |
| parity | exact_r10_adam1e-11 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 8.6e-06 | 5.2e-08 |
| parity | exact_r10_adam1e-4 | 3 | 0.11 | 0.53 | 0.47 | 0.00 | 0.84 | 0.032 |
| parity | exact_r10_adam1e-5 | 3 | 0.35 | 0.48 | 0.51 | 0.00 | 1.4 | 0.068 |
| parity | exact_r10_adam1e-6 | 3 | 0.61 | 0.48 | 0.51 | 0.00 | 2.1 | 0.054 |
| parity | exact_r10_adam1e-7 | 3 | 0.59 | 0.48 | 0.51 | 0.00 | 1.4 | 0.032 |
| parity | exact_r10_adam1e-8 | 3 | 0.67 | 0.52 | 0.48 | 0.00 | 0.69 | 0.0016 |
| parity | exact_r10_adam1e-9 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 0.00095 | 4.5e-06 |
| parity | exact_r10_sgd_k0.01 | 3 | 0.83 | 0.82 | 0.18 | 0.00 | 0.42 | 0.011 |
| parity | exact_r10_sgd_k0.1 | 3 | 0.74 | 0.63 | 0.38 | 0.00 | 2.1 | 0.024 |
| parity | exact_r10_sgd_k0.3 | 3 | 0.24 | 0.58 | 0.12 | 0.33 | 3.6 | 3.9e+123 |
| parity | exact_r10_sgd_k0.3_shrink1e-4 | 3 | 0.00 | 0.52 | 0.12 | 0.51 | nan | 2.3e+21 |
| parity | exact_r10_sgd_k0.3_shrink1e-5 | 3 | 0.00 | 0.54 | 0.00 | 0.47 | nan | 7.4e+70 |
| parity | exact_r10_sgd_k0.3_shrink1e-6 | 3 | 0.48 | 0.62 | 0.23 | 0.15 | 3.5 | 1.2e+06 |
| parity | exact_r10_sgd_k0.6 | 3 | 0.00 | 0.54 | 0.05 | 0.44 | nan | 4.9e+26 |
| parity | exact_r10_sgd_k0.9 | 3 | 0.00 | 0.54 | 0.05 | 0.49 | nan | 1.7e+44 |
| parity | exact_r10_sgd_k1.2 | 3 | 0.00 | 0.54 | 0.00 | 0.51 | nan | 1.7e+35 |
| parity | exact_r10_sgd_k2 | 3 | 0.00 | 0.54 | 0.00 | 0.46 | nan | 8.9e+110 |
| parity | exact_r10_sgd_k20 | 3 | 0.00 | 0.54 | 0.00 | 0.53 | nan | 9.7e+12 |
| parity | exact_r10_sgd_k5 | 3 | 0.00 | 0.54 | 0.00 | 0.46 | nan | 3.7e+105 |
| parity | exact_r1_adam1e-10 | 3 | 0.89 | 0.69 | 0.31 | 0.00 | 0.00088 | 5.2e-06 |
| parity | exact_r1_adam1e-11 | 3 | 1.00 | 1.00 | 0.00 | 0.00 | 8.6e-06 | 5.2e-07 |
| parity | exact_r1_adam1e-4 | 3 | 0.11 | 0.51 | 0.42 | 0.06 | 0.45 | 0.31 |
| parity | exact_r1_adam1e-5 | 3 | 0.33 | 0.49 | 0.50 | 0.17 | 1.6 | 0.59 |
| parity | exact_r1_adam1e-6 | 3 | 0.61 | 0.50 | 0.48 | 0.12 | 1.2 | 0.51 |
| parity | exact_r1_adam1e-7 | 3 | 0.61 | 0.51 | 0.49 | 0.00 | 0.82 | 0.31 |
| parity | exact_r1_adam1e-8 | 3 | 0.70 | 0.50 | 0.50 | 0.00 | 0.83 | 0.017 |
| parity | exact_r1_adam1e-9 | 3 | 0.72 | 0.50 | 0.50 | 0.00 | 0.89 | 0.00068 |
| parity | exact_r1_sgd_k0.01 | 3 | 0.50 | 0.66 | 0.36 | 0.31 | 6.8 | 3.4 |
| parity | exact_r1_sgd_k0.1 | 3 | 0.26 | 0.49 | 0.49 | 0.51 | 44 | 21 |
| parity | exact_r1_sgd_k0.3 | 3 | 0.15 | 0.52 | 0.32 | 0.51 | 32 | 2e+06 |
| parity | exact_r1_sgd_k0.6 | 3 | 0.13 | 0.54 | 0.49 | 0.51 | 75 | 67 |
| parity | exact_r1_sgd_k0.9 | 3 | 0.02 | 0.53 | 0.51 | 0.49 | 2.4e+02 | 1e+02 |
| parity | exact_r1_sgd_k1.2 | 3 | 0.04 | 0.50 | 0.46 | 0.54 | 1.3e+02 | 1.3e+02 |
| parity | exact_r1_sgd_k2 | 3 | 0.04 | 0.52 | 0.46 | 0.54 | 30 | 18 |
| parity | exact_r1_sgd_k20 | 3 | 0.00 | 0.54 | 0.15 | 0.52 | 1.2e+02 | 6.3e+09 |
| parity | exact_r1_sgd_k5 | 3 | 0.00 | 0.51 | 0.30 | 0.54 | 3.5e+02 | 3.3e+105 |
| parity | exact_r3_sgd_k0.01 | 3 | 0.69 | 0.70 | 0.31 | 0.00 | 2.3 | 0.29 |
| parity | exact_r3_sgd_k0.1 | 3 | 0.17 | 0.49 | 0.47 | 0.35 | 12 | 3.7 |
| parity | exact_r3_sgd_k0.3 | 3 | 0.30 | 0.53 | 0.48 | 0.51 | 14 | 9.3 |
| parity | exact_r3_sgd_k0.6 | 3 | 0.06 | 0.53 | 0.48 | 0.33 | 40 | 13 |
| parity | exact_r3_sgd_k0.9 | 3 | 0.17 | 0.51 | 0.49 | 0.51 | 36 | 21 |
| parity | exact_r3_sgd_k1.2 | 3 | 0.11 | 0.49 | 0.49 | 0.51 | 34 | 28 |
| parity | exact_r3_sgd_k2 | 3 | 0.02 | 0.50 | 0.32 | 0.51 | 29 | 5.1e+06 |
| parity | exact_r3_sgd_k20 | 3 | 0.00 | 0.53 | 0.15 | 0.49 | 14 | 3.3e+149 |
| parity | exact_r3_sgd_k5 | 3 | 0.13 | 0.53 | 0.49 | 0.51 | 34 | 37 |
| parity | mult1e-1_r10_sgd_k0.3 | 3 | 0.20 | 0.51 | 0.47 | 0.24 | 28 | 4.2 |
| parity | mult1e-2_r10_sgd_k0.3 | 3 | 0.37 | 0.49 | 0.36 | 0.21 | 11 | 9.6e+59 |
| parity | mult1e-3_r10_sgd_k0.3 | 3 | 0.33 | 0.50 | 0.39 | 0.15 | 9.4 | 10 |
| parity | mult1e-4_r10_sgd_k0.3 | 3 | 0.00 | 0.54 | 0.00 | 0.49 | nan | 1.6e+57 |
| parity | mult1e-5_r10_sgd_k0.3 | 3 | 0.00 | 0.54 | 0.00 | 0.51 | nan | 2e+57 |
| parity | mult1e-6_r10_sgd_k0.3 | 3 | 0.00 | 0.54 | 0.00 | 0.51 | nan | 2e+42 |
| parity | soft2_r10_adam1e-6 | 3 | 0.59 | 0.48 | 0.51 | 0.00 | 2.1 | 0.057 |
| parity | soft2_r10_adam1e-8 | 3 | 0.69 | 0.45 | 0.55 | 0.00 | 1.4 | 0.0012 |
| parity | soft2_r10_sgd_k0.3 | 3 | 0.00 | 0.54 | 0.00 | 0.49 | nan | 2.7e+84 |
| parity | soft2_r10_sgd_k0.9 | 3 | 0.00 | 0.54 | 0.05 | 0.54 | nan | 4.4e+146 |
| parity | soft50_r10_adam1e-6 | 3 | 0.50 | 0.48 | 0.51 | 0.00 | 3.5 | 0.13 |
| parity | soft50_r10_adam1e-8 | 3 | 0.67 | 0.53 | 0.46 | 0.00 | 0.78 | 0.0019 |
| parity | soft50_r10_sgd_k0.3 | 3 | 0.63 | 0.46 | 0.54 | 0.00 | 4 | 0.01 |
| parity | soft50_r10_sgd_k0.9 | 3 | 0.67 | 0.46 | 0.54 | 0.00 | 4.6 | 0.034 |

