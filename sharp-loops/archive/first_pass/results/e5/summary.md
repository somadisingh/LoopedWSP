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
| graph | yang | 12 | 31 | 0.75 | 0.75 | 0.76 | 0.76 | 0.76 | 0.76 | 0.77 at 2.58R |
| graph | yang | 16 | 41 | 0.82 | 0.83 | 0.82 | 0.81 | 0.81 | 0.80 | 0.83 at 0.37R |
| graph | yang | 24 | 60 | 0.73 | 0.73 | 0.72 | 0.72 | 0.73 | 0.73 | 0.73 at 1.98R |
| graph | fan | 12 | 31 | 0.70 | 0.74 | 0.77 | 0.76 | 0.76 | 0.66 | 0.77 at 1.29R |
| graph | fan | 16 | 41 | 0.77 | 0.79 | 0.81 | 0.79 | 0.77 | 0.65 | 0.81 at 1.00R |
| graph | fan | 24 | 60 | 0.69 | 0.70 | 0.71 | 0.71 | 0.69 | 0.48 | 0.72 at 1.20R |

## Attention sharpness (sharpest layer; mean over seeds)

| task | model | size | max weight | normalised entropy |
|---|---|---|---|---|
| parity | yang | 20 | 0.753 | 0.268 |
| parity | yang | 32 | 0.692 | 0.300 |
| parity | yang | 64 | 0.611 | 0.342 |
| parity | fan | 20 | 0.582 | 0.452 |
| parity | fan | 32 | 0.490 | 0.514 |
| parity | fan | 64 | 0.346 | 0.631 |
| parity | nonlooped | 20 | 0.792 | 0.232 |
| parity | nonlooped | 32 | 0.798 | 0.194 |
| parity | nonlooped | 64 | 0.743 | 0.205 |
| parity | nonlooped8 | 20 | 0.954 | 0.062 |
| parity | nonlooped8 | 32 | 0.964 | 0.046 |
| parity | nonlooped8 | 64 | 0.956 | 0.043 |
| parity | written | 20 | 1.000 | 0.000 |
| parity | written | 32 | 1.000 | 0.000 |
| parity | written | 64 | 1.000 | 0.000 |
| chains | yang | 8 | 0.192 | 0.946 |
| chains | yang | 12 | 0.138 | 0.961 |
| chains | yang | 16 | 0.108 | 0.969 |
| chains | fan | 8 | 0.197 | 0.938 |
| chains | fan | 12 | 0.142 | 0.953 |
| chains | fan | 16 | 0.111 | 0.961 |
| chains | nonlooped | 8 | 0.277 | 0.864 |
| chains | nonlooped | 12 | 0.198 | 0.901 |
| chains | nonlooped | 16 | 0.143 | 0.934 |
| chains | nonlooped8 | 8 | 0.351 | 0.796 |
| chains | nonlooped8 | 12 | 0.287 | 0.826 |
| chains | nonlooped8 | 16 | 0.238 | 0.851 |
| chains | written | 8 | 1.000 | 0.000 |
| chains | written | 12 | 1.000 | 0.000 |
| chains | written | 16 | 1.000 | 0.000 |
| graph | yang | 12 | 0.157 | 0.859 |
| graph | yang | 16 | 0.113 | 0.888 |
| graph | yang | 24 | 0.073 | 0.912 |
| graph | fan | 12 | 0.255 | 0.766 |
| graph | fan | 16 | 0.227 | 0.781 |
| graph | fan | 24 | 0.201 | 0.792 |
| graph | nonlooped | 12 | 0.185 | 0.812 |
| graph | nonlooped | 16 | 0.138 | 0.847 |
| graph | nonlooped | 24 | 0.077 | 0.896 |
| graph | nonlooped8 | 12 | 0.271 | 0.743 |
| graph | nonlooped8 | 16 | 0.237 | 0.768 |
| graph | nonlooped8 | 24 | 0.190 | 0.810 |
| graph | written | 12 | 1.000 | 0.000 |
| graph | written | 16 | 1.000 | 0.000 |
| graph | written | 24 | 1.000 | 0.000 |

## Error types on longer inputs (fraction of all longer inputs, pooled over sizes and seeds)

| chains arm | error rate | value of an earlier hop | within 3 of the answer | other value |
|---|---|---|---|---|
| yang | 0.76 | 0.20 | 0.09 | 0.47 |
| fan | 0.79 | 0.23 | 0.11 | 0.45 |
| nonlooped | 0.77 | 0.21 | 0.10 | 0.46 |
| nonlooped8 | 0.71 | 0.25 | 0.11 | 0.35 |

| graph arm | error rate | said unreachable (is reachable) | gave a distance (is unreachable) | distance too short | distance too long |
|---|---|---|---|---|---|
| yang | 0.47 | 0.13 | 0.20 | 0.11 | 0.03 |
| fan | 0.40 | 0.13 | 0.14 | 0.11 | 0.02 |
| nonlooped | 0.40 | 0.19 | 0.11 | 0.07 | 0.02 |
| nonlooped8 | 0.51 | 0.12 | 0.24 | 0.13 | 0.02 |

## E4 state drift (fraction of state dimensions kept, mean over probe sizes and seeds)

| task | start | seeds | dims kept | probe accuracy |
|---|---|---|---|---|
| chains | a0_r1_c0.1 | 3 | 1.00 | 1.00 |
| chains | a0_r1_c0.3 | 3 | 1.00 | 1.00 |
| chains | a0_r1_c1 | 3 | 1.00 | 1.00 |
| chains | a0_r1_c10 | 3 | 0.73 | 0.00 |
| chains | a0_r1_c3 | 3 | 1.00 | 1.00 |
| chains | a0_r30_c0.1 | 3 | 1.00 | 1.00 |
| chains | a0_r30_c0.3 | 3 | 1.00 | 1.00 |
| chains | a0_r30_c1 | 3 | 1.00 | 1.00 |
| chains | a0_r30_c10 | 3 | 0.00 | 0.00 |
| chains | a0_r30_c3 | 3 | 1.00 | 1.00 |
| chains | a1e-2_r30_c0.3 | 3 | 0.00 | 0.01 |
| chains | a1e-3_r30_c0.3 | 3 | 0.00 | 0.00 |
| chains | a1e-4_r30_c0.3 | 3 | 0.00 | 0.00 |
| chains | a1e-5_r30_c0.3 | 3 | 0.44 | 0.00 |
| chains | a1e-6_r30_c0.3 | 3 | 0.53 | 0.00 |
| chains | soft2_r30_c0.3 | 3 | 1.00 | 1.00 |
| chains | soft5_r30_c0.3 | 3 | 0.00 | 0.00 |
| graph | a0_r1_c0.1 | 3 | 0.00 | 0.00 |
| graph | a0_r1_c0.3 | 3 | 0.00 | 0.00 |
| graph | a0_r1_c1 | 3 | 0.00 | 0.11 |
| graph | a0_r1_c10 | 3 | 0.00 | 0.06 |
| graph | a0_r1_c3 | 3 | 0.00 | 0.02 |
| graph | a0_r30_c0.1 | 3 | 1.00 | 1.00 |
| graph | a0_r30_c0.3 | 3 | 1.00 | 1.00 |
| graph | a0_r30_c1 | 3 | 1.00 | 1.00 |
| graph | a0_r30_c10 | 3 | 0.00 | 0.00 |
| graph | a0_r30_c3 | 3 | 0.99 | 0.97 |
| graph | a1e-2_r30_c0.3 | 3 | 0.00 | 0.03 |
| graph | a1e-3_r30_c0.3 | 3 | 0.00 | 0.19 |
| graph | a1e-4_r30_c0.3 | 3 | 0.51 | 0.54 |
| graph | a1e-5_r30_c0.3 | 3 | 0.59 | 0.36 |
| graph | a1e-6_r30_c0.3 | 3 | 0.61 | 0.21 |
| graph | soft2_r30_c0.3 | 3 | 1.00 | 1.00 |
| graph | soft5_r30_c0.3 | 3 | 0.99 | 0.99 |
| parity | a0_r1_c0.1 | 3 | 0.44 | 0.49 |
| parity | a0_r1_c0.3 | 3 | 0.26 | 0.52 |
| parity | a0_r1_c1 | 3 | 0.28 | 0.52 |
| parity | a0_r1_c10 | 3 | 0.06 | 0.53 |
| parity | a0_r1_c3 | 3 | 0.11 | 0.50 |
| parity | a0_r30_c0.1 | 3 | 1.00 | 1.00 |
| parity | a0_r30_c0.3 | 3 | 1.00 | 1.00 |
| parity | a0_r30_c1 | 3 | 1.00 | 1.00 |
| parity | a0_r30_c10 | 3 | 1.00 | 1.00 |
| parity | a0_r30_c3 | 3 | 1.00 | 1.00 |
| parity | a1e-2_r30_c0.3 | 3 | 0.00 | 0.51 |
| parity | a1e-3_r30_c0.3 | 3 | 0.02 | 0.50 |
| parity | a1e-4_r30_c0.3 | 3 | 0.00 | 0.54 |
| parity | a1e-5_r30_c0.3 | 3 | 0.00 | 0.54 |
| parity | a1e-6_r30_c0.3 | 3 | 0.00 | 0.54 |
| parity | soft2_r30_c0.3 | 3 | 1.00 | 1.00 |
| parity | soft5_r30_c0.3 | 3 | 1.00 | 1.00 |

