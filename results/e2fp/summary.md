# Fan et al. (ICLR 2025) parity recipe on our token format (grid fanp)

1-layer block, width 256, 64 heads, batch 64, AdamW lr 1e-4 constant until the curriculum (one length every 500 steps) reaches 20 bits, then cosine to 0; 100k steps; EMA 0.9999; loops = n; checkpoint by (val accuracy, -val loss). Deviation: the answer is read at the last bit, not at an end-of-query token.

| seed | ckpt | in range | 32 | 64 | 128 | 256 | 512 | max-confidence, 64-512 |
|---|---|---|---|---|---|---|---|---|
| 0 | best | 1.00 | 0.07 | 0.39 | 0.53 | 0.44 | 0.57 | 0.52 |
| 0 | last | 1.00 | 0.10 | 0.39 | 0.50 | 0.45 | 0.57 | 0.52 |
| 1 | best | 1.00 | 0.09 | 0.49 | 0.56 | 0.40 | 0.57 | 0.52 |
| 1 | last | 1.00 | 0.81 | 0.41 | 0.53 | 0.43 | 0.55 | 0.52 |
| 2 | best | 1.00 | 0.05 | 0.40 | 0.51 | 0.47 | 0.54 | 0.52 |
| 2 | last | 1.00 | 0.21 | 0.40 | 0.50 | 0.43 | 0.57 | 0.52 |
| 3 | best | 1.00 | 0.01 | 0.41 | 0.50 | 0.44 | 0.57 | 0.48 |
| 3 | last | 1.00 | 0.94 | 0.47 | 0.53 | 0.45 | 0.58 | 0.50 |
| 4 | best | 1.00 | 0.56 | 0.63 | 0.45 | 0.53 | 0.47 | 0.50 |
| 4 | last | 1.00 | 0.55 | 0.56 | 0.49 | 0.62 | 0.46 | 0.46 |
