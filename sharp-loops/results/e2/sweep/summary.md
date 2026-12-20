Equal sweep (seed 0, 20000 steps): best in-distribution validation accuracy per recipe; chosen = rule in scripts/e2_grid.py:select_recipes (best, ties within 0.005 to the original recipe bs 256 / first-pass lr, then batch 256, then smaller lr). No out-of-distribution data is used.

| task | arm | bs64_lr1e-4 | bs64_lr3e-4 | bs64_lr1e-3 | bs256_lr1e-4 | bs256_lr3e-4 | bs256_lr1e-3 | chosen |
|---|---|---|---|---|---|---|---|---|
| graph | yang | 0.809 | 0.813 | 0.728 | 0.857 | 0.888 | 0.920 | bs 256, lr 1e-3 |
| graph | fan | 0.815 | 0.806 | 0.807 | 0.860 | 0.893 | 0.922 | bs 256, lr 1e-3 |
| graph | nonlooped | 0.822 | 0.845 | 0.840 | 0.879 | 0.879 | 0.880 | bs 256, lr 3e-4 |
| graph | nonlooped8 | 0.856 | 0.865 | 0.861 | 0.874 | 0.903 | 0.925 | bs 256, lr 1e-3 |
| parity | yang | 1.000 | 1.000 | 0.626 | 1.000 | 1.000 | 1.000 | bs 256, lr 1e-3 |
| parity | fan | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | bs 256, lr 1e-3 |
| parity | nonlooped | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | bs 256, lr 1e-3 |
| parity | nonlooped8 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | bs 256, lr 1e-3 |
| chains | yang | 0.982 | 0.996 | 0.997 | 0.991 | 0.998 | 0.999 | bs 256, lr 3e-4 |
| chains | fan | 0.985 | 0.997 | 0.992 | 0.998 | 0.998 | 0.996 | bs 256, lr 3e-4 |
| chains | nonlooped | 0.977 | 0.993 | 0.995 | 0.992 | 0.997 | 0.999 | bs 256, lr 3e-4 |
| chains | nonlooped8 | 0.987 | 0.993 | 0.995 | 0.991 | 0.997 | 0.998 | bs 256, lr 3e-4 |
