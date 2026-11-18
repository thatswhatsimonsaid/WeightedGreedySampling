# Level-reward test, Step 1 (ORACLE: reward from held-out test RMSE)

Datasets: bodyfat, concrete_slump, mpg. Seeds 0-19, paired with the v2 runs. level_bc and drop_rem use a baseline built from v2 random-arm runs on the same dataset.

## Checks

Arm-level: per run and arm, mean credited reward vs mean pull round (pooled over seeds). Round-level: every credited reward vs its pull round.

| Dataset | Form | Runs | Arm-level r | p | Round-level r | p | Median bonus/spread at r25 | Runs within x10 |
|---|---|---|---|---|---|---|---|---|
| bodyfat | drop | 20 | +0.876 | 5.3e-20 | -0.067 | 7.8e-06 | 1.12 | 20 / 20 |
| bodyfat | level | 20 | +0.816 | 1.9e-15 | +0.471 | 6.2e-245 | 0.675 | 20 / 20 |
| bodyfat | level_bc | 20 | +0.809 | 5.1e-15 | -0.094 | 3.1e-10 | 1.24 | 20 / 20 |
| bodyfat | drop_rem | 20 | +0.783 | 1.5e-13 | +0.021 | 0.17 | 1.12 | 20 / 20 |
| concrete_slump | drop | 20 | +0.680 | 2.2e-09 | -0.013 | 0.59 | 0.635 | 20 / 20 |
| concrete_slump | level | 20 | +0.591 | 6.8e-07 | +0.380 | 3.6e-62 | 0.561 | 20 / 20 |
| concrete_slump | level_bc | 20 | +0.607 | 2.7e-07 | +0.011 | 0.64 | 1.45 | 20 / 20 |
| concrete_slump | drop_rem | 20 | +0.710 | 2.1e-10 | -0.004 | 0.88 | 1.06 | 19 / 20 |
| mpg | drop | 20 | +0.767 | 9.1e-13 | -0.040 | 0.0008 | 0.671 | 20 / 20 |
| mpg | level | 20 | +0.730 | 3.5e-11 | +0.320 | 5.7e-165 | 0.557 | 20 / 20 |
| mpg | level_bc | 20 | +0.729 | 4e-11 | -0.016 | 0.19 | 0.888 | 20 / 20 |
| mpg | drop_rem | 20 | +0.786 | 1.1e-13 | -0.005 | 0.68 | 0.927 | 20 / 20 |

## Results (negative = lower area)

| Dataset | Form | vs passive, 25% | vs passive, full | vs random arm, 25% [95% CI] | vs random arm, full [95% CI] | Median final pulls (w=0.25 / 0.5 / 0.75) | Best fixed (25%) | Best fixed (full) |
|---|---|---|---|---|---|---|---|---|
| bodyfat | drop | -20.58% | -7.50% | -1.89% [-5.02%, +1.21%] tie | -0.73% [-2.12%, +0.69%] tie | 65.5 / 64 / 95 | Fixed w=0.75 | Fixed w=1.00 |
| bodyfat | level | -19.35% | -6.84% | -0.37% [-3.08%, +2.31%] tie | -0.01% [-1.23%, +1.18%] tie | 3.5 / 4 / 9 | Fixed w=0.75 | Fixed w=1.00 |
| bodyfat | level_bc | -19.83% | -7.47% | -0.95% [-3.79%, +1.85%] tie | -0.69% [-1.95%, +0.57%] tie | 43.5 / 55 / 68 | Fixed w=0.75 | Fixed w=1.00 |
| bodyfat | drop_rem | -20.95% | -7.77% | -2.34% [-5.73%, +0.44%] tie | -1.02% [-2.42%, +0.25%] tie | 61 / 88 / 80 | Fixed w=0.75 | Fixed w=1.00 |
| bodyfat | RandomArm (v2) | -19.06% | -6.83% | — | — | — | Fixed w=0.75 | Fixed w=1.00 |
| concrete_slump | drop | -10.98% | -5.25% | -3.73% [-9.19%, +1.78%] tie | -2.45% [-5.24%, +0.18%] tie | 19 / 30 / 33.5 | Fixed w=1.00 | Fixed w=1.00 |
| concrete_slump | level | -12.66% | -6.32% | -5.56% [-11.59%, +0.01%] tie | -3.56% [-6.76%, -0.65%] better | 2 / 7.5 / 44.5 | Fixed w=1.00 | Fixed w=1.00 |
| concrete_slump | level_bc | -13.83% | -7.16% | -6.82% [-13.80%, -0.40%] better | -4.42% [-7.64%, -1.47%] better | 18 / 20.5 / 49 | Fixed w=1.00 | Fixed w=1.00 |
| concrete_slump | drop_rem | -12.16% | -6.46% | -5.02% [-10.54%, +0.25%] tie | -3.70% [-6.43%, -1.12%] better | 30.5 / 33.5 / 26 | Fixed w=1.00 | Fixed w=1.00 |
| concrete_slump | RandomArm (v2) | -7.52% | -2.87% | — | — | — | Fixed w=1.00 | Fixed w=1.00 |
| mpg | drop | -7.02% | -2.84% | -0.82% [-2.99%, +1.42%] tie | -0.48% [-1.17%, +0.21%] tie | 169.5 / 81.5 / 143 | Fixed w=0.75 | Fixed w=0.75 |
| mpg | level | -6.63% | -2.80% | -0.40% [-2.26%, +1.46%] tie | -0.44% [-1.10%, +0.21%] tie | 3.5 / 174 / 3 | Fixed w=0.75 | Fixed w=0.75 |
| mpg | level_bc | -7.53% | -3.04% | -1.36% [-3.31%, +0.44%] tie | -0.69% [-1.30%, -0.10%] better | 78.5 / 101 / 107.5 | Fixed w=0.75 | Fixed w=0.75 |
| mpg | drop_rem | -7.43% | -2.82% | -1.25% [-3.13%, +0.57%] tie | -0.47% [-1.08%, +0.14%] tie | 168 / 98 / 107 | Fixed w=0.75 | Fixed w=0.75 |
| mpg | RandomArm (v2) | -6.26% | -2.36% | — | — | — | Fixed w=0.75 | Fixed w=0.75 |
