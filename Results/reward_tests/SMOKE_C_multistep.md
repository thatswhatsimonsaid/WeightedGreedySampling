# Test C: multi-step credit (ORACLE: held-out test RMSE)

Datasets: bodyfat, concrete_slump, mpg. Seeds per dataset: bodyfat 20, concrete_slump 20, mpg 20. Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.

## Change in area vs passive, mean over 3 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| multistep_k1 (ORACLE) | -13.52% | -5.69% |
| multistep_k5 (ORACLE) | -13.24% | -5.46% |
| multistep_k10 (ORACLE) | -13.34% | -5.45% |
| multistep_k25 (ORACLE) | -12.59% | -5.36% |
| RandomArm (v2) | -10.95% | -4.02% |
| Fixed w=0.75 | -15.19% | -6.41% |
| best fixed weight | -16.69% | -6.75% |

## Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| multistep_k1 (ORACLE) | RandomArm (v2) | 0 / 0 / 3 | 1 / 0 / 2 |
| multistep_k5 (ORACLE) | RandomArm (v2) | 0 / 0 / 3 | 2 / 0 / 1 |
| multistep_k10 (ORACLE) | RandomArm (v2) | 0 / 0 / 3 | 1 / 0 / 2 |
| multistep_k25 (ORACLE) | RandomArm (v2) | 0 / 0 / 3 | 1 / 0 / 2 |
| multistep_k1 (ORACLE) | Fixed w=0.75 | 0 / 0 / 3 | 0 / 0 / 3 |
| multistep_k5 (ORACLE) | Fixed w=0.75 | 0 / 1 / 2 | 0 / 1 / 2 |
| multistep_k10 (ORACLE) | Fixed w=0.75 | 0 / 1 / 2 | 0 / 1 / 2 |
| multistep_k25 (ORACLE) | Fixed w=0.75 | 0 / 1 / 2 | 0 / 1 / 2 |
| multistep_k1 (ORACLE) | best fixed weight | 0 / 1 / 2 | 0 / 0 / 3 |
| multistep_k5 (ORACLE) | best fixed weight | 0 / 2 / 1 | 0 / 1 / 2 |
| multistep_k10 (ORACLE) | best fixed weight | 0 / 2 / 1 | 0 / 2 / 1 |
| multistep_k25 (ORACLE) | best fixed weight | 0 / 2 / 1 | 0 / 1 / 2 |
| multistep_k5 (ORACLE) | multistep_k1 (ORACLE) | 0 / 0 / 3 | 0 / 1 / 2 |
| multistep_k10 (ORACLE) | multistep_k1 (ORACLE) | 0 / 0 / 3 | 0 / 0 / 3 |
| multistep_k25 (ORACLE) | multistep_k1 (ORACLE) | 0 / 0 / 3 | 0 / 0 / 3 |

## Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | multistep_k1 (ORACLE), 25% | multistep_k1 (ORACLE), full | multistep_k5 (ORACLE), 25% | multistep_k5 (ORACLE), full | multistep_k10 (ORACLE), 25% | multistep_k10 (ORACLE), full | multistep_k25 (ORACLE), 25% | multistep_k25 (ORACLE), full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | -2.34% [-5.73%, +0.44%] tie | -1.02% [-2.42%, +0.25%] tie | -0.42% [-3.64%, +2.95%] tie | +0.00% [-1.22%, +1.19%] tie | -2.46% [-5.33%, +0.34%] tie | -0.97% [-2.31%, +0.41%] tie | -0.90% [-4.21%, +1.70%] tie | -0.81% [-2.44%, +0.57%] tie |
| concrete_slump | -5.02% [-10.54%, +0.25%] tie | -3.70% [-6.43%, -1.12%] better | -5.68% [-12.27%, +0.39%] tie | -3.78% [-6.62%, -1.13%] better | -5.35% [-11.69%, +0.65%] tie | -3.25% [-5.98%, -0.59%] better | -4.89% [-11.06%, +1.10%] tie | -3.43% [-5.80%, -1.12%] better |
| mpg | -1.25% [-3.13%, +0.57%] tie | -0.47% [-1.08%, +0.14%] tie | -1.38% [-3.25%, +0.45%] tie | -0.65% [-1.24%, -0.04%] better | -0.25% [-2.73%, +2.38%] tie | -0.25% [-1.02%, +0.58%] tie | +0.35% [-1.82%, +2.48%] tie | +0.08% [-0.62%, +0.82%] tie |

## Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | multistep_k1 (ORACLE), 25% | multistep_k1 (ORACLE), full | multistep_k5 (ORACLE), 25% | multistep_k5 (ORACLE), full | multistep_k10 (ORACLE), 25% | multistep_k10 (ORACLE), full | multistep_k25 (ORACLE), 25% | multistep_k25 (ORACLE), full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | +0.60% [-1.93%, +2.97%] tie | +0.33% [-0.78%, +1.25%] tie | +2.58% [+0.03%, +5.21%] worse | +1.36% [+0.39%, +2.30%] worse | +0.48% [-3.47%, +4.58%] tie | +0.38% [-1.17%, +1.84%] tie | +2.09% [-1.17%, +5.55%] tie | +0.54% [-1.03%, +2.08%] tie |
| concrete_slump | +3.79% [-0.76%, +9.37%] tie | +1.32% [-0.61%, +3.39%] tie | +3.07% [-3.23%, +9.71%] tie | +1.23% [-1.15%, +3.74%] tie | +3.43% [-2.34%, +9.74%] tie | +1.79% [-0.69%, +4.46%] tie | +3.93% [-1.87%, +10.60%] tie | +1.61% [-0.85%, +4.53%] tie |
| mpg | +1.47% [-0.84%, +3.71%] tie | +0.68% [-0.08%, +1.48%] tie | +1.34% [-0.68%, +3.24%] tie | +0.50% [-0.20%, +1.17%] tie | +2.50% [+0.13%, +4.97%] worse | +0.91% [+0.09%, +1.77%] worse | +3.11% [+0.59%, +5.62%] worse | +1.23% [+0.49%, +1.97%] worse |

## Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | multistep_k1 (ORACLE), 25% | multistep_k1 (ORACLE), full | multistep_k5 (ORACLE), 25% | multistep_k5 (ORACLE), full | multistep_k10 (ORACLE), 25% | multistep_k10 (ORACLE), full | multistep_k25 (ORACLE), 25% | multistep_k25 (ORACLE), full |
|---|---|---|---|---|---|---|---|---|---|---|
| bodyfat | Fixed w=0.75 | Fixed w=1.00 | +0.60% [-1.93%, +2.97%] tie | +0.44% [-0.63%, +1.42%] tie | +2.58% [+0.03%, +5.21%] worse | +1.47% [+0.38%, +2.59%] worse | +0.48% [-3.47%, +4.58%] tie | +0.49% [-0.63%, +1.70%] tie | +2.09% [-1.17%, +5.55%] tie | +0.65% [-0.70%, +2.11%] tie |
| concrete_slump | Fixed w=1.00 | Fixed w=1.00 | +9.64% [+2.71%, +17.27%] worse | +2.34% [-0.90%, +5.56%] tie | +8.88% [+1.62%, +16.61%] worse | +2.25% [-0.49%, +5.16%] tie | +9.26% [+2.60%, +16.62%] worse | +2.81% [+0.34%, +5.45%] worse | +9.78% [+3.06%, +17.73%] worse | +2.63% [-0.55%, +5.92%] tie |
| mpg | Fixed w=0.75 | Fixed w=0.75 | +1.47% [-0.84%, +3.71%] tie | +0.68% [-0.08%, +1.48%] tie | +1.34% [-0.68%, +3.24%] tie | +0.50% [-0.20%, +1.17%] tie | +2.50% [+0.13%, +4.97%] worse | +0.91% [+0.09%, +1.77%] worse | +3.11% [+0.59%, +5.62%] worse | +1.23% [+0.49%, +1.97%] worse |

## Per dataset vs multistep_k1 (ORACLE) (% of reference area [95% CI])

| Dataset | multistep_k5 (ORACLE), 25% | multistep_k5 (ORACLE), full | multistep_k10 (ORACLE), 25% | multistep_k10 (ORACLE), full | multistep_k25 (ORACLE), 25% | multistep_k25 (ORACLE), full |
|---|---|---|---|---|---|---|
| bodyfat | +1.97% [-1.22%, +5.42%] tie | +1.03% [+0.05%, +2.16%] worse | -0.12% [-3.79%, +4.07%] tie | +0.05% [-0.88%, +1.09%] tie | +1.48% [-2.52%, +5.57%] tie | +0.21% [-1.00%, +1.52%] tie |
| concrete_slump | -0.69% [-6.06%, +4.14%] tie | -0.09% [-2.69%, +2.26%] tie | -0.35% [-4.55%, +3.90%] tie | +0.46% [-1.55%, +2.59%] tie | +0.13% [-3.96%, +4.43%] tie | +0.28% [-1.72%, +2.30%] tie |
| mpg | -0.13% [-1.43%, +1.00%] tie | -0.18% [-0.78%, +0.39%] tie | +1.02% [-0.46%, +2.62%] tie | +0.22% [-0.40%, +0.82%] tie | +1.62% [-0.16%, +3.30%] tie | +0.55% [-0.06%, +1.16%] tie |

## Median final pulls, w=0.25 / 0.5 / 0.75 (most-pulled arm)

| Dataset | multistep_k1 (ORACLE) | multistep_k5 (ORACLE) | multistep_k10 (ORACLE) | multistep_k25 (ORACLE) | Best fixed (25%) | Best fixed (full) |
|---|---|---|---|---|---|---|
| bodyfat | 61 / 88 / 80 (w=0.5) | 78.5 / 71 / 75 (w=0.25) | 75 / 57.5 / 98.5 (w=0.75) | 32.5 / 59.5 / 94.5 (w=0.75) | Fixed w=0.75 | Fixed w=1.00 |
| concrete_slump | 30.5 / 33.5 / 26 (w=0.5) | 23.5 / 31 / 38.5 (w=0.75) | 24.5 / 36.5 / 27 (w=0.5) | 31 / 29.5 / 27 (w=0.25) | Fixed w=1.00 | Fixed w=1.00 |
| mpg | 168 / 98 / 107 (w=0.25) | 104 / 109 / 123 (w=0.75) | 125.5 / 128.5 / 103 (w=0.5) | 150 / 84.5 / 82.5 (w=0.25) | Fixed w=0.75 | Fixed w=0.75 |

## Most-pulled arm per seed: share of seeds, w=0.25 / 0.5 / 0.75

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | multistep_k1 (ORACLE) | multistep_k5 (ORACLE) | multistep_k10 (ORACLE) | multistep_k25 (ORACLE) |
|---|---|---|---|---|
| bodyfat | 0.35 / 0.30 / 0.35 | 0.30 / 0.35 / 0.35 | 0.25 / 0.25 / 0.50 | 0.25 / 0.20 / 0.55 |
| concrete_slump | 0.30 / 0.40 / 0.30 | 0.25 / 0.35 / 0.40 | 0.15 / 0.55 / 0.30 | 0.45 / 0.20 / 0.35 |
| mpg | 0.65 / 0.20 / 0.15 | 0.35 / 0.25 / 0.40 | 0.35 / 0.40 / 0.25 | 0.45 / 0.35 / 0.20 |
| Datasets where w=0.75 is the most common most-pulled arm | 0 / 3 | 2 / 3 | 1 / 3 | 1 / 3 |

## Check: multistep_k1 against Step 2 drop_rem (ORACLE)

Runs with identical test-RMSE curve and pull sequence: 60 / 60.
