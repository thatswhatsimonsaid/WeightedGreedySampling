# Level-reward test, Step 2

level_bc and drop_rem use a round-matched baseline built from v2 random-arm runs on the same dataset. ORACLE rows take the reward from held-out test RMSE.

## Change in area vs passive, mean over 13 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| level_bc (ORACLE) | -6.55% | -2.51% |
| drop_rem (ORACLE) | -6.38% | -2.45% |
| MAB (std) | -6.20% | -2.36% |
| RandomArm (v2) | -6.16% | -2.33% |
| best fixed weight | -8.66% | -3.27% |

## Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| level_bc (ORACLE) | RandomArm (v2) | 1 / 0 / 12 | 2 / 0 / 11 |
| drop_rem (ORACLE) | RandomArm (v2) | 2 / 0 / 11 | 1 / 0 / 12 |
| level_bc (ORACLE) | best fixed weight | 0 / 9 / 4 | 1 / 6 / 6 |
| drop_rem (ORACLE) | best fixed weight | 0 / 11 / 2 | 1 / 7 / 5 |
| level_bc (ORACLE) | drop_rem (ORACLE) | 1 / 2 / 10 | 2 / 1 / 10 |

## Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | level_bc (ORACLE), 25% | level_bc (ORACLE), full | drop_rem (ORACLE), 25% | drop_rem (ORACLE), full |
|---|---|---|---|---|
| beer | -0.34% [-1.45%, +0.79%] tie | -0.12% [-0.54%, +0.30%] tie | +0.06% [-1.11%, +1.20%] tie | -0.05% [-0.50%, +0.39%] tie |
| bodyfat | -0.92% [-2.40%, +0.60%] tie | -0.48% [-1.10%, +0.15%] tie | +0.60% [-1.34%, +2.68%] tie | +0.34% [-0.52%, +1.29%] tie |
| concrete_cs | -0.19% [-2.94%, +2.53%] tie | -0.08% [-1.33%, +1.18%] tie | -0.64% [-3.25%, +1.93%] tie | -0.60% [-1.85%, +0.65%] tie |
| concrete_flow | -2.13% [-4.25%, -0.08%] better | -0.56% [-1.60%, +0.45%] tie | -2.20% [-4.35%, -0.13%] better | -0.73% [-1.74%, +0.26%] tie |
| concrete_slump | -1.57% [-4.50%, +1.35%] tie | -0.93% [-2.23%, +0.34%] tie | -1.89% [-4.61%, +0.83%] tie | -0.84% [-2.07%, +0.37%] tie |
| dgp_three_regime | -0.08% [-0.59%, +0.41%] tie | -0.05% [-0.19%, +0.08%] tie | -0.65% [-1.15%, -0.16%] better | -0.21% [-0.35%, -0.07%] better |
| dgp_two_regime | -0.05% [-0.49%, +0.39%] tie | -0.00% [-0.14%, +0.13%] tie | +0.09% [-0.41%, +0.65%] tie | +0.05% [-0.11%, +0.22%] tie |
| housing | -0.98% [-2.36%, +0.34%] tie | -0.56% [-1.08%, -0.08%] better | +0.58% [-0.64%, +1.80%] tie | -0.01% [-0.45%, +0.45%] tie |
| mpg | -0.70% [-1.60%, +0.17%] tie | -0.29% [-0.59%, -0.00%] better | -0.26% [-1.14%, +0.61%] tie | +0.01% [-0.31%, +0.34%] tie |
| no2 | +0.36% [-0.55%, +1.32%] tie | +0.15% [-0.17%, +0.47%] tie | +0.28% [-0.69%, +1.22%] tie | +0.06% [-0.31%, +0.42%] tie |
| pm10 | +0.28% [-0.45%, +1.03%] tie | +0.14% [-0.13%, +0.41%] tie | +0.56% [-0.17%, +1.27%] tie | +0.25% [-0.02%, +0.52%] tie |
| qsar | +0.50% [-0.20%, +1.21%] tie | +0.21% [-0.07%, +0.51%] tie | -0.28% [-0.97%, +0.42%] tie | +0.04% [-0.24%, +0.31%] tie |
| yacht | +0.15% [-1.26%, +1.56%] tie | +0.05% [-0.53%, +0.63%] tie | +0.66% [-0.85%, +2.12%] tie | -0.00% [-0.62%, +0.60%] tie |

## Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | level_bc (ORACLE), 25% | level_bc (ORACLE), full | drop_rem (ORACLE), 25% | drop_rem (ORACLE), full |
|---|---|---|---|---|---|---|
| beer | Fixed w=0.25 | Fixed w=0.25 | +0.58% [-0.56%, +1.66%] tie | +0.33% [-0.12%, +0.78%] tie | +0.98% [-0.14%, +2.11%] tie | +0.40% [-0.03%, +0.83%] tie |
| bodyfat | Fixed w=0.75 | Fixed w=0.75 | +0.63% [-0.88%, +2.10%] tie | +0.35% [-0.29%, +0.95%] tie | +2.17% [+0.63%, +3.73%] worse | +1.18% [+0.42%, +1.96%] worse |
| concrete_cs | Fixed w=1.00 | Fixed w=1.00 | +7.02% [+4.14%, +9.94%] worse | +3.46% [+2.20%, +4.75%] worse | +6.54% [+3.43%, +9.61%] worse | +2.92% [+1.61%, +4.23%] worse |
| concrete_flow | Fixed w=1.00 | Fixed w=1.00 | +5.40% [+2.42%, +8.41%] worse | +2.07% [+0.87%, +3.31%] worse | +5.32% [+2.04%, +8.65%] worse | +1.89% [+0.49%, +3.39%] worse |
| concrete_slump | Fixed w=1.00 | Fixed w=1.00 | +6.67% [+3.39%, +10.05%] worse | +1.30% [-0.05%, +2.68%] tie | +6.33% [+3.20%, +9.59%] worse | +1.39% [-0.00%, +2.80%] tie |
| dgp_three_regime | Fixed w=1.00 | Fixed w=0.75 | +1.65% [+1.20%, +2.10%] worse | -0.20% [-0.34%, -0.07%] better | +1.08% [+0.67%, +1.49%] worse | -0.36% [-0.51%, -0.21%] better |
| dgp_two_regime | Fixed w=1.00 | Fixed w=1.00 | +1.26% [+0.93%, +1.61%] worse | +0.39% [+0.28%, +0.51%] worse | +1.39% [+0.99%, +1.87%] worse | +0.44% [+0.31%, +0.58%] worse |
| housing | Fixed w=0.25 | Fixed w=0.25 | +1.00% [-0.55%, +2.64%] tie | +0.07% [-0.45%, +0.64%] tie | +2.58% [+0.96%, +4.19%] worse | +0.63% [+0.07%, +1.20%] worse |
| mpg | Fixed w=0.75 | Fixed w=0.75 | +1.86% [+0.89%, +2.80%] worse | +0.60% [+0.26%, +0.94%] worse | +2.31% [+1.31%, +3.29%] worse | +0.91% [+0.57%, +1.25%] worse |
| no2 | Fixed w=0.50 | Fixed w=0.50 | +1.01% [+0.12%, +1.95%] worse | +0.27% [-0.04%, +0.61%] tie | +0.93% [+0.01%, +1.79%] worse | +0.19% [-0.14%, +0.50%] tie |
| pm10 | Fixed w=0.75 | Fixed w=0.00 | +0.61% [-0.14%, +1.39%] tie | +0.36% [-0.14%, +0.88%] tie | +0.88% [+0.12%, +1.67%] worse | +0.48% [-0.02%, +0.97%] tie |
| qsar | Fixed w=0.75 | Fixed w=0.25 | +0.94% [+0.11%, +1.71%] worse | +0.37% [+0.05%, +0.70%] worse | +0.16% [-0.79%, +1.07%] tie | +0.20% [-0.10%, +0.51%] tie |
| yacht | Fixed w=0.25 | Fixed w=0.25 | +2.03% [+0.51%, +3.53%] worse | +1.04% [+0.42%, +1.69%] worse | +2.56% [+1.18%, +3.92%] worse | +1.00% [+0.40%, +1.61%] worse |

## Median final pulls, w=0.25 / 0.5 / 0.75 (most-pulled arm)

| Dataset | level_bc (ORACLE) | drop_rem (ORACLE) | Best fixed (25%) | Best fixed (full) |
|---|---|---|---|---|
| beer | 114.5 / 120 / 89.5 (w=0.5) | 110.5 / 140 / 78 (w=0.5) | Fixed w=0.25 | Fixed w=0.25 |
| bodyfat | 44.5 / 48 / 57.5 (w=0.75) | 66 / 86.5 / 70 (w=0.5) | Fixed w=0.75 | Fixed w=0.75 |
| concrete_cs | 21.5 / 25 / 29 (w=0.75) | 25 / 28.5 / 30.5 (w=0.75) | Fixed w=1.00 | Fixed w=1.00 |
| concrete_flow | 19 / 22 / 46 (w=0.75) | 30 / 29.5 / 29 (w=0.25) | Fixed w=1.00 | Fixed w=1.00 |
| concrete_slump | 19.5 / 21.5 / 43 (w=0.75) | 31.5 / 27 / 33 (w=0.75) | Fixed w=1.00 | Fixed w=1.00 |
| dgp_three_regime | 35 / 23 / 1255.5 (w=0.75) | 333.5 / 238 / 732 (w=0.75) | Fixed w=1.00 | Fixed w=0.75 |
| dgp_two_regime | 39 / 47.5 / 596 (w=0.75) | 1 / 239.5 / 451.5 (w=0.75) | Fixed w=1.00 | Fixed w=1.00 |
| housing | 91 / 103.5 / 126.5 (w=0.75) | 113 / 186.5 / 149.5 (w=0.5) | Fixed w=0.25 | Fixed w=0.25 |
| mpg | 67 / 112.5 / 135.5 (w=0.75) | 110.5 / 117.5 / 131.5 (w=0.75) | Fixed w=0.75 | Fixed w=0.75 |
| no2 | 102.5 / 121.5 / 172.5 (w=0.75) | 159.5 / 158 / 154.5 (w=0.25) | Fixed w=0.50 | Fixed w=0.50 |
| pm10 | 136 / 119.5 / 147.5 (w=0.75) | 177.5 / 143 / 159.5 (w=0.25) | Fixed w=0.75 | Fixed w=0.00 |
| qsar | 111 / 130 / 224 (w=0.75) | 149 / 175 / 180 (w=0.75) | Fixed w=0.75 | Fixed w=0.25 |
| yacht | 69 / 85 / 114 (w=0.75) | 82.5 / 105 / 93 (w=0.5) | Fixed w=0.25 | Fixed w=0.25 |
