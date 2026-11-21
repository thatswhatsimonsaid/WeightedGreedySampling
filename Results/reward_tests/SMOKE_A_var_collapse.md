# Test A: variance-collapse reward (label-free)

Datasets: bodyfat, concrete_slump, mpg. Seeds per dataset: bodyfat 20, concrete_slump 20, mpg 20. Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.

## Change in area vs passive, mean over 3 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| var_collapse | -13.90% | -5.54% |
| var_collapse_bc | -15.14% | -6.51% |
| var_collapse_ss | -13.23% | -5.34% |
| RandomArm (v2) | -10.95% | -4.02% |
| Fixed w=0.75 | -15.19% | -6.41% |
| best fixed weight | -16.69% | -6.75% |

## Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| var_collapse | RandomArm (v2) | 1 / 0 / 2 | 2 / 0 / 1 |
| var_collapse_bc | RandomArm (v2) | 2 / 0 / 1 | 3 / 0 / 0 |
| var_collapse_ss | RandomArm (v2) | 0 / 0 / 3 | 1 / 0 / 2 |
| var_collapse | Fixed w=0.75 | 0 / 0 / 3 | 0 / 1 / 2 |
| var_collapse_bc | Fixed w=0.75 | 0 / 0 / 3 | 0 / 0 / 3 |
| var_collapse_ss | Fixed w=0.75 | 0 / 0 / 3 | 0 / 1 / 2 |
| var_collapse | best fixed weight | 0 / 1 / 2 | 0 / 1 / 2 |
| var_collapse_bc | best fixed weight | 0 / 0 / 3 | 0 / 0 / 3 |
| var_collapse_ss | best fixed weight | 0 / 1 / 2 | 0 / 2 / 1 |

## Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | var_collapse, 25% | var_collapse, full | var_collapse_bc, 25% | var_collapse_bc, full | var_collapse_ss, 25% | var_collapse_ss, full |
|---|---|---|---|---|---|---|
| bodyfat | -4.06% [-8.46%, -0.25%] better | -1.58% [-3.24%, -0.06%] better | -4.36% [-6.86%, -1.92%] better | -1.94% [-3.06%, -0.88%] better | -1.09% [-4.87%, +2.73%] tie | -1.03% [-2.48%, +0.26%] tie |
| concrete_slump | -5.05% [-11.37%, +0.85%] tie | -2.63% [-5.15%, -0.44%] better | -8.14% [-15.05%, -1.72%] better | -4.97% [-7.84%, -2.30%] better | -5.93% [-12.99%, +0.59%] tie | -2.70% [-5.48%, -0.07%] better |
| mpg | -0.95% [-3.03%, +1.04%] tie | -0.54% [-1.24%, +0.16%] tie | -1.62% [-3.41%, +0.13%] tie | -0.85% [-1.46%, -0.26%] better | -0.52% [-2.79%, +1.81%] tie | -0.40% [-1.09%, +0.33%] tie |

## Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | var_collapse, 25% | var_collapse, full | var_collapse_bc, 25% | var_collapse_bc, full | var_collapse_ss, 25% | var_collapse_ss, full |
|---|---|---|---|---|---|---|
| bodyfat | -1.17% [-3.78%, +1.63%] tie | -0.24% [-1.46%, +0.94%] tie | -1.48% [-4.35%, +1.12%] tie | -0.61% [-1.80%, +0.54%] tie | +1.89% [-0.39%, +4.15%] tie | +0.31% [-0.57%, +1.23%] tie |
| concrete_slump | +3.76% [-1.56%, +10.23%] tie | +2.45% [+0.07%, +5.20%] worse | +0.39% [-4.12%, +5.63%] tie | -0.01% [-2.13%, +2.30%] tie | +2.79% [-3.54%, +9.76%] tie | +2.37% [-0.25%, +5.22%] tie |
| mpg | +1.78% [-0.52%, +3.87%] tie | +0.61% [-0.16%, +1.32%] tie | +1.09% [-0.86%, +3.09%] tie | +0.29% [-0.36%, +0.97%] tie | +2.22% [-0.05%, +4.50%] tie | +0.76% [+0.02%, +1.51%] worse |

## Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | var_collapse, 25% | var_collapse, full | var_collapse_bc, 25% | var_collapse_bc, full | var_collapse_ss, 25% | var_collapse_ss, full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | Fixed w=0.75 | Fixed w=1.00 | -1.17% [-3.78%, +1.63%] tie | -0.13% [-1.25%, +0.99%] tie | -1.48% [-4.35%, +1.12%] tie | -0.50% [-1.80%, +0.84%] tie | +1.89% [-0.39%, +4.15%] tie | +0.43% [-0.81%, +1.72%] tie |
| concrete_slump | Fixed w=1.00 | Fixed w=1.00 | +9.60% [+3.19%, +17.28%] worse | +3.48% [+0.51%, +6.70%] worse | +6.04% [-0.02%, +13.19%] tie | +0.99% [-1.97%, +4.21%] tie | +8.58% [+1.39%, +16.81%] worse | +3.39% [+0.10%, +6.71%] worse |
| mpg | Fixed w=0.75 | Fixed w=0.75 | +1.78% [-0.52%, +3.87%] tie | +0.61% [-0.16%, +1.32%] tie | +1.09% [-0.86%, +3.09%] tie | +0.29% [-0.36%, +0.97%] tie | +2.22% [-0.05%, +4.50%] tie | +0.76% [+0.02%, +1.51%] worse |

## Median final pulls, w=0.25 / 0.5 / 0.75 (most-pulled arm)

| Dataset | var_collapse | var_collapse_bc | var_collapse_ss | Best fixed (25%) | Best fixed (full) |
|---|---|---|---|---|---|
| bodyfat | 103.5 / 64.5 / 55 (w=0.25) | 1 / 70.5 / 103.5 (w=0.75) | 220 / 1 / 1 (w=0.25) | Fixed w=0.75 | Fixed w=1.00 |
| concrete_slump | 33 / 28 / 29 (w=0.25) | 30 / 21 / 31 (w=0.75) | 2 / 1.5 / 1 (w=0.25) | Fixed w=1.00 | Fixed w=1.00 |
| mpg | 128.5 / 107 / 107.5 (w=0.25) | 1 / 148.5 / 193 (w=0.75) | 1 / 1 / 345.5 (w=0.75) | Fixed w=0.75 | Fixed w=0.75 |

## Most-pulled arm per seed: share of seeds, w=0.25 / 0.5 / 0.75

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | var_collapse | var_collapse_bc | var_collapse_ss |
|---|---|---|---|
| bodyfat | 0.75 / 0.25 / 0.00 | 0.30 / 0.20 / 0.50 | 0.55 / 0.15 / 0.30 |
| concrete_slump | 0.50 / 0.30 / 0.20 | 0.35 / 0.25 / 0.40 | 0.25 / 0.35 / 0.40 |
| mpg | 0.55 / 0.20 / 0.25 | 0.05 / 0.40 / 0.55 | 0.15 / 0.20 / 0.65 |
| Datasets where w=0.75 is the most common most-pulled arm | 0 / 3 | 3 / 3 | 2 / 3 |
