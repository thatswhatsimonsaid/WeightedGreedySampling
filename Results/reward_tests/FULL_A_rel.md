# Test A_rel: relative variance-collapse reward (label-free)

Datasets: beer, bodyfat, concrete_cs, concrete_flow, concrete_slump, dgp_three_regime, dgp_two_regime, housing, mpg, no2, pm10, qsar, yacht. Seeds per dataset: beer 100, bodyfat 100, concrete_cs 100, concrete_flow 100, concrete_slump 100, dgp_three_regime 100, dgp_two_regime 100, housing 100, mpg 100, no2 100, pm10 100, qsar 100, yacht 100. Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.

## Change in area vs passive, mean over 13 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| var_collapse_rel | -6.53% | -2.52% |
| var_collapse_rel_bc (diagnostic) | -6.48% | -2.50% |
| var_collapse_rel_ss (diagnostic) | -6.73% | -2.54% |
| same_state_oracle_std (ORACLE) | -7.10% | -2.91% |
| RandomArm (v2) | -6.16% | -2.33% |
| Fixed w=0.75 | -7.15% | -2.84% |
| best fixed weight | -8.66% | -3.27% |

## Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| var_collapse_rel | RandomArm (v2) | 1 / 0 / 12 | 0 / 0 / 13 |
| var_collapse_rel_bc (diagnostic) | RandomArm (v2) | 0 / 0 / 13 | 1 / 0 / 12 |
| var_collapse_rel_ss (diagnostic) | RandomArm (v2) | 0 / 0 / 13 | 0 / 0 / 13 |
| var_collapse_rel | Fixed w=0.75 | 2 / 4 / 7 | 1 / 3 / 9 |
| var_collapse_rel_bc (diagnostic) | Fixed w=0.75 | 1 / 2 / 10 | 1 / 3 / 9 |
| var_collapse_rel_ss (diagnostic) | Fixed w=0.75 | 2 / 2 / 9 | 2 / 4 / 7 |
| var_collapse_rel | best fixed weight | 0 / 9 / 4 | 1 / 6 / 6 |
| var_collapse_rel_bc (diagnostic) | best fixed weight | 0 / 10 / 3 | 1 / 6 / 6 |
| var_collapse_rel_ss (diagnostic) | best fixed weight | 0 / 8 / 5 | 0 / 7 / 6 |
| var_collapse_rel | same_state_oracle_std (ORACLE) | 0 / 4 / 9 | 0 / 5 / 8 |

## Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | var_collapse_rel, 25% | var_collapse_rel, full | var_collapse_rel_bc (diagnostic), 25% | var_collapse_rel_bc (diagnostic), full | var_collapse_rel_ss (diagnostic), 25% | var_collapse_rel_ss (diagnostic), full |
|---|---|---|---|---|---|---|
| beer | -0.01% [-1.08%, +1.05%] tie | +0.03% [-0.37%, +0.41%] tie | +0.34% [-0.93%, +1.63%] tie | +0.12% [-0.31%, +0.58%] tie | -0.38% [-1.42%, +0.65%] tie | -0.13% [-0.58%, +0.32%] tie |
| bodyfat | +0.58% [-1.14%, +2.39%] tie | +0.18% [-0.51%, +0.89%] tie | -0.80% [-2.65%, +1.08%] tie | -0.25% [-1.00%, +0.52%] tie | +0.11% [-1.64%, +1.85%] tie | -0.12% [-0.81%, +0.57%] tie |
| concrete_cs | -0.76% [-3.37%, +1.78%] tie | -0.44% [-1.68%, +0.76%] tie | -0.07% [-2.86%, +2.72%] tie | -0.15% [-1.42%, +1.10%] tie | -0.61% [-3.29%, +2.21%] tie | -0.25% [-1.39%, +0.95%] tie |
| concrete_flow | -1.84% [-4.23%, +0.50%] tie | -0.77% [-1.82%, +0.28%] tie | -1.45% [-3.60%, +0.64%] tie | -0.64% [-1.55%, +0.25%] tie | -2.11% [-4.59%, +0.47%] tie | -0.79% [-1.83%, +0.28%] tie |
| concrete_slump | -2.94% [-5.86%, -0.02%] better | -1.15% [-2.34%, +0.05%] tie | -2.54% [-5.43%, +0.44%] tie | -1.38% [-2.59%, -0.13%] better | -2.60% [-5.55%, +0.25%] tie | -0.92% [-2.16%, +0.30%] tie |
| dgp_three_regime | -0.37% [-0.90%, +0.15%] tie | -0.12% [-0.26%, +0.03%] tie | -0.24% [-0.85%, +0.36%] tie | -0.07% [-0.24%, +0.09%] tie | +0.18% [-0.42%, +0.78%] tie | +0.07% [-0.09%, +0.24%] tie |
| dgp_two_regime | +0.05% [-0.48%, +0.59%] tie | +0.02% [-0.15%, +0.20%] tie | +0.15% [-0.25%, +0.56%] tie | +0.05% [-0.09%, +0.18%] tie | -0.28% [-0.76%, +0.18%] tie | -0.04% [-0.20%, +0.11%] tie |
| housing | -0.57% [-1.72%, +0.56%] tie | -0.33% [-0.82%, +0.13%] tie | -0.37% [-1.60%, +0.81%] tie | -0.27% [-0.74%, +0.17%] tie | -0.91% [-2.32%, +0.44%] tie | -0.36% [-0.89%, +0.16%] tie |
| mpg | +0.40% [-0.59%, +1.39%] tie | +0.08% [-0.27%, +0.44%] tie | -0.35% [-1.39%, +0.66%] tie | -0.06% [-0.43%, +0.30%] tie | -0.71% [-1.60%, +0.16%] tie | -0.17% [-0.50%, +0.15%] tie |
| no2 | +0.54% [-0.39%, +1.46%] tie | +0.11% [-0.22%, +0.44%] tie | +0.24% [-0.65%, +1.12%] tie | -0.03% [-0.37%, +0.31%] tie | -0.18% [-1.12%, +0.75%] tie | -0.04% [-0.40%, +0.30%] tie |
| pm10 | +0.50% [-0.35%, +1.31%] tie | +0.12% [-0.22%, +0.44%] tie | +0.48% [-0.40%, +1.33%] tie | +0.29% [-0.02%, +0.62%] tie | -0.02% [-0.75%, +0.71%] tie | +0.08% [-0.20%, +0.35%] tie |
| qsar | -0.12% [-0.95%, +0.75%] tie | +0.03% [-0.28%, +0.36%] tie | +0.07% [-0.67%, +0.79%] tie | +0.00% [-0.27%, +0.28%] tie | -0.23% [-0.98%, +0.53%] tie | -0.12% [-0.41%, +0.15%] tie |
| yacht | -0.67% [-2.13%, +0.75%] tie | -0.40% [-0.98%, +0.17%] tie | -0.01% [-1.45%, +1.41%] tie | +0.06% [-0.56%, +0.66%] tie | -0.30% [-1.72%, +1.13%] tie | -0.10% [-0.74%, +0.55%] tie |

## Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | var_collapse_rel, 25% | var_collapse_rel, full | var_collapse_rel_bc (diagnostic), 25% | var_collapse_rel_bc (diagnostic), full | var_collapse_rel_ss (diagnostic), 25% | var_collapse_rel_ss (diagnostic), full |
|---|---|---|---|---|---|---|
| beer | -1.17% [-2.24%, -0.08%] better | -0.41% [-0.83%, +0.02%] tie | -0.81% [-2.05%, +0.39%] tie | -0.31% [-0.78%, +0.15%] tie | -1.53% [-2.66%, -0.42%] better | -0.56% [-1.01%, -0.10%] better |
| bodyfat | +2.16% [+0.63%, +3.65%] worse | +1.02% [+0.46%, +1.60%] worse | +0.75% [-0.80%, +2.41%] tie | +0.58% [-0.04%, +1.24%] tie | +1.67% [+0.22%, +3.16%] worse | +0.71% [+0.14%, +1.31%] worse |
| concrete_cs | +2.48% [+0.03%, +4.96%] worse | +1.22% [+0.19%, +2.31%] worse | +3.19% [+0.54%, +5.93%] worse | +1.52% [+0.42%, +2.64%] worse | +2.64% [-0.08%, +5.49%] tie | +1.42% [+0.33%, +2.55%] worse |
| concrete_flow | +1.54% [-1.10%, +4.27%] tie | +0.87% [-0.26%, +2.01%] tie | +1.93% [-0.83%, +4.81%] tie | +1.00% [-0.18%, +2.22%] tie | +1.25% [-1.31%, +4.05%] tie | +0.84% [-0.23%, +2.00%] tie |
| concrete_slump | +2.05% [-0.83%, +4.94%] tie | +0.91% [-0.21%, +1.98%] tie | +2.46% [-0.51%, +5.43%] tie | +0.67% [-0.49%, +1.86%] tie | +2.40% [-0.18%, +5.04%] tie | +1.13% [+0.09%, +2.17%] worse |
| dgp_three_regime | -0.99% [-1.53%, -0.44%] better | -0.27% [-0.42%, -0.12%] better | -0.85% [-1.41%, -0.31%] better | -0.22% [-0.37%, -0.08%] better | -0.44% [-1.07%, +0.19%] tie | -0.08% [-0.26%, +0.09%] tie |
| dgp_two_regime | -0.37% [-0.89%, +0.18%] tie | -0.14% [-0.31%, +0.04%] tie | -0.26% [-0.69%, +0.15%] tie | -0.11% [-0.26%, +0.02%] tie | -0.69% [-1.16%, -0.22%] better | -0.20% [-0.36%, -0.05%] better |
| housing | -0.27% [-1.56%, +0.97%] tie | +0.08% [-0.38%, +0.52%] tie | -0.08% [-1.39%, +1.22%] tie | +0.15% [-0.29%, +0.57%] tie | -0.62% [-1.94%, +0.67%] tie | +0.06% [-0.43%, +0.54%] tie |
| mpg | +2.99% [+1.85%, +4.11%] worse | +0.98% [+0.60%, +1.36%] worse | +2.22% [+1.20%, +3.22%] worse | +0.84% [+0.50%, +1.17%] worse | +1.85% [+1.00%, +2.74%] worse | +0.72% [+0.40%, +1.05%] worse |
| no2 | +0.23% [-0.70%, +1.13%] tie | +0.05% [-0.28%, +0.37%] tie | -0.07% [-0.96%, +0.81%] tie | -0.09% [-0.41%, +0.24%] tie | -0.49% [-1.46%, +0.48%] tie | -0.10% [-0.46%, +0.25%] tie |
| pm10 | +0.82% [+0.01%, +1.66%] worse | +0.24% [-0.08%, +0.58%] tie | +0.80% [-0.05%, +1.70%] tie | +0.42% [+0.10%, +0.76%] worse | +0.31% [-0.53%, +1.14%] tie | +0.20% [-0.13%, +0.54%] tie |
| qsar | +0.32% [-0.54%, +1.16%] tie | -0.04% [-0.37%, +0.28%] tie | +0.50% [-0.37%, +1.31%] tie | -0.06% [-0.40%, +0.25%] tie | +0.21% [-0.57%, +1.01%] tie | -0.19% [-0.50%, +0.11%] tie |
| yacht | -0.49% [-2.10%, +1.07%] tie | -0.17% [-0.77%, +0.43%] tie | +0.16% [-1.43%, +1.73%] tie | +0.29% [-0.33%, +0.89%] tie | -0.12% [-1.49%, +1.26%] tie | +0.13% [-0.42%, +0.69%] tie |

## Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | var_collapse_rel, 25% | var_collapse_rel, full | var_collapse_rel_bc (diagnostic), 25% | var_collapse_rel_bc (diagnostic), full | var_collapse_rel_ss (diagnostic), 25% | var_collapse_rel_ss (diagnostic), full |
|---|---|---|---|---|---|---|---|---|
| beer | Fixed w=0.25 | Fixed w=0.25 | +0.91% [-0.16%, +1.97%] tie | +0.48% [+0.05%, +0.91%] worse | +1.27% [+0.13%, +2.40%] worse | +0.57% [+0.12%, +1.03%] worse | +0.54% [-0.73%, +1.74%] tie | +0.33% [-0.18%, +0.82%] tie |
| bodyfat | Fixed w=0.75 | Fixed w=0.75 | +2.16% [+0.63%, +3.65%] worse | +1.02% [+0.46%, +1.60%] worse | +0.75% [-0.80%, +2.41%] tie | +0.58% [-0.04%, +1.24%] tie | +1.67% [+0.22%, +3.16%] worse | +0.71% [+0.14%, +1.31%] worse |
| concrete_cs | Fixed w=1.00 | Fixed w=1.00 | +6.40% [+3.68%, +9.10%] worse | +3.09% [+1.85%, +4.31%] worse | +7.14% [+4.13%, +10.32%] worse | +3.39% [+2.06%, +4.72%] worse | +6.57% [+3.61%, +9.71%] worse | +3.29% [+1.96%, +4.67%] worse |
| concrete_flow | Fixed w=1.00 | Fixed w=1.00 | +5.71% [+2.57%, +8.95%] worse | +1.86% [+0.56%, +3.17%] worse | +6.13% [+3.15%, +9.24%] worse | +1.99% [+0.64%, +3.36%] worse | +5.42% [+2.28%, +8.75%] worse | +1.83% [+0.49%, +3.24%] worse |
| concrete_slump | Fixed w=1.00 | Fixed w=1.00 | +5.19% [+1.88%, +8.65%] worse | +1.09% [-0.37%, +2.55%] tie | +5.62% [+2.46%, +8.89%] worse | +0.85% [-0.44%, +2.18%] tie | +5.55% [+2.34%, +8.91%] worse | +1.31% [+0.04%, +2.62%] worse |
| dgp_three_regime | Fixed w=1.00 | Fixed w=0.75 | +1.36% [+0.88%, +1.83%] worse | -0.27% [-0.42%, -0.12%] better | +1.49% [+1.03%, +1.96%] worse | -0.22% [-0.37%, -0.08%] better | +1.92% [+1.33%, +2.52%] worse | -0.08% [-0.26%, +0.09%] tie |
| dgp_two_regime | Fixed w=1.00 | Fixed w=1.00 | +1.36% [+0.94%, +1.81%] worse | +0.41% [+0.27%, +0.56%] worse | +1.46% [+1.10%, +1.84%] worse | +0.44% [+0.31%, +0.58%] worse | +1.02% [+0.69%, +1.40%] worse | +0.35% [+0.22%, +0.48%] worse |
| housing | Fixed w=0.25 | Fixed w=0.25 | +1.42% [-0.10%, +2.94%] tie | +0.30% [-0.25%, +0.87%] tie | +1.61% [+0.01%, +3.21%] worse | +0.37% [-0.16%, +0.89%] tie | +1.07% [-0.76%, +2.90%] tie | +0.28% [-0.34%, +0.92%] tie |
| mpg | Fixed w=0.75 | Fixed w=0.75 | +2.99% [+1.85%, +4.11%] worse | +0.98% [+0.60%, +1.36%] worse | +2.22% [+1.20%, +3.22%] worse | +0.84% [+0.50%, +1.17%] worse | +1.85% [+1.00%, +2.74%] worse | +0.72% [+0.40%, +1.05%] worse |
| no2 | Fixed w=0.50 | Fixed w=0.50 | +1.18% [+0.33%, +2.02%] worse | +0.24% [-0.09%, +0.57%] tie | +0.88% [+0.07%, +1.69%] worse | +0.10% [-0.22%, +0.42%] tie | +0.46% [-0.49%, +1.40%] tie | +0.08% [-0.24%, +0.40%] tie |
| pm10 | Fixed w=0.75 | Fixed w=0.00 | +0.82% [+0.01%, +1.66%] worse | +0.34% [-0.19%, +0.87%] tie | +0.80% [-0.05%, +1.70%] tie | +0.52% [-0.04%, +1.08%] tie | +0.31% [-0.53%, +1.14%] tie | +0.30% [-0.18%, +0.79%] tie |
| qsar | Fixed w=0.75 | Fixed w=0.25 | +0.32% [-0.54%, +1.16%] tie | +0.19% [-0.14%, +0.51%] tie | +0.50% [-0.37%, +1.31%] tie | +0.17% [-0.14%, +0.47%] tie | +0.21% [-0.57%, +1.01%] tie | +0.04% [-0.25%, +0.33%] tie |
| yacht | Fixed w=0.25 | Fixed w=0.25 | +1.20% [-0.22%, +2.65%] tie | +0.60% [-0.02%, +1.24%] tie | +1.87% [+0.31%, +3.39%] worse | +1.05% [+0.40%, +1.71%] worse | +1.58% [+0.06%, +3.08%] worse | +0.89% [+0.26%, +1.52%] worse |

## Per dataset: var_collapse_rel vs same_state_oracle_std (ORACLE) (% of reference area [95% CI])

Paired on the seeds both have.

| Dataset | Seeds | First 25% | Full budget |
|---|---|---|---|
| beer | 100 | +0.42% [-0.66%, +1.55%] tie | +0.29% [-0.13%, +0.72%] tie |
| bodyfat | 100 | +0.76% [-0.98%, +2.42%] tie | +0.26% [-0.37%, +0.88%] tie |
| concrete_cs | 100 | -1.77% [-4.43%, +0.76%] tie | -0.24% [-1.34%, +0.82%] tie |
| concrete_flow | 100 | +0.54% [-1.80%, +2.97%] tie | +0.88% [-0.12%, +1.88%] tie |
| concrete_slump | 100 | +1.44% [-1.41%, +4.28%] tie | +1.34% [+0.23%, +2.44%] worse |
| dgp_three_regime | 100 | +0.93% [+0.47%, +1.39%] worse | +0.26% [+0.12%, +0.39%] worse |
| dgp_two_regime | 100 | +0.82% [+0.35%, +1.33%] worse | +0.26% [+0.09%, +0.44%] worse |
| housing | 100 | +0.63% [-0.62%, +1.89%] tie | +0.35% [-0.13%, +0.83%] tie |
| mpg | 100 | +2.24% [+1.08%, +3.37%] worse | +0.83% [+0.44%, +1.21%] worse |
| no2 | 100 | +0.92% [+0.03%, +1.80%] worse | +0.36% [+0.06%, +0.67%] worse |
| pm10 | 100 | +0.67% [-0.18%, +1.51%] tie | +0.20% [-0.15%, +0.54%] tie |
| qsar | 100 | +0.17% [-0.77%, +1.13%] tie | +0.14% [-0.20%, +0.49%] tie |
| yacht | 100 | +0.31% [-1.31%, +1.97%] tie | +0.29% [-0.29%, +0.89%] tie |

## Median final pulls, w=0.25 / 0.5 / 0.75 (most-pulled arm)

| Dataset | var_collapse_rel | var_collapse_rel_bc (diagnostic) | var_collapse_rel_ss (diagnostic) | Best fixed (25%) | Best fixed (full) |
|---|---|---|---|---|---|
| beer | 117 / 110 / 94.5 (w=0.25) | 106.5 / 137 / 114.5 (w=0.5) | 72 / 48 / 106 (w=0.75) | Fixed w=0.25 | Fixed w=0.25 |
| bodyfat | 74 / 65 / 57.5 (w=0.25) | 60.5 / 75.5 / 86 (w=0.75) | 20 / 30 / 152 (w=0.75) | Fixed w=0.75 | Fixed w=0.75 |
| concrete_cs | 20 / 22 / 46.5 (w=0.75) | 27 / 25.5 / 31 (w=0.75) | 38 / 19 / 28 (w=0.25) | Fixed w=1.00 | Fixed w=1.00 |
| concrete_flow | 19 / 22 / 48 (w=0.75) | 27.5 / 24 / 37.5 (w=0.75) | 25.5 / 8 / 44.5 (w=0.75) | Fixed w=1.00 | Fixed w=1.00 |
| concrete_slump | 19 / 20 / 49 (w=0.75) | 22 / 28 / 40 (w=0.75) | 28 / 9.5 / 46 (w=0.75) | Fixed w=1.00 | Fixed w=1.00 |
| dgp_three_regime | 659 / 371 / 299.5 (w=0.25) | 652 / 219 / 159 (w=0.25) | 502 / 12.5 / 779.5 (w=0.75) | Fixed w=1.00 | Fixed w=0.75 |
| dgp_two_regime | 425 / 218 / 226 (w=0.25) | 364 / 130.5 / 242 (w=0.25) | 439 / 39 / 269 (w=0.25) | Fixed w=1.00 | Fixed w=1.00 |
| housing | 168.5 / 170 / 92.5 (w=0.5) | 138 / 160.5 / 117 (w=0.5) | 201 / 69.5 / 81 (w=0.25) | Fixed w=0.25 | Fixed w=0.25 |
| mpg | 96.5 / 101.5 / 120.5 (w=0.75) | 85.5 / 103 / 143 (w=0.75) | 165.5 / 20.5 / 111.5 (w=0.25) | Fixed w=0.75 | Fixed w=0.75 |
| no2 | 111 / 133 / 185.5 (w=0.75) | 113.5 / 160.5 / 174 (w=0.75) | 91.5 / 117 / 179 (w=0.75) | Fixed w=0.50 | Fixed w=0.50 |
| pm10 | 119.5 / 121.5 / 172.5 (w=0.75) | 135 / 154 / 162.5 (w=0.75) | 152.5 / 83 / 198 (w=0.75) | Fixed w=0.75 | Fixed w=0.00 |
| qsar | 144.5 / 150.5 / 164 (w=0.75) | 151.5 / 192 / 165.5 (w=0.5) | 353.5 / 42.5 / 77 (w=0.25) | Fixed w=0.75 | Fixed w=0.25 |
| yacht | 83.5 / 70 / 105 (w=0.75) | 72 / 106 / 116.5 (w=0.75) | 146.5 / 59 / 64.5 (w=0.25) | Fixed w=0.25 | Fixed w=0.25 |

## Most-pulled arm per seed: share of seeds, w=0.25 / 0.5 / 0.75

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | var_collapse_rel | var_collapse_rel_bc (diagnostic) | var_collapse_rel_ss (diagnostic) |
|---|---|---|---|
| beer | 0.45 / 0.41 / 0.14 | 0.27 / 0.45 / 0.28 | 0.35 / 0.22 / 0.43 |
| bodyfat | 0.35 / 0.35 / 0.30 | 0.20 / 0.35 / 0.45 | 0.04 / 0.14 / 0.82 |
| concrete_cs | 0.09 / 0.22 / 0.69 | 0.31 / 0.33 / 0.36 | 0.47 / 0.26 / 0.27 |
| concrete_flow | 0.10 / 0.25 / 0.65 | 0.28 / 0.26 / 0.46 | 0.27 / 0.11 / 0.62 |
| concrete_slump | 0.13 / 0.23 / 0.64 | 0.14 / 0.27 / 0.59 | 0.26 / 0.09 / 0.65 |
| dgp_three_regime | 0.85 / 0.10 / 0.05 | 0.57 / 0.23 / 0.20 | 0.28 / 0.00 / 0.72 |
| dgp_two_regime | 0.82 / 0.11 / 0.07 | 0.51 / 0.17 / 0.32 | 0.54 / 0.08 / 0.38 |
| housing | 0.48 / 0.45 / 0.07 | 0.40 / 0.44 / 0.16 | 0.48 / 0.21 / 0.31 |
| mpg | 0.26 / 0.29 / 0.45 | 0.25 / 0.29 / 0.46 | 0.53 / 0.12 / 0.35 |
| no2 | 0.14 / 0.31 / 0.55 | 0.18 / 0.33 / 0.49 | 0.22 / 0.34 / 0.44 |
| pm10 | 0.24 / 0.19 / 0.57 | 0.28 / 0.33 / 0.39 | 0.37 / 0.15 / 0.48 |
| qsar | 0.28 / 0.32 / 0.40 | 0.23 / 0.44 / 0.33 | 0.97 / 0.02 / 0.01 |
| yacht | 0.29 / 0.24 / 0.47 | 0.17 / 0.38 / 0.45 | 0.72 / 0.20 / 0.08 |
| Datasets where w=0.75 is the most common most-pulled arm | 8 / 13 | 8 / 13 | 7 / 13 |

## Leader after the opening

Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share of seeds whose most-pulled arm is the leader at the first round whose logged means include the credit for every pull of rounds 0 to K - 1 (K arms; rounds 0-2 with three) / median over seeds of the last round at which the leader changed. That round is K - 1 when a pull is credited in its own round and K - 1 + k when the credit arrives k rounds later (multistep_k; k = 1 for drop_rem); the last row gives it. Under delayed credit, arms not yet credited have mean 0.

| Dataset | var_collapse_rel | var_collapse_rel_bc (diagnostic) | var_collapse_rel_ss (diagnostic) |
|---|---|---|---|
| beer | 0.78 / 6 | 0.65 / 3.5 | 0.45 / 191 |
| bodyfat | 0.51 / 8 | 0.51 / 11 | 0.41 / 172 |
| concrete_cs | 0.81 / 2 | 0.48 / 4 | 0.38 / 55.5 |
| concrete_flow | 0.81 / 2 | 0.39 / 5 | 0.45 / 63 |
| concrete_slump | 0.75 / 2 | 0.41 / 6 | 0.40 / 65 |
| dgp_three_regime | 0.84 / 5 | 0.57 / 7 | 0.24 / 1024.5 |
| dgp_two_regime | 0.76 / 4 | 0.52 / 9.5 | 0.30 / 651 |
| housing | 0.74 / 5 | 0.48 / 8 | 0.44 / 325.5 |
| mpg | 0.63 / 4 | 0.57 / 4 | 0.27 / 273.5 |
| no2 | 0.80 / 2 | 0.64 / 4 | 0.34 / 335 |
| pm10 | 0.80 / 2 | 0.51 / 4 | 0.40 / 392 |
| qsar | 0.61 / 4 | 0.44 / 6 | 0.28 / 244.5 |
| yacht | 0.65 / 3 | 0.53 / 4 | 0.45 / 164 |
| Round the leader is read at | 2 | 2 | 2 |

## Scale check: opening rewards against rounds 10-50

Median |reward| over rounds 0-2 divided by the median |reward| over rounds 10-50, all seeds pooled; rewards are every reward credited in those rounds (one per round under bandit feedback, one per arm under full information). The last two columns give the same ratio for the pulled candidate's relative and absolute variance drop, pooled over the variants.

| Dataset | var_collapse_rel, reward | var_collapse_rel_bc (diagnostic), reward | var_collapse_rel_ss (diagnostic), reward | Relative drop, pulled candidate | Absolute drop, pulled candidate |
|---|---|---|---|---|---|
| beer | 24 | 14.1 | 0.865 | 24.6 | 5.64e+03 |
| bodyfat | 4.48 | 3.16 | 0.000226 | 4.46 | 4.18e+03 |
| concrete_cs | 11.9 | 6.67 | 0.897 | 11.9 | 1.24e+04 |
| concrete_flow | 11.4 | 6.06 | 0.821 | 11.4 | 1.19e+04 |
| concrete_slump | 11.6 | 5.54 | 0.81 | 11.5 | 1.19e+04 |
| dgp_three_regime | 6.42 | 5.13 | 0.815 | 6.56 | 43.7 |
| dgp_two_regime | 8.76 | 5.64 | 0.787 | 8.44 | 51.6 |
| housing | 13.9 | 7.12 | 0.972 | 14.1 | 1.18e+04 |
| mpg | 12.9 | 10.6 | 0.807 | 12.9 | 4.23e+03 |
| no2 | 14.9 | 9.14 | 0.821 | 15.1 | 8.8e+03 |
| pm10 | 15.9 | 9.74 | 0.792 | 16 | 9.51e+03 |
| qsar | 16.8 | 8.48 | 0.854 | 16.5 | 1.5e+04 |
| yacht | 17.2 | 22.4 | 1 | 16.6 | 2.17e+04 |
| Under 20 on every dataset | no | no | yes |  |  |
