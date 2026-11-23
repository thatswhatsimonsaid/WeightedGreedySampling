# Reward tests: summary

Sections, in order: SUMMARY_C_multistep.md; FULL_A_rel.md; FULL_B_std.md; B_DIAGNOSTICS.md; FULL_five_arm.md. Results/reward_tests/.

## Test C: multi-step credit (ORACLE: held-out test RMSE)

Datasets: beer, bodyfat, concrete_cs, concrete_flow, concrete_slump, dgp_three_regime, dgp_two_regime, housing, mpg, no2, pm10, qsar, yacht. Seeds per dataset: beer 100, bodyfat 100, concrete_cs 100, concrete_flow 100, concrete_slump 100, dgp_three_regime 100, dgp_two_regime 100, housing 100, mpg 100, no2 100, pm10 100, qsar 100, yacht 100. Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.

### Change in area vs passive, mean over 13 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| multistep_k1 (ORACLE) | -6.38% | -2.45% |
| multistep_k5 (ORACLE) | -6.30% | -2.46% |
| multistep_k10 (ORACLE) | -6.44% | -2.46% |
| multistep_k25 (ORACLE) | -6.32% | -2.45% |
| RandomArm (v2) | -6.16% | -2.33% |
| Fixed w=0.75 | -7.15% | -2.84% |
| best fixed weight | -8.66% | -3.27% |

### Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| multistep_k1 (ORACLE) | RandomArm (v2) | 2 / 0 / 11 | 1 / 0 / 12 |
| multistep_k5 (ORACLE) | RandomArm (v2) | 0 / 0 / 13 | 1 / 0 / 12 |
| multistep_k10 (ORACLE) | RandomArm (v2) | 1 / 0 / 12 | 1 / 0 / 12 |
| multistep_k25 (ORACLE) | RandomArm (v2) | 0 / 0 / 13 | 1 / 0 / 12 |
| multistep_k1 (ORACLE) | Fixed w=0.75 | 1 / 4 / 8 | 1 / 4 / 8 |
| multistep_k5 (ORACLE) | Fixed w=0.75 | 1 / 3 / 9 | 1 / 4 / 8 |
| multistep_k10 (ORACLE) | Fixed w=0.75 | 2 / 3 / 8 | 2 / 3 / 8 |
| multistep_k25 (ORACLE) | Fixed w=0.75 | 1 / 2 / 10 | 1 / 3 / 9 |
| multistep_k1 (ORACLE) | best fixed weight | 0 / 11 / 2 | 1 / 7 / 5 |
| multistep_k5 (ORACLE) | best fixed weight | 0 / 8 / 5 | 1 / 8 / 4 |
| multistep_k10 (ORACLE) | best fixed weight | 0 / 8 / 5 | 1 / 7 / 5 |
| multistep_k25 (ORACLE) | best fixed weight | 0 / 9 / 4 | 0 / 5 / 8 |
| multistep_k5 (ORACLE) | multistep_k1 (ORACLE) | 1 / 0 / 12 | 1 / 0 / 12 |
| multistep_k10 (ORACLE) | multistep_k1 (ORACLE) | 1 / 0 / 12 | 1 / 1 / 11 |
| multistep_k25 (ORACLE) | multistep_k1 (ORACLE) | 1 / 2 / 10 | 0 / 1 / 12 |

### Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | multistep_k1 (ORACLE), 25% | multistep_k1 (ORACLE), full | multistep_k5 (ORACLE), 25% | multistep_k5 (ORACLE), full | multistep_k10 (ORACLE), 25% | multistep_k10 (ORACLE), full | multistep_k25 (ORACLE), 25% | multistep_k25 (ORACLE), full |
|---|---|---|---|---|---|---|---|---|
| beer | +0.06% [-1.11%, +1.20%] tie | -0.05% [-0.50%, +0.39%] tie | +0.11% [-0.99%, +1.20%] tie | +0.10% [-0.28%, +0.48%] tie | -0.51% [-1.60%, +0.57%] tie | -0.08% [-0.48%, +0.32%] tie | -0.25% [-1.39%, +0.88%] tie | -0.09% [-0.54%, +0.37%] tie |
| bodyfat | +0.60% [-1.34%, +2.68%] tie | +0.34% [-0.52%, +1.29%] tie | -0.46% [-1.87%, +0.96%] tie | -0.21% [-0.77%, +0.35%] tie | -0.02% [-1.34%, +1.32%] tie | -0.05% [-0.61%, +0.52%] tie | -0.41% [-2.03%, +1.17%] tie | -0.30% [-0.99%, +0.40%] tie |
| concrete_cs | -0.64% [-3.25%, +1.93%] tie | -0.60% [-1.85%, +0.65%] tie | -0.08% [-2.81%, +2.56%] tie | -0.02% [-1.23%, +1.18%] tie | +0.18% [-2.34%, +2.69%] tie | +0.37% [-0.80%, +1.54%] tie | -0.01% [-2.51%, +2.47%] tie | +0.23% [-0.88%, +1.34%] tie |
| concrete_flow | -2.20% [-4.35%, -0.13%] better | -0.73% [-1.74%, +0.26%] tie | -1.14% [-3.47%, +1.18%] tie | -0.61% [-1.67%, +0.39%] tie | -1.50% [-3.93%, +0.89%] tie | -0.68% [-1.69%, +0.28%] tie | -1.58% [-3.98%, +0.78%] tie | -0.51% [-1.46%, +0.41%] tie |
| concrete_slump | -1.89% [-4.61%, +0.83%] tie | -0.84% [-2.07%, +0.37%] tie | -1.04% [-3.95%, +1.91%] tie | -0.86% [-2.17%, +0.47%] tie | -1.96% [-4.67%, +0.75%] tie | -1.11% [-2.34%, +0.11%] tie | -2.13% [-4.90%, +0.65%] tie | -1.44% [-2.59%, -0.27%] better |
| dgp_three_regime | -0.65% [-1.15%, -0.16%] better | -0.21% [-0.35%, -0.07%] better | -0.23% [-0.78%, +0.32%] tie | -0.08% [-0.23%, +0.07%] tie | -0.64% [-1.18%, -0.13%] better | -0.19% [-0.34%, -0.05%] better | +0.17% [-0.39%, +0.78%] tie | +0.05% [-0.11%, +0.22%] tie |
| dgp_two_regime | +0.09% [-0.41%, +0.65%] tie | +0.05% [-0.11%, +0.22%] tie | +0.26% [-0.20%, +0.74%] tie | +0.13% [-0.02%, +0.31%] tie | +0.16% [-0.25%, +0.56%] tie | +0.05% [-0.08%, +0.17%] tie | +0.39% [-0.05%, +0.82%] tie | +0.12% [-0.02%, +0.27%] tie |
| housing | +0.58% [-0.64%, +1.80%] tie | -0.01% [-0.45%, +0.45%] tie | +0.44% [-1.03%, +1.88%] tie | -0.08% [-0.66%, +0.47%] tie | -0.24% [-1.59%, +1.07%] tie | -0.22% [-0.77%, +0.29%] tie | +0.07% [-1.11%, +1.22%] tie | -0.09% [-0.57%, +0.36%] tie |
| mpg | -0.26% [-1.14%, +0.61%] tie | +0.01% [-0.31%, +0.34%] tie | +0.04% [-1.02%, +1.12%] tie | -0.02% [-0.38%, +0.35%] tie | +0.34% [-0.71%, +1.39%] tie | +0.06% [-0.30%, +0.42%] tie | +0.80% [-0.16%, +1.76%] tie | +0.23% [-0.10%, +0.57%] tie |
| no2 | +0.28% [-0.69%, +1.22%] tie | +0.06% [-0.31%, +0.42%] tie | +0.23% [-0.58%, +1.06%] tie | +0.17% [-0.15%, +0.50%] tie | +0.58% [-0.28%, +1.40%] tie | +0.30% [-0.00%, +0.62%] tie | +0.21% [-0.70%, +1.10%] tie | +0.11% [-0.25%, +0.46%] tie |
| pm10 | +0.56% [-0.17%, +1.27%] tie | +0.25% [-0.02%, +0.52%] tie | +0.25% [-0.55%, +1.06%] tie | +0.17% [-0.13%, +0.47%] tie | +0.21% [-0.61%, +1.02%] tie | -0.09% [-0.41%, +0.23%] tie | +0.50% [-0.26%, +1.22%] tie | +0.14% [-0.18%, +0.44%] tie |
| qsar | -0.28% [-0.97%, +0.42%] tie | +0.04% [-0.24%, +0.31%] tie | +0.25% [-0.47%, +0.97%] tie | +0.18% [-0.09%, +0.46%] tie | +0.03% [-0.65%, +0.71%] tie | +0.01% [-0.24%, +0.26%] tie | +0.31% [-0.40%, +1.00%] tie | +0.08% [-0.21%, +0.37%] tie |
| yacht | +0.66% [-0.85%, +2.12%] tie | -0.00% [-0.62%, +0.60%] tie | -0.76% [-2.22%, +0.70%] tie | -0.65% [-1.26%, -0.06%] better | -0.58% [-1.87%, +0.71%] tie | -0.16% [-0.68%, +0.37%] tie | -0.43% [-1.74%, +0.89%] tie | -0.24% [-0.78%, +0.30%] tie |

### Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | multistep_k1 (ORACLE), 25% | multistep_k1 (ORACLE), full | multistep_k5 (ORACLE), 25% | multistep_k5 (ORACLE), full | multistep_k10 (ORACLE), 25% | multistep_k10 (ORACLE), full | multistep_k25 (ORACLE), 25% | multistep_k25 (ORACLE), full |
|---|---|---|---|---|---|---|---|---|
| beer | -1.10% [-2.28%, +0.05%] tie | -0.48% [-0.97%, +0.00%] tie | -1.05% [-2.15%, +0.07%] tie | -0.33% [-0.74%, +0.09%] tie | -1.66% [-2.79%, -0.53%] better | -0.51% [-0.97%, -0.06%] better | -1.40% [-2.55%, -0.28%] better | -0.52% [-1.00%, -0.05%] better |
| bodyfat | +2.17% [+0.63%, +3.73%] worse | +1.18% [+0.42%, +1.96%] worse | +1.09% [-0.27%, +2.46%] tie | +0.63% [+0.06%, +1.19%] worse | +1.55% [-0.03%, +3.12%] tie | +0.78% [+0.15%, +1.43%] worse | +1.14% [-0.53%, +2.81%] tie | +0.53% [-0.16%, +1.21%] tie |
| concrete_cs | +2.61% [-0.22%, +5.30%] tie | +1.06% [-0.14%, +2.26%] tie | +3.18% [+0.66%, +5.77%] worse | +1.66% [+0.59%, +2.75%] worse | +3.45% [+1.07%, +5.89%] worse | +2.05% [+1.05%, +3.07%] worse | +3.26% [+0.97%, +5.65%] worse | +1.91% [+1.01%, +2.85%] worse |
| concrete_flow | +1.16% [-1.66%, +4.12%] tie | +0.91% [-0.37%, +2.27%] tie | +2.26% [-0.65%, +5.23%] tie | +1.03% [-0.10%, +2.16%] tie | +1.89% [-0.86%, +4.68%] tie | +0.96% [-0.19%, +2.14%] tie | +1.80% [-0.90%, +4.57%] tie | +1.14% [+0.02%, +2.29%] worse |
| concrete_slump | +3.15% [+0.60%, +5.71%] worse | +1.22% [+0.15%, +2.27%] worse | +4.04% [+1.25%, +6.81%] worse | +1.20% [+0.12%, +2.31%] worse | +3.07% [+0.18%, +5.93%] worse | +0.94% [-0.20%, +2.05%] tie | +2.90% [-0.03%, +5.79%] tie | +0.60% [-0.56%, +1.76%] tie |
| dgp_three_regime | -1.26% [-1.82%, -0.71%] better | -0.36% [-0.51%, -0.21%] better | -0.85% [-1.43%, -0.28%] better | -0.23% [-0.39%, -0.08%] better | -1.25% [-1.77%, -0.75%] better | -0.34% [-0.48%, -0.20%] better | -0.45% [-0.94%, +0.04%] tie | -0.11% [-0.24%, +0.03%] tie |
| dgp_two_regime | -0.33% [-0.86%, +0.29%] tie | -0.11% [-0.27%, +0.06%] tie | -0.16% [-0.71%, +0.44%] tie | -0.03% [-0.21%, +0.18%] tie | -0.26% [-0.74%, +0.22%] tie | -0.11% [-0.26%, +0.03%] tie | -0.03% [-0.49%, +0.43%] tie | -0.04% [-0.18%, +0.11%] tie |
| housing | +0.87% [-0.45%, +2.17%] tie | +0.41% [-0.04%, +0.87%] tie | +0.74% [-0.61%, +2.11%] tie | +0.34% [-0.17%, +0.85%] tie | +0.05% [-1.30%, +1.32%] tie | +0.19% [-0.26%, +0.61%] tie | +0.36% [-0.85%, +1.54%] tie | +0.32% [-0.07%, +0.71%] tie |
| mpg | +2.31% [+1.31%, +3.29%] worse | +0.91% [+0.57%, +1.25%] worse | +2.62% [+1.51%, +3.72%] worse | +0.87% [+0.50%, +1.26%] worse | +2.93% [+1.91%, +3.92%] worse | +0.96% [+0.60%, +1.33%] worse | +3.40% [+2.42%, +4.34%] worse | +1.13% [+0.80%, +1.45%] worse |
| no2 | -0.03% [-1.01%, +0.93%] tie | +0.00% [-0.36%, +0.37%] tie | -0.08% [-0.97%, +0.81%] tie | +0.11% [-0.23%, +0.44%] tie | +0.27% [-0.58%, +1.10%] tie | +0.24% [-0.06%, +0.54%] tie | -0.10% [-0.96%, +0.74%] tie | +0.05% [-0.26%, +0.34%] tie |
| pm10 | +0.88% [+0.12%, +1.67%] worse | +0.38% [+0.11%, +0.66%] worse | +0.57% [-0.28%, +1.46%] tie | +0.29% [-0.01%, +0.62%] tie | +0.53% [-0.28%, +1.40%] tie | +0.04% [-0.28%, +0.36%] tie | +0.82% [-0.01%, +1.69%] tie | +0.26% [-0.08%, +0.62%] tie |
| qsar | +0.16% [-0.79%, +1.07%] tie | -0.03% [-0.39%, +0.31%] tie | +0.69% [-0.15%, +1.49%] tie | +0.11% [-0.24%, +0.45%] tie | +0.47% [-0.32%, +1.22%] tie | -0.05% [-0.37%, +0.25%] tie | +0.75% [-0.15%, +1.59%] tie | +0.02% [-0.31%, +0.32%] tie |
| yacht | +0.84% [-0.67%, +2.32%] tie | +0.23% [-0.37%, +0.81%] tie | -0.59% [-2.08%, +0.90%] tie | -0.42% [-1.00%, +0.16%] tie | -0.41% [-1.84%, +1.01%] tie | +0.08% [-0.46%, +0.62%] tie | -0.25% [-1.82%, +1.28%] tie | -0.01% [-0.59%, +0.59%] tie |

### Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | multistep_k1 (ORACLE), 25% | multistep_k1 (ORACLE), full | multistep_k5 (ORACLE), 25% | multistep_k5 (ORACLE), full | multistep_k10 (ORACLE), 25% | multistep_k10 (ORACLE), full | multistep_k25 (ORACLE), 25% | multistep_k25 (ORACLE), full |
|---|---|---|---|---|---|---|---|---|---|---|
| beer | Fixed w=0.25 | Fixed w=0.25 | +0.98% [-0.14%, +2.11%] tie | +0.40% [-0.03%, +0.83%] tie | +1.03% [-0.20%, +2.22%] tie | +0.56% [+0.13%, +0.99%] worse | +0.41% [-0.83%, +1.61%] tie | +0.37% [-0.11%, +0.86%] tie | +0.67% [-0.51%, +1.83%] tie | +0.37% [-0.09%, +0.82%] tie |
| bodyfat | Fixed w=0.75 | Fixed w=0.75 | +2.17% [+0.63%, +3.73%] worse | +1.18% [+0.42%, +1.96%] worse | +1.09% [-0.27%, +2.46%] tie | +0.63% [+0.06%, +1.19%] worse | +1.55% [-0.03%, +3.12%] tie | +0.78% [+0.15%, +1.43%] worse | +1.14% [-0.53%, +2.81%] tie | +0.53% [-0.16%, +1.21%] tie |
| concrete_cs | Fixed w=1.00 | Fixed w=1.00 | +6.54% [+3.43%, +9.61%] worse | +2.92% [+1.61%, +4.23%] worse | +7.13% [+4.16%, +10.16%] worse | +3.53% [+2.29%, +4.77%] worse | +7.42% [+4.45%, +10.38%] worse | +3.93% [+2.66%, +5.23%] worse | +7.21% [+4.34%, +10.11%] worse | +3.79% [+2.60%, +5.02%] worse |
| concrete_flow | Fixed w=1.00 | Fixed w=1.00 | +5.32% [+2.04%, +8.65%] worse | +1.89% [+0.49%, +3.39%] worse | +6.47% [+3.30%, +9.72%] worse | +2.01% [+0.75%, +3.29%] worse | +6.08% [+3.09%, +9.12%] worse | +1.95% [+0.67%, +3.26%] worse | +5.99% [+3.14%, +8.93%] worse | +2.12% [+0.85%, +3.45%] worse |
| concrete_slump | Fixed w=1.00 | Fixed w=1.00 | +6.33% [+3.20%, +9.59%] worse | +1.39% [-0.00%, +2.80%] tie | +7.24% [+4.24%, +10.37%] worse | +1.38% [+0.14%, +2.64%] worse | +6.25% [+3.02%, +9.46%] worse | +1.12% [-0.27%, +2.47%] tie | +6.07% [+2.88%, +9.28%] worse | +0.78% [-0.65%, +2.21%] tie |
| dgp_three_regime | Fixed w=1.00 | Fixed w=0.75 | +1.08% [+0.67%, +1.49%] worse | -0.36% [-0.51%, -0.21%] better | +1.50% [+0.99%, +2.02%] worse | -0.23% [-0.39%, -0.08%] better | +1.09% [+0.66%, +1.51%] worse | -0.34% [-0.48%, -0.20%] better | +1.91% [+1.40%, +2.46%] worse | -0.11% [-0.24%, +0.03%] tie |
| dgp_two_regime | Fixed w=1.00 | Fixed w=1.00 | +1.39% [+0.99%, +1.87%] worse | +0.44% [+0.31%, +0.58%] worse | +1.57% [+1.12%, +2.09%] worse | +0.53% [+0.37%, +0.70%] worse | +1.47% [+1.08%, +1.89%] worse | +0.44% [+0.32%, +0.57%] worse | +1.70% [+1.36%, +2.06%] worse | +0.52% [+0.40%, +0.64%] worse |
| housing | Fixed w=0.25 | Fixed w=0.25 | +2.58% [+0.96%, +4.19%] worse | +0.63% [+0.07%, +1.20%] worse | +2.45% [+0.59%, +4.31%] worse | +0.56% [-0.05%, +1.19%] tie | +1.75% [+0.05%, +3.42%] worse | +0.41% [-0.16%, +0.99%] tie | +2.07% [+0.38%, +3.75%] worse | +0.54% [-0.08%, +1.17%] tie |
| mpg | Fixed w=0.75 | Fixed w=0.75 | +2.31% [+1.31%, +3.29%] worse | +0.91% [+0.57%, +1.25%] worse | +2.62% [+1.51%, +3.72%] worse | +0.87% [+0.50%, +1.26%] worse | +2.93% [+1.91%, +3.92%] worse | +0.96% [+0.60%, +1.33%] worse | +3.40% [+2.42%, +4.34%] worse | +1.13% [+0.80%, +1.45%] worse |
| no2 | Fixed w=0.50 | Fixed w=0.50 | +0.93% [+0.01%, +1.79%] worse | +0.19% [-0.14%, +0.50%] tie | +0.88% [+0.06%, +1.69%] worse | +0.30% [-0.02%, +0.62%] tie | +1.22% [+0.40%, +2.03%] worse | +0.43% [+0.12%, +0.73%] worse | +0.85% [+0.06%, +1.65%] worse | +0.24% [-0.07%, +0.54%] tie |
| pm10 | Fixed w=0.75 | Fixed w=0.00 | +0.88% [+0.12%, +1.67%] worse | +0.48% [-0.02%, +0.97%] tie | +0.57% [-0.28%, +1.46%] tie | +0.39% [-0.11%, +0.89%] tie | +0.53% [-0.28%, +1.40%] tie | +0.13% [-0.38%, +0.66%] tie | +0.82% [-0.01%, +1.69%] tie | +0.36% [-0.18%, +0.91%] tie |
| qsar | Fixed w=0.75 | Fixed w=0.25 | +0.16% [-0.79%, +1.07%] tie | +0.20% [-0.10%, +0.51%] tie | +0.69% [-0.15%, +1.49%] tie | +0.35% [+0.06%, +0.63%] worse | +0.47% [-0.32%, +1.22%] tie | +0.18% [-0.11%, +0.47%] tie | +0.75% [-0.15%, +1.59%] tie | +0.25% [-0.05%, +0.56%] tie |
| yacht | Fixed w=0.25 | Fixed w=0.25 | +2.56% [+1.18%, +3.92%] worse | +1.00% [+0.40%, +1.61%] worse | +1.11% [-0.25%, +2.44%] tie | +0.34% [-0.26%, +0.93%] tie | +1.29% [-0.17%, +2.72%] tie | +0.84% [+0.22%, +1.47%] worse | +1.45% [+0.07%, +2.83%] worse | +0.76% [+0.15%, +1.38%] worse |

### Per dataset vs multistep_k1 (ORACLE) (% of reference area [95% CI])

| Dataset | multistep_k5 (ORACLE), 25% | multistep_k5 (ORACLE), full | multistep_k10 (ORACLE), 25% | multistep_k10 (ORACLE), full | multistep_k25 (ORACLE), 25% | multistep_k25 (ORACLE), full |
|---|---|---|---|---|---|---|
| beer | +0.05% [-0.96%, +1.04%] tie | +0.15% [-0.27%, +0.57%] tie | -0.56% [-1.63%, +0.50%] tie | -0.03% [-0.50%, +0.43%] tie | -0.31% [-1.25%, +0.62%] tie | -0.04% [-0.46%, +0.38%] tie |
| bodyfat | -1.06% [-2.96%, +0.73%] tie | -0.55% [-1.41%, +0.23%] tie | -0.61% [-2.44%, +1.13%] tie | -0.40% [-1.20%, +0.35%] tie | -1.01% [-2.85%, +0.71%] tie | -0.65% [-1.38%, +0.05%] tie |
| concrete_cs | +0.56% [-1.54%, +2.72%] tie | +0.59% [-0.41%, +1.63%] tie | +0.83% [-1.05%, +2.70%] tie | +0.98% [+0.02%, +1.92%] worse | +0.63% [-1.25%, +2.55%] tie | +0.84% [-0.10%, +1.84%] tie |
| concrete_flow | +1.09% [-0.78%, +2.92%] tie | +0.12% [-0.78%, +0.99%] tie | +0.72% [-1.29%, +2.66%] tie | +0.05% [-0.85%, +0.94%] tie | +0.63% [-1.28%, +2.48%] tie | +0.23% [-0.66%, +1.11%] tie |
| concrete_slump | +0.86% [-1.18%, +2.85%] tie | -0.01% [-1.05%, +1.00%] tie | -0.07% [-2.11%, +1.94%] tie | -0.27% [-1.23%, +0.68%] tie | -0.24% [-2.34%, +1.84%] tie | -0.61% [-1.49%, +0.26%] tie |
| dgp_three_regime | +0.41% [-0.06%, +0.89%] tie | +0.13% [-0.01%, +0.26%] tie | +0.01% [-0.37%, +0.40%] tie | +0.02% [-0.10%, +0.14%] tie | +0.82% [+0.29%, +1.42%] worse | +0.25% [+0.10%, +0.43%] worse |
| dgp_two_regime | +0.17% [-0.31%, +0.67%] tie | +0.09% [-0.08%, +0.27%] tie | +0.07% [-0.45%, +0.56%] tie | +0.00% [-0.16%, +0.15%] tie | +0.30% [-0.20%, +0.78%] tie | +0.08% [-0.08%, +0.24%] tie |
| housing | -0.14% [-1.46%, +1.14%] tie | -0.07% [-0.57%, +0.41%] tie | -0.81% [-2.21%, +0.53%] tie | -0.22% [-0.72%, +0.27%] tie | -0.51% [-1.80%, +0.79%] tie | -0.09% [-0.56%, +0.39%] tie |
| mpg | +0.30% [-0.65%, +1.24%] tie | -0.04% [-0.41%, +0.33%] tie | +0.61% [-0.26%, +1.45%] tie | +0.05% [-0.30%, +0.39%] tie | +1.06% [+0.27%, +1.88%] worse | +0.22% [-0.09%, +0.53%] tie |
| no2 | -0.05% [-0.85%, +0.75%] tie | +0.11% [-0.21%, +0.44%] tie | +0.29% [-0.42%, +1.02%] tie | +0.24% [-0.06%, +0.54%] tie | -0.08% [-0.85%, +0.68%] tie | +0.05% [-0.26%, +0.35%] tie |
| pm10 | -0.30% [-0.94%, +0.31%] tie | -0.08% [-0.35%, +0.18%] tie | -0.34% [-1.00%, +0.31%] tie | -0.34% [-0.63%, -0.06%] better | -0.06% [-0.78%, +0.64%] tie | -0.12% [-0.42%, +0.19%] tie |
| qsar | +0.53% [-0.21%, +1.27%] tie | +0.14% [-0.15%, +0.43%] tie | +0.31% [-0.41%, +1.03%] tie | -0.02% [-0.31%, +0.27%] tie | +0.59% [-0.11%, +1.28%] tie | +0.04% [-0.23%, +0.31%] tie |
| yacht | -1.41% [-2.55%, -0.32%] better | -0.65% [-1.19%, -0.14%] better | -1.23% [-2.27%, -0.20%] better | -0.15% [-0.62%, +0.32%] tie | -1.09% [-2.14%, -0.02%] better | -0.24% [-0.77%, +0.29%] tie |

### Median final pulls, w=0.25 / 0.5 / 0.75 (most-pulled arm)

| Dataset | multistep_k1 (ORACLE) | multistep_k5 (ORACLE) | multistep_k10 (ORACLE) | multistep_k25 (ORACLE) | Best fixed (25%) | Best fixed (full) |
|---|---|---|---|---|---|---|
| beer | 110.5 / 140 / 78 (w=0.5) | 99 / 118 / 118.5 (w=0.75) | 96.5 / 118.5 / 114 (w=0.5) | 97 / 115 / 114 (w=0.5) | Fixed w=0.25 | Fixed w=0.25 |
| bodyfat | 66 / 86.5 / 70 (w=0.5) | 79.5 / 79 / 68.5 (w=0.25) | 68.5 / 69.5 / 82.5 (w=0.75) | 62 / 66.5 / 81 (w=0.75) | Fixed w=0.75 | Fixed w=0.75 |
| concrete_cs | 25 / 28.5 / 30.5 (w=0.75) | 19 / 34 / 39 (w=0.75) | 27 / 30 / 28 (w=0.5) | 28 / 31.5 / 27 (w=0.5) | Fixed w=1.00 | Fixed w=1.00 |
| concrete_flow | 30 / 29.5 / 29 (w=0.25) | 22 / 29 / 37.5 (w=0.75) | 30 / 29.5 / 27.5 (w=0.25) | 29 / 28 / 29.5 (w=0.75) | Fixed w=1.00 | Fixed w=1.00 |
| concrete_slump | 31.5 / 27 / 33 (w=0.75) | 28 / 28.5 / 35.5 (w=0.75) | 29 / 32 / 20.5 (w=0.5) | 31.5 / 32 / 22 (w=0.5) | Fixed w=1.00 | Fixed w=1.00 |
| dgp_three_regime | 333.5 / 238 / 732 (w=0.75) | 304.5 / 419.5 / 457 (w=0.75) | 441 / 414 / 379.5 (w=0.25) | 365 / 359 / 436 (w=0.75) | Fixed w=1.00 | Fixed w=0.75 |
| dgp_two_regime | 1 / 239.5 / 451.5 (w=0.75) | 172 / 264 / 336 (w=0.75) | 154.5 / 287.5 / 320 (w=0.75) | 194.5 / 285.5 / 287 (w=0.75) | Fixed w=1.00 | Fixed w=1.00 |
| housing | 113 / 186.5 / 149.5 (w=0.5) | 175.5 / 165.5 / 124.5 (w=0.25) | 160 / 142.5 / 139 (w=0.25) | 131 / 146.5 / 170 (w=0.75) | Fixed w=0.25 | Fixed w=0.25 |
| mpg | 110.5 / 117.5 / 131.5 (w=0.75) | 96.5 / 124.5 / 140 (w=0.75) | 108 / 124.5 / 111.5 (w=0.5) | 115 / 121 / 111.5 (w=0.5) | Fixed w=0.75 | Fixed w=0.75 |
| no2 | 159.5 / 158 / 154.5 (w=0.25) | 133.5 / 145.5 / 176.5 (w=0.75) | 149 / 140 / 153 (w=0.75) | 137.5 / 150 / 143.5 (w=0.5) | Fixed w=0.50 | Fixed w=0.50 |
| pm10 | 177.5 / 143 / 159.5 (w=0.25) | 132 / 153 / 189.5 (w=0.75) | 130 / 146 / 172.5 (w=0.75) | 117 / 146.5 / 166 (w=0.75) | Fixed w=0.75 | Fixed w=0.00 |
| qsar | 149 / 175 / 180 (w=0.75) | 139.5 / 172 / 215.5 (w=0.75) | 153.5 / 187.5 / 164 (w=0.5) | 152 / 169 / 161.5 (w=0.5) | Fixed w=0.75 | Fixed w=0.25 |
| yacht | 82.5 / 105 / 93 (w=0.5) | 51.5 / 96 / 107 (w=0.75) | 69.5 / 104 / 100.5 (w=0.5) | 68 / 97.5 / 103.5 (w=0.75) | Fixed w=0.25 | Fixed w=0.25 |

### Most-pulled arm per seed: share of seeds, w=0.25 / 0.5 / 0.75

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | multistep_k1 (ORACLE) | multistep_k5 (ORACLE) | multistep_k10 (ORACLE) | multistep_k25 (ORACLE) |
|---|---|---|---|---|
| beer | 0.29 / 0.46 / 0.25 | 0.32 / 0.36 / 0.32 | 0.32 / 0.38 / 0.30 | 0.31 / 0.36 / 0.33 |
| bodyfat | 0.35 / 0.35 / 0.30 | 0.39 / 0.28 / 0.33 | 0.29 / 0.32 / 0.39 | 0.31 / 0.23 / 0.46 |
| concrete_cs | 0.32 / 0.35 / 0.33 | 0.22 / 0.29 / 0.49 | 0.32 / 0.35 / 0.33 | 0.32 / 0.39 / 0.29 |
| concrete_flow | 0.36 / 0.33 / 0.31 | 0.23 / 0.23 / 0.54 | 0.37 / 0.33 / 0.30 | 0.37 / 0.30 / 0.33 |
| concrete_slump | 0.32 / 0.28 / 0.40 | 0.34 / 0.25 / 0.41 | 0.30 / 0.40 / 0.30 | 0.41 / 0.31 / 0.28 |
| dgp_three_regime | 0.25 / 0.13 / 0.62 | 0.34 / 0.28 / 0.38 | 0.40 / 0.27 / 0.33 | 0.35 / 0.29 / 0.36 |
| dgp_two_regime | 0.18 / 0.23 / 0.59 | 0.27 / 0.32 / 0.41 | 0.24 / 0.35 / 0.41 | 0.26 / 0.34 / 0.40 |
| housing | 0.26 / 0.47 / 0.27 | 0.44 / 0.23 / 0.33 | 0.45 / 0.30 / 0.25 | 0.22 / 0.31 / 0.47 |
| mpg | 0.31 / 0.38 / 0.31 | 0.24 / 0.38 / 0.38 | 0.28 / 0.42 / 0.30 | 0.29 / 0.41 / 0.30 |
| no2 | 0.32 / 0.32 / 0.36 | 0.25 / 0.32 / 0.43 | 0.25 / 0.40 / 0.35 | 0.22 / 0.41 / 0.37 |
| pm10 | 0.40 / 0.23 / 0.37 | 0.21 / 0.29 / 0.50 | 0.28 / 0.30 / 0.42 | 0.22 / 0.32 / 0.46 |
| qsar | 0.27 / 0.35 / 0.38 | 0.22 / 0.30 / 0.48 | 0.25 / 0.40 / 0.35 | 0.33 / 0.37 / 0.30 |
| yacht | 0.35 / 0.39 / 0.26 | 0.19 / 0.35 / 0.46 | 0.26 / 0.41 / 0.33 | 0.25 / 0.41 / 0.34 |
| Datasets where w=0.75 is the most common most-pulled arm | 5 / 13 | 9 / 13 | 3 / 13 | 5 / 13 |

### Leader after the opening

Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share of seeds whose most-pulled arm is the leader at the first round whose logged means include the credit for every pull of rounds 0 to K - 1 (K arms; rounds 0-2 with three) / median over seeds of the last round at which the leader changed. That round is K - 1 when a pull is credited in its own round and K - 1 + k when the credit arrives k rounds later (multistep_k; k = 1 for drop_rem); the last row gives it. Under delayed credit, arms not yet credited have mean 0.

| Dataset | multistep_k1 (ORACLE) | multistep_k5 (ORACLE) | multistep_k10 (ORACLE) | multistep_k25 (ORACLE) |
|---|---|---|---|---|
| beer | 0.88 / 1 | 0.74 / 10 | 0.73 / 13 | 0.71 / 30 |
| bodyfat | 0.48 / 11 | 0.43 / 14 | 0.40 / 23 | 0.59 / 61.5 |
| concrete_cs | 0.46 / 4 | 0.44 / 13.5 | 0.41 / 16 | 0.51 / 31 |
| concrete_flow | 0.37 / 5.5 | 0.35 / 11 | 0.42 / 17 | 0.42 / 30.5 |
| concrete_slump | 0.45 / 6 | 0.42 / 11 | 0.35 / 16.5 | 0.43 / 31 |
| dgp_three_regime | 0.52 / 10 | 0.58 / 22 | 0.52 / 34.5 | 0.54 / 107 |
| dgp_two_regime | 0.66 / 9 | 0.53 / 29.5 | 0.62 / 37 | 0.54 / 96 |
| housing | 0.40 / 9 | 0.39 / 15 | 0.46 / 24 | 0.51 / 62.5 |
| mpg | 0.55 / 6 | 0.48 / 12.5 | 0.52 / 24 | 0.56 / 59.5 |
| no2 | 0.57 / 4 | 0.37 / 12 | 0.37 / 15.5 | 0.39 / 36 |
| pm10 | 0.42 / 5 | 0.37 / 13 | 0.34 / 22.5 | 0.34 / 33 |
| qsar | 0.56 / 5 | 0.38 / 11.5 | 0.34 / 25 | 0.40 / 51 |
| yacht | 0.56 / 4 | 0.50 / 10 | 0.52 / 15 | 0.53 / 30 |
| Round the leader is read at | 3 | 7 | 12 | 27 |

### multistep_k1 and Step 2 drop_rem (ORACLE)

- Runs of multistep_k1 with the same test-RMSE curve and pull sequence as Step 2: 60 / 60.
- k = 1 runs taken from Step 2 drop_rem (no multistep_k1 run for that seed): 1240.

## Test A_rel: relative variance-collapse reward (label-free)

Datasets: beer, bodyfat, concrete_cs, concrete_flow, concrete_slump, dgp_three_regime, dgp_two_regime, housing, mpg, no2, pm10, qsar, yacht. Seeds per dataset: beer 100, bodyfat 100, concrete_cs 100, concrete_flow 100, concrete_slump 100, dgp_three_regime 100, dgp_two_regime 100, housing 100, mpg 100, no2 100, pm10 100, qsar 100, yacht 100. Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.

### Change in area vs passive, mean over 13 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| var_collapse_rel | -6.53% | -2.52% |
| var_collapse_rel_bc (diagnostic) | -6.48% | -2.50% |
| var_collapse_rel_ss (diagnostic) | -6.73% | -2.54% |
| same_state_oracle_std (ORACLE) | -7.10% | -2.91% |
| RandomArm (v2) | -6.16% | -2.33% |
| Fixed w=0.75 | -7.15% | -2.84% |
| best fixed weight | -8.66% | -3.27% |

### Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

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

### Per dataset vs RandomArm (v2) (% of reference area [95% CI])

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

### Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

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

### Per dataset vs best fixed weight (% of reference area [95% CI])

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

### Per dataset: var_collapse_rel vs same_state_oracle_std (ORACLE) (% of reference area [95% CI])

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

### Median final pulls, w=0.25 / 0.5 / 0.75 (most-pulled arm)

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

### Most-pulled arm per seed: share of seeds, w=0.25 / 0.5 / 0.75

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

### Leader after the opening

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

### Scale check: opening rewards against rounds 10-50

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

## Test B_std: same-state comparison, standardized or ranked across arms, no forced opening (ORACLE: pool labels and held-out test RMSE)

Datasets: beer, bodyfat, concrete_cs, concrete_flow, concrete_slump, dgp_three_regime, dgp_two_regime, housing, mpg, no2, pm10, qsar, yacht. Seeds per dataset: beer 100, bodyfat 100, concrete_cs 100, concrete_flow 100, concrete_slump 100, dgp_three_regime 100, dgp_two_regime 100, housing 100, mpg 100, no2 100, pm10 100, qsar 100, yacht 100. Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.

### Change in area vs passive, mean over 13 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| same_state_oracle_std (ORACLE) | -7.10% | -2.91% |
| same_state_oracle_rank (ORACLE) | -7.10% | -2.94% |
| drop_rem, Step 2 (ORACLE) | -6.38% | -2.45% |
| RandomArm (v2) | -6.16% | -2.33% |
| Fixed w=0.75 | -7.15% | -2.84% |
| best fixed weight | -8.66% | -3.27% |

### Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| same_state_oracle_std (ORACLE) | RandomArm (v2) | 4 / 0 / 9 | 7 / 0 / 6 |
| same_state_oracle_rank (ORACLE) | RandomArm (v2) | 4 / 0 / 9 | 7 / 0 / 6 |
| same_state_oracle_std (ORACLE) | Fixed w=0.75 | 3 / 1 / 9 | 3 / 2 / 8 |
| same_state_oracle_rank (ORACLE) | Fixed w=0.75 | 3 / 1 / 9 | 4 / 1 / 8 |
| same_state_oracle_std (ORACLE) | best fixed weight | 0 / 5 / 8 | 1 / 3 / 9 |
| same_state_oracle_rank (ORACLE) | best fixed weight | 0 / 5 / 8 | 1 / 2 / 10 |
| same_state_oracle_std (ORACLE) | drop_rem, Step 2 (ORACLE) | 5 / 0 / 8 | 8 / 0 / 5 |

### Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | same_state_oracle_std (ORACLE), 25% | same_state_oracle_std (ORACLE), full | same_state_oracle_rank (ORACLE), 25% | same_state_oracle_rank (ORACLE), full |
|---|---|---|---|---|
| beer | -0.44% [-1.58%, +0.70%] tie | -0.27% [-0.69%, +0.15%] tie | -0.51% [-1.60%, +0.57%] tie | -0.27% [-0.69%, +0.15%] tie |
| bodyfat | -0.18% [-2.02%, +1.75%] tie | -0.08% [-0.81%, +0.70%] tie | -0.86% [-2.56%, +0.89%] tie | -0.55% [-1.29%, +0.23%] tie |
| concrete_cs | +1.03% [-1.42%, +3.47%] tie | -0.21% [-1.31%, +0.89%] tie | +0.69% [-1.84%, +3.30%] tie | -0.29% [-1.51%, +0.91%] tie |
| concrete_flow | -2.37% [-4.88%, +0.11%] tie | -1.63% [-2.72%, -0.55%] better | -2.44% [-5.02%, +0.11%] tie | -1.65% [-2.73%, -0.58%] better |
| concrete_slump | -4.32% [-7.40%, -1.35%] better | -2.45% [-3.71%, -1.22%] better | -4.13% [-7.27%, -1.14%] better | -2.51% [-3.77%, -1.28%] better |
| dgp_three_regime | -1.29% [-1.81%, -0.79%] better | -0.37% [-0.52%, -0.23%] better | -1.23% [-1.71%, -0.78%] better | -0.37% [-0.50%, -0.24%] better |
| dgp_two_regime | -0.76% [-1.19%, -0.36%] better | -0.24% [-0.39%, -0.11%] better | -0.77% [-1.17%, -0.38%] better | -0.26% [-0.38%, -0.14%] better |
| housing | -1.19% [-2.42%, +0.01%] tie | -0.68% [-1.15%, -0.23%] better | -0.83% [-2.15%, +0.46%] tie | -0.55% [-1.03%, -0.06%] better |
| mpg | -1.80% [-2.66%, -0.92%] better | -0.74% [-1.06%, -0.41%] better | -1.84% [-2.64%, -1.01%] better | -0.76% [-1.05%, -0.46%] better |
| no2 | -0.38% [-1.23%, +0.47%] tie | -0.25% [-0.56%, +0.05%] tie | +0.21% [-0.64%, +1.05%] tie | +0.01% [-0.29%, +0.30%] tie |
| pm10 | -0.18% [-0.96%, +0.61%] tie | -0.09% [-0.39%, +0.21%] tie | -0.47% [-1.26%, +0.30%] tie | -0.34% [-0.63%, -0.08%] better |
| qsar | -0.29% [-1.04%, +0.46%] tie | -0.12% [-0.40%, +0.15%] tie | -0.47% [-1.24%, +0.30%] tie | -0.24% [-0.50%, +0.02%] tie |
| yacht | -0.98% [-2.49%, +0.44%] tie | -0.69% [-1.28%, -0.12%] better | -0.57% [-2.00%, +0.79%] tie | -0.42% [-1.03%, +0.20%] tie |

### Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | same_state_oracle_std (ORACLE), 25% | same_state_oracle_std (ORACLE), full | same_state_oracle_rank (ORACLE), 25% | same_state_oracle_rank (ORACLE), full |
|---|---|---|---|---|
| beer | -1.58% [-2.74%, -0.49%] better | -0.70% [-1.13%, -0.29%] better | -1.66% [-2.81%, -0.58%] better | -0.70% [-1.17%, -0.26%] better |
| bodyfat | +1.38% [-0.28%, +3.25%] tie | +0.75% [+0.10%, +1.48%] worse | +0.68% [-0.80%, +2.24%] tie | +0.28% [-0.35%, +0.97%] tie |
| concrete_cs | +4.33% [+1.64%, +7.12%] worse | +1.46% [+0.41%, +2.52%] worse | +3.98% [+1.22%, +6.84%] worse | +1.38% [+0.30%, +2.48%] worse |
| concrete_flow | +0.99% [-1.33%, +3.45%] tie | -0.00% [-0.90%, +0.95%] tie | +0.92% [-1.45%, +3.38%] tie | -0.02% [-0.90%, +0.91%] tie |
| concrete_slump | +0.60% [-2.05%, +3.30%] tie | -0.43% [-1.43%, +0.57%] tie | +0.79% [-1.83%, +3.46%] tie | -0.48% [-1.48%, +0.48%] tie |
| dgp_three_regime | -1.90% [-2.38%, -1.43%] better | -0.53% [-0.67%, -0.39%] better | -1.84% [-2.36%, -1.33%] better | -0.52% [-0.67%, -0.38%] better |
| dgp_two_regime | -1.17% [-1.56%, -0.78%] better | -0.40% [-0.53%, -0.28%] better | -1.18% [-1.61%, -0.76%] better | -0.42% [-0.55%, -0.29%] better |
| housing | -0.90% [-2.17%, +0.37%] tie | -0.27% [-0.69%, +0.17%] tie | -0.54% [-1.96%, +0.85%] tie | -0.14% [-0.65%, +0.38%] tie |
| mpg | +0.73% [-0.10%, +1.57%] tie | +0.15% [-0.13%, +0.45%] tie | +0.69% [-0.16%, +1.59%] tie | +0.13% [-0.18%, +0.46%] tie |
| no2 | -0.69% [-1.60%, +0.21%] tie | -0.31% [-0.63%, +0.01%] tie | -0.10% [-1.06%, +0.83%] tie | -0.05% [-0.38%, +0.28%] tie |
| pm10 | +0.14% [-0.68%, +0.98%] tie | +0.04% [-0.28%, +0.35%] tie | -0.15% [-1.05%, +0.76%] tie | -0.22% [-0.52%, +0.09%] tie |
| qsar | +0.15% [-0.56%, +0.84%] tie | -0.18% [-0.49%, +0.11%] tie | -0.03% [-0.84%, +0.72%] tie | -0.31% [-0.62%, -0.02%] better |
| yacht | -0.81% [-2.20%, +0.58%] tie | -0.46% [-0.99%, +0.05%] tie | -0.40% [-1.75%, +0.97%] tie | -0.19% [-0.74%, +0.37%] tie |

### Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | same_state_oracle_std (ORACLE), 25% | same_state_oracle_std (ORACLE), full | same_state_oracle_rank (ORACLE), 25% | same_state_oracle_rank (ORACLE), full |
|---|---|---|---|---|---|---|
| beer | Fixed w=0.25 | Fixed w=0.25 | +0.48% [-0.90%, +1.79%] tie | +0.18% [-0.30%, +0.65%] tie | +0.40% [-0.88%, +1.60%] tie | +0.19% [-0.29%, +0.65%] tie |
| bodyfat | Fixed w=0.75 | Fixed w=0.75 | +1.38% [-0.28%, +3.25%] tie | +0.75% [+0.10%, +1.48%] worse | +0.68% [-0.80%, +2.24%] tie | +0.28% [-0.35%, +0.97%] tie |
| concrete_cs | Fixed w=1.00 | Fixed w=1.00 | +8.33% [+5.24%, +11.47%] worse | +3.33% [+2.15%, +4.50%] worse | +7.96% [+4.86%, +11.16%] worse | +3.25% [+2.03%, +4.46%] worse |
| concrete_flow | Fixed w=1.00 | Fixed w=1.00 | +5.14% [+2.28%, +8.05%] worse | +0.97% [-0.21%, +2.19%] tie | +5.07% [+2.13%, +8.04%] worse | +0.95% [-0.25%, +2.18%] tie |
| concrete_slump | Fixed w=1.00 | Fixed w=1.00 | +3.70% [+0.61%, +6.94%] worse | -0.25% [-1.59%, +1.13%] tie | +3.90% [+0.79%, +7.15%] worse | -0.31% [-1.57%, +0.98%] tie |
| dgp_three_regime | Fixed w=1.00 | Fixed w=0.75 | +0.42% [+0.02%, +0.82%] worse | -0.53% [-0.67%, -0.39%] better | +0.49% [+0.07%, +0.91%] worse | -0.52% [-0.67%, -0.38%] better |
| dgp_two_regime | Fixed w=1.00 | Fixed w=1.00 | +0.53% [+0.30%, +0.78%] worse | +0.15% [+0.03%, +0.26%] worse | +0.53% [+0.27%, +0.80%] worse | +0.13% [+0.03%, +0.23%] worse |
| housing | Fixed w=0.25 | Fixed w=0.25 | +0.78% [-1.04%, +2.58%] tie | -0.05% [-0.65%, +0.56%] tie | +1.15% [-0.56%, +2.91%] tie | +0.09% [-0.51%, +0.71%] tie |
| mpg | Fixed w=0.75 | Fixed w=0.75 | +0.73% [-0.10%, +1.57%] tie | +0.15% [-0.13%, +0.45%] tie | +0.69% [-0.16%, +1.59%] tie | +0.13% [-0.18%, +0.46%] tie |
| no2 | Fixed w=0.50 | Fixed w=0.50 | +0.26% [-0.58%, +1.09%] tie | -0.12% [-0.42%, +0.18%] tie | +0.85% [-0.01%, +1.72%] tie | +0.14% [-0.18%, +0.45%] tie |
| pm10 | Fixed w=0.75 | Fixed w=0.00 | +0.14% [-0.68%, +0.98%] tie | +0.13% [-0.36%, +0.63%] tie | -0.15% [-1.05%, +0.76%] tie | -0.12% [-0.61%, +0.36%] tie |
| qsar | Fixed w=0.75 | Fixed w=0.25 | +0.15% [-0.56%, +0.84%] tie | +0.05% [-0.26%, +0.34%] tie | -0.03% [-0.84%, +0.72%] tie | -0.08% [-0.37%, +0.21%] tie |
| yacht | Fixed w=0.25 | Fixed w=0.25 | +0.88% [-1.00%, +2.73%] tie | +0.30% [-0.43%, +1.05%] tie | +1.30% [-0.55%, +3.08%] tie | +0.58% [-0.20%, +1.36%] tie |

### Per dataset: same_state_oracle_std (ORACLE) vs drop_rem, Step 2 (ORACLE) (% of reference area [95% CI])

Paired on the seeds both have.

| Dataset | Seeds | First 25% | Full budget |
|---|---|---|---|
| beer | 100 | -0.49% [-1.67%, +0.69%] tie | -0.22% [-0.70%, +0.25%] tie |
| bodyfat | 100 | -0.77% [-2.69%, +1.15%] tie | -0.42% [-1.23%, +0.36%] tie |
| concrete_cs | 100 | +1.68% [-1.16%, +4.61%] tie | +0.40% [-0.81%, +1.62%] tie |
| concrete_flow | 100 | -0.17% [-2.48%, +2.16%] tie | -0.90% [-1.98%, +0.17%] tie |
| concrete_slump | 100 | -2.47% [-5.12%, +0.11%] tie | -1.62% [-2.82%, -0.48%] better |
| dgp_three_regime | 100 | -0.65% [-1.07%, -0.23%] better | -0.17% [-0.29%, -0.04%] better |
| dgp_two_regime | 100 | -0.85% [-1.35%, -0.42%] better | -0.29% [-0.45%, -0.14%] better |
| housing | 100 | -1.76% [-3.08%, -0.43%] better | -0.67% [-1.18%, -0.17%] better |
| mpg | 100 | -1.54% [-2.60%, -0.44%] better | -0.75% [-1.13%, -0.37%] better |
| no2 | 100 | -0.66% [-1.53%, +0.21%] tie | -0.31% [-0.61%, -0.00%] better |
| pm10 | 100 | -0.73% [-1.49%, +0.04%] tie | -0.34% [-0.65%, -0.03%] better |
| qsar | 100 | -0.01% [-0.89%, +0.85%] tie | -0.15% [-0.48%, +0.16%] tie |
| yacht | 100 | -1.63% [-3.13%, -0.10%] better | -0.69% [-1.24%, -0.12%] better |

### Median final pulls, w=0.25 / 0.5 / 0.75 (most-pulled arm)

| Dataset | same_state_oracle_std (ORACLE) | same_state_oracle_rank (ORACLE) | Best fixed (25%) | Best fixed (full) |
|---|---|---|---|---|
| beer | 112.5 / 42 / 65 (w=0.25) | 110 / 43 / 55 (w=0.25) | Fixed w=0.25 | Fixed w=0.25 |
| bodyfat | 39 / 32 / 86.5 (w=0.75) | 30 / 63.5 / 92 (w=0.75) | Fixed w=0.75 | Fixed w=0.75 |
| concrete_cs | 20 / 12 / 42 (w=0.75) | 19 / 11 / 36.5 (w=0.75) | Fixed w=1.00 | Fixed w=1.00 |
| concrete_flow | 18 / 16 / 38.5 (w=0.75) | 17 / 20 / 32.5 (w=0.75) | Fixed w=1.00 | Fixed w=1.00 |
| concrete_slump | 22.5 / 12 / 23.5 (w=0.75) | 22 / 13.5 / 34 (w=0.75) | Fixed w=1.00 | Fixed w=1.00 |
| dgp_three_regime | 306 / 164.5 / 474 (w=0.75) | 333.5 / 138 / 290 (w=0.25) | Fixed w=1.00 | Fixed w=0.75 |
| dgp_two_regime | 283.5 / 91.5 / 253.5 (w=0.25) | 304 / 83 / 207 (w=0.25) | Fixed w=1.00 | Fixed w=1.00 |
| housing | 66 / 86 / 73.5 (w=0.5) | 65.5 / 133.5 / 70.5 (w=0.5) | Fixed w=0.25 | Fixed w=0.25 |
| mpg | 35.5 / 39 / 115 (w=0.75) | 36 / 48 / 113.5 (w=0.75) | Fixed w=0.75 | Fixed w=0.75 |
| no2 | 69 / 82.5 / 113.5 (w=0.75) | 96.5 / 71 / 147 (w=0.75) | Fixed w=0.50 | Fixed w=0.50 |
| pm10 | 168 / 83 / 63 (w=0.25) | 198.5 / 77.5 / 60.5 (w=0.25) | Fixed w=0.75 | Fixed w=0.00 |
| qsar | 115.5 / 88 / 158 (w=0.75) | 132.5 / 66 / 159 (w=0.75) | Fixed w=0.75 | Fixed w=0.25 |
| yacht | 13 / 25.5 / 207.5 (w=0.75) | 15 / 18.5 / 216 (w=0.75) | Fixed w=0.25 | Fixed w=0.25 |

### Most-pulled arm per seed: share of seeds, w=0.25 / 0.5 / 0.75

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | same_state_oracle_std (ORACLE) | same_state_oracle_rank (ORACLE) |
|---|---|---|
| beer | 0.44 / 0.29 / 0.27 | 0.43 / 0.22 / 0.35 |
| bodyfat | 0.34 / 0.22 / 0.44 | 0.23 / 0.31 / 0.46 |
| concrete_cs | 0.35 / 0.15 / 0.50 | 0.31 / 0.20 / 0.49 |
| concrete_flow | 0.24 / 0.30 / 0.46 | 0.31 / 0.28 / 0.41 |
| concrete_slump | 0.37 / 0.25 / 0.38 | 0.31 / 0.26 / 0.43 |
| dgp_three_regime | 0.33 / 0.25 / 0.42 | 0.43 / 0.23 / 0.34 |
| dgp_two_regime | 0.39 / 0.23 / 0.38 | 0.40 / 0.22 / 0.38 |
| housing | 0.34 / 0.30 / 0.36 | 0.35 / 0.36 / 0.29 |
| mpg | 0.27 / 0.30 / 0.43 | 0.26 / 0.27 / 0.47 |
| no2 | 0.30 / 0.30 / 0.40 | 0.33 / 0.27 / 0.40 |
| pm10 | 0.43 / 0.36 / 0.21 | 0.47 / 0.30 / 0.23 |
| qsar | 0.40 / 0.23 / 0.37 | 0.41 / 0.16 / 0.43 |
| yacht | 0.14 / 0.21 / 0.65 | 0.13 / 0.20 / 0.67 |
| Datasets where w=0.75 is the most common most-pulled arm | 9 / 13 | 8 / 13 |

### Leader after the opening

Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share of seeds whose most-pulled arm is the leader at the first round whose logged means include the credit for every pull of rounds 0 to K - 1 (K arms; rounds 0-2 with three) / median over seeds of the last round at which the leader changed. That round is K - 1 when a pull is credited in its own round and K - 1 + k when the credit arrives k rounds later (multistep_k; k = 1 for drop_rem); the last row gives it. Under delayed credit, arms not yet credited have mean 0.

| Dataset | same_state_oracle_std (ORACLE) | same_state_oracle_rank (ORACLE) |
|---|---|---|
| beer | 0.39 / 224.5 | 0.36 / 196 |
| bodyfat | 0.31 / 123 | 0.37 / 164.5 |
| concrete_cs | 0.44 / 52.5 | 0.40 / 52.5 |
| concrete_flow | 0.43 / 52 | 0.46 / 56.5 |
| concrete_slump | 0.44 / 38.5 | 0.36 / 55 |
| dgp_three_regime | 0.37 / 740.5 | 0.40 / 553.5 |
| dgp_two_regime | 0.36 / 466 | 0.32 / 529 |
| housing | 0.45 / 233.5 | 0.40 / 277 |
| mpg | 0.36 / 152.5 | 0.38 / 182.5 |
| no2 | 0.40 / 272.5 | 0.40 / 264 |
| pm10 | 0.37 / 290.5 | 0.45 / 238 |
| qsar | 0.31 / 292.5 | 0.38 / 306.5 |
| yacht | 0.41 / 79.5 | 0.31 / 73 |
| Round the leader is read at | 2 | 2 |

### Same-state checks

- same_state_oracle_std (ORACLE): pulled arm's same-state test RMSE equal to the next round's test RMSE on 550100 / 550100 rounds; arm chosen among tied means on 3461 / 550100 rounds (round 0, w=0.5 by convention, included).
- same_state_oracle_rank (ORACLE): pulled arm's same-state test RMSE equal to the next round's test RMSE on 550100 / 550100 rounds; arm chosen among tied means on 9300 / 550100 rounds (round 0, w=0.5 by convention, included).

### Pulls of same_state_oracle_std (ORACLE) and same_state_oracle_rank (ORACLE)

Same seed, compared round by round: runs whose whole pull sequence is the same; share of rounds with the same pulled arm (mean over seeds); median over seeds of the first round where the pulls differ (the number of rounds when they never do). After the first difference the labelled sets differ.

| Dataset | Same pull sequence | Share of rounds with the same arm | Median first round that differs | Rounds |
|---|---|---|---|---|
| beer | 4 / 100 | 0.436 | 11 | 325 |
| bodyfat | 3 / 100 | 0.537 | 19 | 224 |
| concrete_cs | 8 / 100 | 0.679 | 14 | 90 |
| concrete_flow | 14 / 100 | 0.657 | 17.5 | 90 |
| concrete_slump | 14 / 100 | 0.648 | 17.5 | 90 |
| dgp_three_regime | 3 / 100 | 0.482 | 17.5 | 1337 |
| dgp_two_regime | 1 / 100 | 0.453 | 9.5 | 891 |
| housing | 6 / 100 | 0.478 | 20 | 451 |
| mpg | 5 / 100 | 0.515 | 12 | 349 |
| no2 | 4 / 100 | 0.445 | 17.5 | 446 |
| pm10 | 4 / 100 | 0.429 | 17.5 | 446 |
| qsar | 5 / 100 | 0.553 | 24 | 487 |
| yacht | 9 / 100 | 0.650 | 16.5 | 275 |
| All datasets | 80 / 1300 | 0.536 |  |  |

## Test B diagnostics: same-state comparison of the arms (ORACLE)

d_k = test-RMSE drop from adding arm k's candidate, with its pool label, to the labelled set, all three from the same state. Rounds are pooled over seeds; binomial CIs are Wilson 95% intervals that treat rounds as independent. First 25% = the rounds areas() counts in the 25% budget.

### 1. Per-round spread of d_k relative to seed noise

Per round t: gap = mean over seeds of (max_k d_k - min_k d_k); noise = standard deviation of d_k across seeds (ddof=1), averaged over the three arms; the table gives the median of gap / noise over rounds (rounds with zero noise skipped).

| Dataset | Variant | Seeds | Median over rounds | Median over first 25% of rounds |
|---|---|---|---|---|
| beer | same_state_oracle_std (ORACLE) | 100 | 1.32 | 1.28 |
| beer | same_state_oracle_rank (ORACLE) | 100 | 1.32 | 1.26 |
| bodyfat | same_state_oracle_std (ORACLE) | 100 | 1.22 | 1.01 |
| bodyfat | same_state_oracle_rank (ORACLE) | 100 | 1.24 | 1.08 |
| concrete_cs | same_state_oracle_std (ORACLE) | 100 | 1.09 | 0.928 |
| concrete_cs | same_state_oracle_rank (ORACLE) | 100 | 1.11 | 0.957 |
| concrete_flow | same_state_oracle_std (ORACLE) | 100 | 1.3 | 1.06 |
| concrete_flow | same_state_oracle_rank (ORACLE) | 100 | 1.27 | 1.12 |
| concrete_slump | same_state_oracle_std (ORACLE) | 100 | 1.24 | 1.15 |
| concrete_slump | same_state_oracle_rank (ORACLE) | 100 | 1.26 | 1.15 |
| dgp_three_regime | same_state_oracle_std (ORACLE) | 100 | 1.06 | 1.26 |
| dgp_three_regime | same_state_oracle_rank (ORACLE) | 100 | 1.03 | 1.19 |
| dgp_two_regime | same_state_oracle_std (ORACLE) | 100 | 1.15 | 1.33 |
| dgp_two_regime | same_state_oracle_rank (ORACLE) | 100 | 1.16 | 1.31 |
| housing | same_state_oracle_std (ORACLE) | 100 | 1.22 | 1.17 |
| housing | same_state_oracle_rank (ORACLE) | 100 | 1.25 | 1.19 |
| mpg | same_state_oracle_std (ORACLE) | 100 | 1.26 | 1.34 |
| mpg | same_state_oracle_rank (ORACLE) | 100 | 1.26 | 1.29 |
| no2 | same_state_oracle_std (ORACLE) | 100 | 1.32 | 1.31 |
| no2 | same_state_oracle_rank (ORACLE) | 100 | 1.36 | 1.31 |
| pm10 | same_state_oracle_std (ORACLE) | 100 | 1.33 | 1.33 |
| pm10 | same_state_oracle_rank (ORACLE) | 100 | 1.33 | 1.33 |
| qsar | same_state_oracle_std (ORACLE) | 100 | 1.26 | 1.2 |
| qsar | same_state_oracle_rank (ORACLE) | 100 | 1.26 | 1.21 |
| yacht | same_state_oracle_std (ORACLE) | 100 | 1.08 | 1.08 |
| yacht | same_state_oracle_rank (ORACLE) | 100 | 1.06 | 1.09 |

### 2. Share of rounds where the largest d_k is the best fixed weight

Best fixed = lowest mean area among w in {0, 0.25, 0.5, 0.75, 1} at 100 seeds, as in SUMMARY_v2.md (matching budget: full for all rounds, 25% for the first 25% of rounds). Where it is w=0 or w=1, which no arm has, the cell is blank (—) and the comparison is in table 4. Distinct candidates = the rounds where the three arms' candidates are all different. Tied maxima share the round equally. Chance = 1/3.

| Dataset | Variant | Seeds | Best fixed (25% / full) | All rounds | First 25% of rounds | Distinct candidates, all rounds | Distinct candidates, first 25% | Chance |
|---|---|---|---|---|---|---|---|---|
| beer | same_state_oracle_std (ORACLE) | 100 | Fixed w=0.25 / Fixed w=0.25 | 0.360 [0.355, 0.365] | 0.360 [0.350, 0.370] | 0.348 [0.342, 0.354] | 0.358 [0.346, 0.371] | 0.333 |
| beer | same_state_oracle_rank (ORACLE) | 100 | Fixed w=0.25 / Fixed w=0.25 | 0.362 [0.357, 0.368] | 0.372 [0.361, 0.382] | 0.355 [0.348, 0.361] | 0.371 [0.358, 0.384] | 0.333 |
| bodyfat | same_state_oracle_std (ORACLE) | 100 | Fixed w=0.75 / Fixed w=0.75 | 0.359 [0.353, 0.365] | 0.364 [0.351, 0.376] | 0.344 [0.336, 0.352] | 0.356 [0.339, 0.372] | 0.333 |
| bodyfat | same_state_oracle_rank (ORACLE) | 100 | Fixed w=0.75 / Fixed w=0.75 | 0.367 [0.361, 0.374] | 0.363 [0.351, 0.376] | 0.353 [0.346, 0.361] | 0.354 [0.338, 0.370] | 0.333 |
| concrete_cs | same_state_oracle_std (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | — | — | — | — | 0.333 |
| concrete_cs | same_state_oracle_rank (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | — | — | — | — | 0.333 |
| concrete_flow | same_state_oracle_std (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | — | — | — | — | 0.333 |
| concrete_flow | same_state_oracle_rank (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | — | — | — | — | 0.333 |
| concrete_slump | same_state_oracle_std (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | — | — | — | — | 0.333 |
| concrete_slump | same_state_oracle_rank (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | — | — | — | — | 0.333 |
| dgp_three_regime | same_state_oracle_std (ORACLE) | 100 | Fixed w=1.00 / Fixed w=0.75 | 0.353 [0.351, 0.356] | — | 0.352 [0.349, 0.355] | — | 0.333 |
| dgp_three_regime | same_state_oracle_rank (ORACLE) | 100 | Fixed w=1.00 / Fixed w=0.75 | 0.340 [0.337, 0.343] | — | 0.337 [0.334, 0.341] | — | 0.333 |
| dgp_two_regime | same_state_oracle_std (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | — | — | — | — | 0.333 |
| dgp_two_regime | same_state_oracle_rank (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | — | — | — | — | 0.333 |
| housing | same_state_oracle_std (ORACLE) | 100 | Fixed w=0.25 / Fixed w=0.25 | 0.317 [0.313, 0.322] | 0.359 [0.351, 0.368] | 0.296 [0.291, 0.301] | 0.336 [0.326, 0.347] | 0.333 |
| housing | same_state_oracle_rank (ORACLE) | 100 | Fixed w=0.25 / Fixed w=0.25 | 0.322 [0.318, 0.327] | 0.350 [0.341, 0.359] | 0.303 [0.298, 0.308] | 0.331 [0.321, 0.342] | 0.333 |
| mpg | same_state_oracle_std (ORACLE) | 100 | Fixed w=0.75 / Fixed w=0.75 | 0.376 [0.371, 0.381] | 0.398 [0.388, 0.408] | 0.345 [0.339, 0.351] | 0.375 [0.363, 0.387] | 0.333 |
| mpg | same_state_oracle_rank (ORACLE) | 100 | Fixed w=0.75 / Fixed w=0.75 | 0.381 [0.376, 0.386] | 0.420 [0.409, 0.430] | 0.347 [0.341, 0.353] | 0.401 [0.389, 0.413] | 0.333 |
| no2 | same_state_oracle_std (ORACLE) | 100 | Fixed w=0.50 / Fixed w=0.50 | 0.323 [0.319, 0.328] | 0.334 [0.326, 0.343] | 0.345 [0.340, 0.350] | 0.363 [0.352, 0.373] | 0.333 |
| no2 | same_state_oracle_rank (ORACLE) | 100 | Fixed w=0.50 / Fixed w=0.50 | 0.326 [0.321, 0.330] | 0.321 [0.312, 0.330] | 0.347 [0.342, 0.352] | 0.350 [0.340, 0.360] | 0.333 |
| pm10 | same_state_oracle_std (ORACLE) | 100 | Fixed w=0.75 / Fixed w=0.00 | — | 0.316 [0.307, 0.324] | — | 0.306 [0.296, 0.315] | 0.333 |
| pm10 | same_state_oracle_rank (ORACLE) | 100 | Fixed w=0.75 / Fixed w=0.00 | — | 0.335 [0.326, 0.343] | — | 0.321 [0.311, 0.331] | 0.333 |
| qsar | same_state_oracle_std (ORACLE) | 100 | Fixed w=0.75 / Fixed w=0.25 | 0.347 [0.343, 0.352] | 0.356 [0.348, 0.365] | 0.329 [0.324, 0.334] | 0.346 [0.336, 0.356] | 0.333 |
| qsar | same_state_oracle_rank (ORACLE) | 100 | Fixed w=0.75 / Fixed w=0.25 | 0.354 [0.350, 0.359] | 0.370 [0.361, 0.378] | 0.340 [0.335, 0.345] | 0.355 [0.345, 0.366] | 0.333 |
| yacht | same_state_oracle_std (ORACLE) | 100 | Fixed w=0.25 / Fixed w=0.25 | 0.277 [0.272, 0.282] | 0.283 [0.273, 0.294] | 0.275 [0.266, 0.284] | 0.281 [0.266, 0.297] | 0.333 |
| yacht | same_state_oracle_rank (ORACLE) | 100 | Fixed w=0.25 / Fixed w=0.25 | 0.285 [0.280, 0.291] | 0.282 [0.272, 0.293] | 0.287 [0.278, 0.296] | 0.282 [0.267, 0.298] | 0.333 |

### 3. Sign of d_0.75 - d_0.25 against the fixed-weight areas

Agreement = d_0.75 > d_0.25 when fixed w=0.75 has the lower mean area (100 seeds) and d_0.75 < d_0.25 when fixed w=0.25 has; rounds with d_0.75 = d_0.25 (same candidate) are left out. All rounds use the full-budget order, the first 25% the 25%-budget order. Cell: share [95% CI] (rounds used / rounds).

| Dataset | Variant | Seeds | Lower area (full / 25%) | All rounds | First 25% of rounds |
|---|---|---|---|---|---|
| beer | same_state_oracle_std (ORACLE) | 100 | 0.25 lower / 0.25 lower | 0.510 [0.504, 0.515] (30890 / 32500) | 0.516 [0.505, 0.527] (7826 / 8200) |
| beer | same_state_oracle_rank (ORACLE) | 100 | 0.25 lower / 0.25 lower | 0.512 [0.506, 0.517] (30883 / 32500) | 0.519 [0.508, 0.530] (7842 / 8200) |
| bodyfat | same_state_oracle_std (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.510 [0.503, 0.516] (20855 / 22400) | 0.518 [0.504, 0.532] (5041 / 5600) |
| bodyfat | same_state_oracle_rank (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.530 [0.523, 0.536] (20928 / 22400) | 0.526 [0.512, 0.539] (5027 / 5600) |
| concrete_cs | same_state_oracle_std (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.510 [0.499, 0.521] (7793 / 9000) | 0.488 [0.467, 0.510] (2033 / 2300) |
| concrete_cs | same_state_oracle_rank (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.525 [0.514, 0.536] (7804 / 9000) | 0.509 [0.487, 0.531] (2025 / 2300) |
| concrete_flow | same_state_oracle_std (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.525 [0.514, 0.536] (8043 / 9000) | 0.518 [0.496, 0.540] (1982 / 2300) |
| concrete_flow | same_state_oracle_rank (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.524 [0.513, 0.535] (8079 / 9000) | 0.514 [0.492, 0.536] (1983 / 2300) |
| concrete_slump | same_state_oracle_std (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.517 [0.506, 0.527] (8074 / 9000) | 0.500 [0.478, 0.522] (1981 / 2300) |
| concrete_slump | same_state_oracle_rank (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.546 [0.535, 0.557] (8126 / 9000) | 0.517 [0.495, 0.539] (1981 / 2300) |
| dgp_three_regime | same_state_oracle_std (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.482 [0.479, 0.484] (126208 / 133700) | 0.470 [0.465, 0.476] (31355 / 33400) |
| dgp_three_regime | same_state_oracle_rank (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.464 [0.461, 0.467] (125835 / 133700) | 0.469 [0.463, 0.474] (31448 / 33400) |
| dgp_two_regime | same_state_oracle_std (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.472 [0.469, 0.475] (85241 / 89100) | 0.467 [0.461, 0.474] (22046 / 22300) |
| dgp_two_regime | same_state_oracle_rank (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.477 [0.474, 0.480] (85177 / 89100) | 0.453 [0.447, 0.460] (22034 / 22300) |
| housing | same_state_oracle_std (ORACLE) | 100 | 0.25 lower / 0.25 lower | 0.464 [0.460, 0.469] (43284 / 45100) | 0.524 [0.514, 0.533] (10759 / 11300) |
| housing | same_state_oracle_rank (ORACLE) | 100 | 0.25 lower / 0.25 lower | 0.475 [0.471, 0.480] (43351 / 45100) | 0.503 [0.493, 0.512] (10764 / 11300) |
| mpg | same_state_oracle_std (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.545 [0.540, 0.551] (33651 / 34900) | 0.581 [0.570, 0.591] (8504 / 8800) |
| mpg | same_state_oracle_rank (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.548 [0.542, 0.553] (33652 / 34900) | 0.605 [0.594, 0.615] (8517 / 8800) |
| no2 | same_state_oracle_std (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.528 [0.523, 0.533] (43258 / 44600) | 0.528 [0.519, 0.538] (10802 / 11200) |
| no2 | same_state_oracle_rank (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.527 [0.523, 0.532] (43167 / 44600) | 0.541 [0.532, 0.550] (10773 / 11200) |
| pm10 | same_state_oracle_std (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.475 [0.471, 0.480] (42856 / 44600) | 0.461 [0.452, 0.470] (10793 / 11200) |
| pm10 | same_state_oracle_rank (ORACLE) | 100 | 0.75 lower / 0.75 lower | 0.487 [0.482, 0.491] (42890 / 44600) | 0.478 [0.469, 0.488] (10809 / 11200) |
| qsar | same_state_oracle_std (ORACLE) | 100 | 0.25 lower / 0.75 lower | 0.504 [0.500, 0.509] (46518 / 48700) | 0.509 [0.499, 0.518] (11627 / 12200) |
| qsar | same_state_oracle_rank (ORACLE) | 100 | 0.25 lower / 0.75 lower | 0.511 [0.507, 0.516] (46520 / 48700) | 0.519 [0.510, 0.528] (11616 / 12200) |
| yacht | same_state_oracle_std (ORACLE) | 100 | 0.25 lower / 0.25 lower | 0.433 [0.427, 0.439] (22977 / 27500) | 0.445 [0.432, 0.457] (6178 / 6900) |
| yacht | same_state_oracle_rank (ORACLE) | 100 | 0.25 lower / 0.25 lower | 0.439 [0.432, 0.445] (22905 / 27500) | 0.436 [0.424, 0.448] (6196 / 6900) |

### 4. Share of rounds where the largest d_k is the best of the three arm weights, where the best fixed weight is w=0 or w=1

The cells table 2 leaves blank: datasets and budgets whose best fixed weight is w=0 or w=1. The arm scored is the weight in {0.25, 0.5, 0.75} with the lowest mean area at 100 seeds (matching budget), so chance stays 1/3; — where the best fixed weight is an arm (scored in table 2). Columns as in table 2.

| Dataset | Variant | Seeds | Best fixed (25% / full) | Arm scored (25% / full) | All rounds | First 25% of rounds | Distinct candidates, all rounds | Distinct candidates, first 25% | Chance |
|---|---|---|---|---|---|---|---|---|---|
| concrete_cs | same_state_oracle_std (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | Fixed w=0.75 / Fixed w=0.75 | 0.363 [0.353, 0.373] | 0.343 [0.324, 0.363] | 0.374 [0.359, 0.389] | 0.350 [0.323, 0.378] | 0.333 |
| concrete_cs | same_state_oracle_rank (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | Fixed w=0.75 / Fixed w=0.75 | 0.364 [0.354, 0.374] | 0.361 [0.341, 0.381] | 0.366 [0.351, 0.380] | 0.374 [0.346, 0.403] | 0.333 |
| concrete_flow | same_state_oracle_std (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | Fixed w=0.75 / Fixed w=0.75 | 0.353 [0.343, 0.363] | 0.359 [0.340, 0.379] | 0.338 [0.325, 0.351] | 0.339 [0.312, 0.367] | 0.333 |
| concrete_flow | same_state_oracle_rank (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | Fixed w=0.75 / Fixed w=0.75 | 0.358 [0.348, 0.367] | 0.363 [0.343, 0.383] | 0.341 [0.328, 0.354] | 0.340 [0.313, 0.369] | 0.333 |
| concrete_slump | same_state_oracle_std (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | Fixed w=0.75 / Fixed w=0.75 | 0.355 [0.345, 0.365] | 0.360 [0.341, 0.380] | 0.341 [0.328, 0.354] | 0.335 [0.309, 0.363] | 0.333 |
| concrete_slump | same_state_oracle_rank (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | Fixed w=0.75 / Fixed w=0.75 | 0.382 [0.372, 0.392] | 0.369 [0.349, 0.389] | 0.372 [0.359, 0.386] | 0.350 [0.323, 0.378] | 0.333 |
| dgp_three_regime | same_state_oracle_std (ORACLE) | 100 | Fixed w=1.00 / Fixed w=0.75 | Fixed w=0.75 / — | — | 0.358 [0.353, 0.363] | — | 0.347 [0.341, 0.353] | 0.333 |
| dgp_three_regime | same_state_oracle_rank (ORACLE) | 100 | Fixed w=1.00 / Fixed w=0.75 | Fixed w=0.75 / — | — | 0.354 [0.349, 0.359] | — | 0.336 [0.331, 0.342] | 0.333 |
| dgp_two_regime | same_state_oracle_std (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | Fixed w=0.75 / Fixed w=0.75 | 0.337 [0.333, 0.340] | 0.354 [0.348, 0.361] | 0.339 [0.336, 0.343] | 0.359 [0.353, 0.366] | 0.333 |
| dgp_two_regime | same_state_oracle_rank (ORACLE) | 100 | Fixed w=1.00 / Fixed w=1.00 | Fixed w=0.75 / Fixed w=0.75 | 0.340 [0.337, 0.343] | 0.342 [0.336, 0.348] | 0.343 [0.339, 0.346] | 0.342 [0.335, 0.348] | 0.333 |
| pm10 | same_state_oracle_std (ORACLE) | 100 | Fixed w=0.75 / Fixed w=0.00 | — / Fixed w=0.75 | 0.327 [0.322, 0.331] | — | 0.321 [0.316, 0.326] | — | 0.333 |
| pm10 | same_state_oracle_rank (ORACLE) | 100 | Fixed w=0.75 / Fixed w=0.00 | — / Fixed w=0.75 | 0.341 [0.337, 0.346] | — | 0.333 [0.328, 0.339] | — | 0.333 |

## Five-arm pass: mab_arms = [0, 0.25, 0.5, 0.75, 1] (var_collapse_rel label-free; same_state_oracle_std ORACLE)

Datasets: beer, bodyfat, concrete_cs, concrete_flow, concrete_slump, dgp_three_regime, dgp_two_regime, housing, mpg, no2, pm10, qsar, yacht. Seeds per dataset: beer 100, bodyfat 100, concrete_cs 100, concrete_flow 100, concrete_slump 100, dgp_three_regime 100, dgp_two_regime 100, housing 100, mpg 100, no2 100, pm10 100, qsar 100, yacht 100. Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.

### Change in area vs passive, mean over 13 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| var_collapse_rel, 5 arms | -6.06% | -2.30% |
| same_state_oracle_std (ORACLE), 5 arms | -7.23% | -3.14% |
| var_collapse_rel | -6.53% | -2.52% |
| same_state_oracle_std (ORACLE) | -7.10% | -2.91% |
| RandomArm (v2) | -6.16% | -2.33% |
| Fixed w=0.75 | -7.15% | -2.84% |
| best fixed weight | -8.66% | -3.27% |

### Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| var_collapse_rel, 5 arms | RandomArm (v2) | 3 / 3 / 7 | 3 / 2 / 8 |
| same_state_oracle_std (ORACLE), 5 arms | RandomArm (v2) | 4 / 0 / 9 | 11 / 0 / 2 |
| var_collapse_rel, 5 arms | Fixed w=0.75 | 3 / 5 / 5 | 3 / 4 / 6 |
| same_state_oracle_std (ORACLE), 5 arms | Fixed w=0.75 | 4 / 3 / 6 | 6 / 0 / 7 |
| var_collapse_rel, 5 arms | best fixed weight | 0 / 10 / 3 | 1 / 9 / 3 |
| same_state_oracle_std (ORACLE), 5 arms | best fixed weight | 2 / 6 / 5 | 4 / 1 / 8 |
| var_collapse_rel, 5 arms | var_collapse_rel | 2 / 2 / 9 | 2 / 2 / 9 |
| same_state_oracle_std (ORACLE), 5 arms | same_state_oracle_std (ORACLE) | 4 / 2 / 7 | 5 / 0 / 8 |

### Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | var_collapse_rel, 5 arms, 25% | var_collapse_rel, 5 arms, full | same_state_oracle_std (ORACLE), 5 arms, 25% | same_state_oracle_std (ORACLE), 5 arms, full |
|---|---|---|---|---|
| beer | -0.54% [-1.66%, +0.61%] tie | -0.19% [-0.61%, +0.23%] tie | -1.06% [-2.14%, +0.04%] tie | -0.50% [-0.93%, -0.08%] better |
| bodyfat | -0.41% [-2.09%, +1.36%] tie | -0.22% [-0.89%, +0.47%] tie | +0.17% [-1.84%, +2.23%] tie | -0.22% [-1.13%, +0.74%] tie |
| concrete_cs | -1.04% [-4.36%, +2.36%] tie | -0.55% [-1.98%, +0.87%] tie | -2.59% [-5.64%, +0.41%] tie | -1.84% [-3.17%, -0.55%] better |
| concrete_flow | +0.52% [-2.77%, +3.96%] tie | -0.10% [-1.35%, +1.17%] tie | -2.21% [-5.35%, +0.88%] tie | -1.80% [-3.07%, -0.56%] better |
| concrete_slump | -3.73% [-6.74%, -0.71%] better | -1.18% [-2.36%, -0.00%] better | -1.30% [-4.73%, +2.10%] tie | -1.86% [-3.23%, -0.48%] better |
| dgp_three_regime | -0.83% [-1.29%, -0.40%] better | -0.24% [-0.36%, -0.12%] better | -2.58% [-3.04%, -2.16%] better | -0.84% [-0.98%, -0.70%] better |
| dgp_two_regime | -0.70% [-1.10%, -0.33%] better | -0.25% [-0.38%, -0.13%] better | -1.43% [-1.85%, -1.03%] better | -0.63% [-0.78%, -0.49%] better |
| housing | -0.44% [-1.95%, +1.06%] tie | -0.05% [-0.64%, +0.52%] tie | -1.14% [-2.66%, +0.39%] tie | -0.66% [-1.25%, -0.07%] better |
| mpg | +0.77% [-0.21%, +1.76%] tie | +0.29% [-0.06%, +0.63%] tie | -1.20% [-2.09%, -0.31%] better | -0.67% [-1.02%, -0.32%] better |
| no2 | +0.91% [-0.05%, +1.87%] tie | +0.24% [-0.08%, +0.56%] tie | -0.56% [-1.50%, +0.38%] tie | -0.50% [-0.87%, -0.12%] better |
| pm10 | +1.67% [+0.83%, +2.50%] worse | +0.66% [+0.34%, +0.98%] worse | -1.21% [-2.05%, -0.34%] better | -0.58% [-0.89%, -0.27%] better |
| qsar | +0.81% [+0.08%, +1.54%] worse | +0.27% [-0.01%, +0.54%] tie | -0.69% [-1.44%, +0.04%] tie | -0.58% [-0.86%, -0.31%] better |
| yacht | +4.30% [+2.73%, +5.96%] worse | +1.62% [+1.01%, +2.25%] worse | +1.16% [-0.67%, +2.97%] tie | -0.18% [-0.88%, +0.50%] tie |

### Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | var_collapse_rel, 5 arms, 25% | var_collapse_rel, 5 arms, full | same_state_oracle_std (ORACLE), 5 arms, 25% | same_state_oracle_std (ORACLE), 5 arms, full |
|---|---|---|---|---|
| beer | -1.69% [-2.90%, -0.44%] better | -0.62% [-1.07%, -0.17%] better | -2.20% [-3.29%, -1.12%] better | -0.93% [-1.35%, -0.51%] better |
| bodyfat | +1.15% [-0.71%, +3.10%] tie | +0.61% [-0.09%, +1.35%] tie | +1.73% [+0.21%, +3.37%] worse | +0.61% [-0.08%, +1.35%] tie |
| concrete_cs | +2.19% [-1.22%, +5.74%] tie | +1.11% [-0.20%, +2.46%] tie | +0.59% [-2.28%, +3.46%] tie | -0.20% [-1.38%, +1.01%] tie |
| concrete_flow | +3.97% [+0.57%, +7.56%] worse | +1.55% [+0.32%, +2.85%] worse | +1.14% [-1.47%, +3.88%] tie | -0.17% [-1.18%, +0.91%] tie |
| concrete_slump | +1.22% [-1.65%, +4.27%] tie | +0.87% [-0.22%, +1.98%] tie | +3.76% [+0.41%, +7.13%] worse | +0.18% [-1.04%, +1.41%] tie |
| dgp_three_regime | -1.44% [-1.99%, -0.91%] better | -0.39% [-0.54%, -0.24%] better | -3.18% [-3.69%, -2.70%] better | -0.99% [-1.15%, -0.84%] better |
| dgp_two_regime | -1.11% [-1.50%, -0.74%] better | -0.41% [-0.54%, -0.29%] better | -1.84% [-2.24%, -1.44%] better | -0.79% [-0.94%, -0.63%] better |
| housing | -0.14% [-1.54%, +1.26%] tie | +0.36% [-0.14%, +0.87%] tie | -0.85% [-2.31%, +0.60%] tie | -0.25% [-0.81%, +0.32%] tie |
| mpg | +3.37% [+2.28%, +4.52%] worse | +1.19% [+0.80%, +1.57%] worse | +1.35% [+0.35%, +2.38%] worse | +0.22% [-0.14%, +0.60%] tie |
| no2 | +0.60% [-0.40%, +1.59%] tie | +0.18% [-0.19%, +0.54%] tie | -0.86% [-1.76%, +0.01%] tie | -0.56% [-0.90%, -0.22%] better |
| pm10 | +2.00% [+1.05%, +2.97%] worse | +0.79% [+0.42%, +1.18%] worse | -0.90% [-1.74%, -0.05%] better | -0.46% [-0.78%, -0.13%] better |
| qsar | +1.25% [+0.33%, +2.13%] worse | +0.20% [-0.15%, +0.53%] tie | -0.26% [-1.27%, +0.66%] tie | -0.64% [-1.03%, -0.29%] better |
| yacht | +4.48% [+2.75%, +6.27%] worse | +1.86% [+1.20%, +2.54%] worse | +1.33% [-0.58%, +3.19%] tie | +0.05% [-0.65%, +0.76%] tie |

### Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | var_collapse_rel, 5 arms, 25% | var_collapse_rel, 5 arms, full | same_state_oracle_std (ORACLE), 5 arms, 25% | same_state_oracle_std (ORACLE), 5 arms, full |
|---|---|---|---|---|---|---|
| beer | Fixed w=0.25 | Fixed w=0.25 | +0.38% [-0.82%, +1.55%] tie | +0.26% [-0.18%, +0.72%] tie | -0.15% [-1.32%, +1.02%] tie | -0.05% [-0.51%, +0.41%] tie |
| bodyfat | Fixed w=0.75 | Fixed w=0.75 | +1.15% [-0.71%, +3.10%] tie | +0.61% [-0.09%, +1.35%] tie | +1.73% [+0.21%, +3.37%] worse | +0.61% [-0.08%, +1.35%] tie |
| concrete_cs | Fixed w=1.00 | Fixed w=1.00 | +6.10% [+2.60%, +9.85%] worse | +2.97% [+1.65%, +4.35%] worse | +4.44% [+1.39%, +7.55%] worse | +1.64% [+0.41%, +2.87%] worse |
| concrete_flow | Fixed w=1.00 | Fixed w=1.00 | +8.25% [+4.58%, +12.17%] worse | +2.54% [+1.17%, +3.93%] worse | +5.31% [+2.56%, +8.21%] worse | +0.80% [-0.29%, +1.93%] tie |
| concrete_slump | Fixed w=1.00 | Fixed w=1.00 | +4.34% [+1.25%, +7.64%] worse | +1.05% [-0.32%, +2.44%] tie | +6.96% [+3.84%, +10.19%] worse | +0.36% [-1.05%, +1.77%] tie |
| dgp_three_regime | Fixed w=1.00 | Fixed w=0.75 | +0.89% [+0.47%, +1.35%] worse | -0.39% [-0.54%, -0.24%] better | -0.89% [-1.22%, -0.57%] better | -0.99% [-1.15%, -0.84%] better |
| dgp_two_regime | Fixed w=1.00 | Fixed w=1.00 | +0.60% [+0.38%, +0.83%] worse | +0.14% [+0.03%, +0.25%] worse | -0.14% [-0.36%, +0.10%] tie | -0.24% [-0.36%, -0.12%] better |
| housing | Fixed w=0.25 | Fixed w=0.25 | +1.55% [-0.17%, +3.30%] tie | +0.59% [+0.01%, +1.18%] worse | +0.83% [-0.96%, +2.72%] tie | -0.03% [-0.67%, +0.64%] tie |
| mpg | Fixed w=0.75 | Fixed w=0.75 | +3.37% [+2.28%, +4.52%] worse | +1.19% [+0.80%, +1.57%] worse | +1.35% [+0.35%, +2.38%] worse | +0.22% [-0.14%, +0.60%] tie |
| no2 | Fixed w=0.50 | Fixed w=0.50 | +1.56% [+0.59%, +2.53%] worse | +0.37% [+0.03%, +0.71%] worse | +0.08% [-0.74%, +0.89%] tie | -0.37% [-0.70%, -0.04%] better |
| pm10 | Fixed w=0.75 | Fixed w=0.00 | +2.00% [+1.05%, +2.97%] worse | +0.89% [+0.34%, +1.44%] worse | -0.90% [-1.74%, -0.05%] better | -0.36% [-0.79%, +0.09%] tie |
| qsar | Fixed w=0.75 | Fixed w=0.25 | +1.25% [+0.33%, +2.13%] worse | +0.43% [+0.18%, +0.69%] worse | -0.26% [-1.27%, +0.66%] tie | -0.41% [-0.74%, -0.08%] better |
| yacht | Fixed w=0.25 | Fixed w=0.25 | +6.26% [+4.56%, +8.00%] worse | +2.64% [+1.89%, +3.41%] worse | +3.06% [+0.80%, +5.36%] worse | +0.81% [-0.03%, +1.67%] tie |

### Per dataset: var_collapse_rel, 5 arms vs var_collapse_rel (% of reference area [95% CI])

Paired on the seeds both have.

| Dataset | Seeds | First 25% | Full budget |
|---|---|---|---|
| beer | 100 | -0.53% [-1.71%, +0.67%] tie | -0.22% [-0.64%, +0.21%] tie |
| bodyfat | 100 | -0.98% [-2.79%, +0.84%] tie | -0.41% [-1.07%, +0.27%] tie |
| concrete_cs | 100 | -0.28% [-3.67%, +3.22%] tie | -0.11% [-1.48%, +1.31%] tie |
| concrete_flow | 100 | +2.40% [-0.78%, +5.69%] tie | +0.67% [-0.56%, +1.95%] tie |
| concrete_slump | 100 | -0.81% [-3.52%, +1.94%] tie | -0.03% [-1.08%, +1.02%] tie |
| dgp_three_regime | 100 | -0.46% [-0.85%, -0.08%] better | -0.12% [-0.23%, -0.01%] better |
| dgp_two_regime | 100 | -0.75% [-1.24%, -0.30%] better | -0.27% [-0.44%, -0.12%] better |
| housing | 100 | +0.13% [-1.43%, +1.69%] tie | +0.28% [-0.31%, +0.88%] tie |
| mpg | 100 | +0.37% [-0.70%, +1.48%] tie | +0.20% [-0.18%, +0.58%] tie |
| no2 | 100 | +0.37% [-0.51%, +1.25%] tie | +0.13% [-0.18%, +0.44%] tie |
| pm10 | 100 | +1.17% [+0.33%, +1.99%] worse | +0.54% [+0.22%, +0.87%] worse |
| qsar | 100 | +0.93% [-0.01%, +1.86%] tie | +0.24% [-0.10%, +0.57%] tie |
| yacht | 100 | +5.00% [+3.40%, +6.70%] worse | +2.03% [+1.38%, +2.70%] worse |

### Per dataset: same_state_oracle_std (ORACLE), 5 arms vs same_state_oracle_std (ORACLE) (% of reference area [95% CI])

Paired on the seeds both have.

| Dataset | Seeds | First 25% | Full budget |
|---|---|---|---|
| beer | 100 | -0.62% [-1.77%, +0.58%] tie | -0.24% [-0.68%, +0.23%] tie |
| bodyfat | 100 | +0.35% [-1.57%, +2.24%] tie | -0.14% [-0.92%, +0.65%] tie |
| concrete_cs | 100 | -3.58% [-5.91%, -1.31%] better | -1.64% [-2.62%, -0.66%] better |
| concrete_flow | 100 | +0.16% [-2.11%, +2.51%] tie | -0.17% [-1.18%, +0.87%] tie |
| concrete_slump | 100 | +3.15% [+0.57%, +5.73%] worse | +0.61% [-0.51%, +1.74%] tie |
| dgp_three_regime | 100 | -1.30% [-1.62%, -1.02%] better | -0.46% [-0.57%, -0.37%] better |
| dgp_two_regime | 100 | -0.67% [-0.99%, -0.34%] better | -0.39% [-0.53%, -0.24%] better |
| housing | 100 | +0.05% [-1.31%, +1.39%] tie | +0.02% [-0.50%, +0.54%] tie |
| mpg | 100 | +0.61% [-0.53%, +1.78%] tie | +0.07% [-0.34%, +0.47%] tie |
| no2 | 100 | -0.18% [-0.98%, +0.60%] tie | -0.25% [-0.56%, +0.05%] tie |
| pm10 | 100 | -1.04% [-1.86%, -0.20%] better | -0.50% [-0.83%, -0.15%] better |
| qsar | 100 | -0.40% [-1.20%, +0.37%] tie | -0.46% [-0.75%, -0.19%] better |
| yacht | 100 | +2.16% [+0.53%, +3.80%] worse | +0.51% [-0.11%, +1.17%] tie |

### Median final pulls, w=0 / 0.25 / 0.5 / 0.75 / 1 (most-pulled arm)

| Dataset | var_collapse_rel, 5 arms | same_state_oracle_std (ORACLE), 5 arms | Best fixed (25%) | Best fixed (full) |
|---|---|---|---|---|
| beer | 76 / 76.5 / 66 / 53.5 / 49 (w=0.25) | 75 / 21.5 / 21.5 / 15.5 / 22 (w=0) | Fixed w=0.25 | Fixed w=0.25 |
| bodyfat | 43.5 / 30 / 31 / 40.5 / 39.5 (w=0) | 17 / 17.5 / 14 / 50 / 39 (w=0.75) | Fixed w=0.75 | Fixed w=0.75 |
| concrete_cs | 12 / 14 / 16 / 20 / 25 (w=1) | 15 / 6 / 4 / 7 / 11.5 (w=0) | Fixed w=1.00 | Fixed w=1.00 |
| concrete_flow | 13 / 14 / 16 / 22 / 24 (w=1) | 12 / 8 / 10 / 9 / 11 (w=0) | Fixed w=1.00 | Fixed w=1.00 |
| concrete_slump | 12 / 14 / 16 / 21 / 24 (w=1) | 5 / 6.5 / 9 / 7.5 / 9.5 (w=1) | Fixed w=1.00 | Fixed w=1.00 |
| dgp_three_regime | 285.5 / 399.5 / 265 / 207.5 / 129.5 (w=0.25) | 409.5 / 49 / 30 / 30 / 135.5 (w=0) | Fixed w=1.00 | Fixed w=0.75 |
| dgp_two_regime | 289 / 190.5 / 129 / 122 / 141 (w=0) | 345.5 / 31 / 9.5 / 36 / 114 (w=0) | Fixed w=1.00 | Fixed w=1.00 |
| housing | 101 / 105.5 / 84.5 / 69.5 / 59 (w=0.25) | 17 / 33.5 / 41.5 / 33 / 13.5 (w=0.5) | Fixed w=0.25 | Fixed w=0.25 |
| mpg | 58.5 / 59 / 65.5 / 67.5 / 79 (w=1) | 10 / 4 / 12 / 56 / 40 (w=0.75) | Fixed w=0.75 | Fixed w=0.75 |
| no2 | 74 / 79 / 89 / 104.5 / 86 (w=0.75) | 47 / 25 / 31.5 / 24 / 43 (w=0) | Fixed w=0.50 | Fixed w=0.50 |
| pm10 | 76 / 79 / 85.5 / 109 / 82.5 (w=0.75) | 226.5 / 14.5 / 14.5 / 10.5 / 9 (w=0) | Fixed w=0.75 | Fixed w=0.00 |
| qsar | 81 / 84.5 / 99 / 100.5 / 97.5 (w=0.75) | 83.5 / 15 / 32 / 46 / 54 (w=0) | Fixed w=0.75 | Fixed w=0.25 |
| yacht | 46 / 48 / 52 / 55 / 61.5 (w=1) | 4 / 12.5 / 12.5 / 101.5 / 14.5 (w=0.75) | Fixed w=0.25 | Fixed w=0.25 |

### Most-pulled arm per seed: share of seeds, w=0 / 0.25 / 0.5 / 0.75 / 1

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | var_collapse_rel, 5 arms | same_state_oracle_std (ORACLE), 5 arms |
|---|---|---|
| beer | 0.39 / 0.38 / 0.19 / 0.03 / 0.01 | 0.40 / 0.14 / 0.19 / 0.14 / 0.13 |
| bodyfat | 0.30 / 0.10 / 0.14 / 0.24 / 0.22 | 0.17 / 0.21 / 0.14 / 0.23 / 0.25 |
| concrete_cs | 0.00 / 0.01 / 0.12 / 0.32 / 0.55 | 0.28 / 0.15 / 0.14 / 0.15 / 0.28 |
| concrete_flow | 0.00 / 0.04 / 0.09 / 0.39 / 0.48 | 0.26 / 0.12 / 0.27 / 0.15 / 0.20 |
| concrete_slump | 0.01 / 0.02 / 0.07 / 0.40 / 0.50 | 0.26 / 0.20 / 0.22 / 0.12 / 0.20 |
| dgp_three_regime | 0.23 / 0.60 / 0.15 / 0.02 / 0.00 | 0.47 / 0.15 / 0.06 / 0.05 / 0.27 |
| dgp_two_regime | 0.71 / 0.24 / 0.01 / 0.01 / 0.03 | 0.48 / 0.08 / 0.07 / 0.13 / 0.24 |
| housing | 0.35 / 0.32 / 0.24 / 0.07 / 0.02 | 0.26 / 0.14 / 0.22 / 0.18 / 0.20 |
| mpg | 0.05 / 0.12 / 0.19 / 0.26 / 0.38 | 0.21 / 0.11 / 0.11 / 0.29 / 0.28 |
| no2 | 0.03 / 0.07 / 0.24 / 0.42 / 0.24 | 0.22 / 0.16 / 0.24 / 0.13 / 0.25 |
| pm10 | 0.01 / 0.05 / 0.27 / 0.47 / 0.20 | 0.52 / 0.15 / 0.11 / 0.14 / 0.08 |
| qsar | 0.06 / 0.10 / 0.28 / 0.32 / 0.24 | 0.32 / 0.14 / 0.13 / 0.17 / 0.24 |
| yacht | 0.18 / 0.15 / 0.21 / 0.16 / 0.30 | 0.04 / 0.10 / 0.20 / 0.46 / 0.20 |
| Datasets where w=0.75 is the most common most-pulled arm | 3 / 13 | 2 / 13 |

### Leader after the opening

Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share of seeds whose most-pulled arm is the leader at the first round whose logged means include the credit for every pull of rounds 0 to K - 1 (K arms; rounds 0-2 with three) / median over seeds of the last round at which the leader changed. That round is K - 1 when a pull is credited in its own round and K - 1 + k when the credit arrives k rounds later (multistep_k; k = 1 for drop_rem); the last row gives it. Under delayed credit, arms not yet credited have mean 0.

| Dataset | var_collapse_rel, 5 arms | same_state_oracle_std (ORACLE), 5 arms |
|---|---|---|
| beer | 0.83 / 9.5 | 0.26 / 252 |
| bodyfat | 0.36 / 9 | 0.15 / 179 |
| concrete_cs | 0.90 / 4 | 0.32 / 67.5 |
| concrete_flow | 0.88 / 4.5 | 0.32 / 66 |
| concrete_slump | 0.90 / 4 | 0.22 / 62 |
| dgp_three_regime | 0.57 / 12 | 0.23 / 656.5 |
| dgp_two_regime | 0.61 / 13 | 0.27 / 598 |
| housing | 0.58 / 13.5 | 0.24 / 271 |
| mpg | 0.63 / 8 | 0.22 / 221 |
| no2 | 0.82 / 10.5 | 0.23 / 321 |
| pm10 | 0.93 / 11 | 0.20 / 257.5 |
| qsar | 0.72 / 11 | 0.34 / 391 |
| yacht | 0.64 / 16 | 0.25 / 168 |
| Round the leader is read at | 4 | 4 |

### Scale check: opening rewards against rounds 10-50

Median |reward| over rounds 0-2 divided by the median |reward| over rounds 10-50, all seeds pooled; rewards are every reward credited in those rounds (one per round under bandit feedback, one per arm under full information). The last two columns give the same ratio for the pulled candidate's relative and absolute variance drop, pooled over the variants.

| Dataset | var_collapse_rel, 5 arms, reward | Relative drop, pulled candidate | Absolute drop, pulled candidate |
|---|---|---|---|
| beer | 24.3 | 24.3 | 5.66e+03 |
| bodyfat | 4.24 | 4.24 | 3.74e+03 |
| concrete_cs | 11.7 | 11.7 | 1.27e+04 |
| concrete_flow | 10.7 | 10.7 | 1.24e+04 |
| concrete_slump | 10.7 | 10.7 | 1.2e+04 |
| dgp_three_regime | 6.44 | 6.44 | 42.7 |
| dgp_two_regime | 8.62 | 8.62 | 56.1 |
| housing | 14 | 14 | 1.31e+04 |
| mpg | 12.5 | 12.5 | 4.42e+03 |
| no2 | 14.4 | 14.4 | 8.64e+03 |
| pm10 | 15 | 15 | 9.22e+03 |
| qsar | 15.4 | 15.4 | 1.56e+04 |
| yacht | 16 | 16 | 2.15e+04 |
| Under 20 on every dataset | no |  |  |

### Same-state checks

- same_state_oracle_std (ORACLE), 5 arms: pulled arm's same-state test RMSE equal to the next round's test RMSE on 550100 / 550100 rounds; arm chosen among tied means on 3232 / 550100 rounds (round 0, w=0.5 by convention, included).

### Most-pulled arm equal to the best fixed weight: share of seeds

Most-pulled arm per seed = argmax of final pulls (ties to the lower weight); best fixed weight per budget as in the tables above. The three-arm runs are the same variant and seeds with arms {0.25, 0.5, 0.75}; — where the best fixed weight is not one of their arms. Chance = 1/5 with five arms, 1/3 with three.

| Dataset | Best fixed (25%) | Best fixed (full) | var_collapse_rel, 5 arms, 25% | var_collapse_rel, 5 arms, full | var_collapse_rel, 25% | var_collapse_rel, full | same_state_oracle_std (ORACLE), 5 arms, 25% | same_state_oracle_std (ORACLE), 5 arms, full | same_state_oracle_std (ORACLE), 25% | same_state_oracle_std (ORACLE), full |
|---|---|---|---|---|---|---|---|---|---|---|
| beer | Fixed w=0.25 | Fixed w=0.25 | 0.38 | 0.38 | 0.45 | 0.45 | 0.14 | 0.14 | 0.44 | 0.44 |
| bodyfat | Fixed w=0.75 | Fixed w=0.75 | 0.24 | 0.24 | 0.30 | 0.30 | 0.23 | 0.23 | 0.44 | 0.44 |
| concrete_cs | Fixed w=1.00 | Fixed w=1.00 | 0.55 | 0.55 | — | — | 0.28 | 0.28 | — | — |
| concrete_flow | Fixed w=1.00 | Fixed w=1.00 | 0.48 | 0.48 | — | — | 0.20 | 0.20 | — | — |
| concrete_slump | Fixed w=1.00 | Fixed w=1.00 | 0.50 | 0.50 | — | — | 0.20 | 0.20 | — | — |
| dgp_three_regime | Fixed w=1.00 | Fixed w=0.75 | 0.00 | 0.02 | — | 0.05 | 0.27 | 0.05 | — | 0.42 |
| dgp_two_regime | Fixed w=1.00 | Fixed w=1.00 | 0.03 | 0.03 | — | — | 0.24 | 0.24 | — | — |
| housing | Fixed w=0.25 | Fixed w=0.25 | 0.32 | 0.32 | 0.48 | 0.48 | 0.14 | 0.14 | 0.34 | 0.34 |
| mpg | Fixed w=0.75 | Fixed w=0.75 | 0.26 | 0.26 | 0.45 | 0.45 | 0.29 | 0.29 | 0.43 | 0.43 |
| no2 | Fixed w=0.50 | Fixed w=0.50 | 0.24 | 0.24 | 0.31 | 0.31 | 0.24 | 0.24 | 0.30 | 0.30 |
| pm10 | Fixed w=0.75 | Fixed w=0.00 | 0.47 | 0.01 | 0.57 | — | 0.14 | 0.52 | 0.21 | — |
| qsar | Fixed w=0.75 | Fixed w=0.25 | 0.32 | 0.10 | 0.40 | 0.28 | 0.17 | 0.14 | 0.37 | 0.40 |
| yacht | Fixed w=0.25 | Fixed w=0.25 | 0.15 | 0.15 | 0.29 | 0.29 | 0.10 | 0.10 | 0.14 | 0.14 |
