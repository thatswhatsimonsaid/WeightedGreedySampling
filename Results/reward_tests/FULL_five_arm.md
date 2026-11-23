# Five-arm pass: mab_arms = [0, 0.25, 0.5, 0.75, 1] (var_collapse_rel label-free; same_state_oracle_std ORACLE)

Datasets: beer, bodyfat, concrete_cs, concrete_flow, concrete_slump, dgp_three_regime, dgp_two_regime, housing, mpg, no2, pm10, qsar, yacht. Seeds per dataset: beer 100, bodyfat 100, concrete_cs 100, concrete_flow 100, concrete_slump 100, dgp_three_regime 100, dgp_two_regime 100, housing 100, mpg 100, no2 100, pm10 100, qsar 100, yacht 100. Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.

## Change in area vs passive, mean over 13 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| var_collapse_rel, 5 arms | -6.06% | -2.30% |
| same_state_oracle_std (ORACLE), 5 arms | -7.23% | -3.14% |
| var_collapse_rel | -6.53% | -2.52% |
| same_state_oracle_std (ORACLE) | -7.10% | -2.91% |
| RandomArm (v2) | -6.16% | -2.33% |
| Fixed w=0.75 | -7.15% | -2.84% |
| best fixed weight | -8.66% | -3.27% |

## Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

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

## Per dataset vs RandomArm (v2) (% of reference area [95% CI])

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

## Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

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

## Per dataset vs best fixed weight (% of reference area [95% CI])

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

## Per dataset: var_collapse_rel, 5 arms vs var_collapse_rel (% of reference area [95% CI])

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

## Per dataset: same_state_oracle_std (ORACLE), 5 arms vs same_state_oracle_std (ORACLE) (% of reference area [95% CI])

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

## Median final pulls, w=0 / 0.25 / 0.5 / 0.75 / 1 (most-pulled arm)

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

## Most-pulled arm per seed: share of seeds, w=0 / 0.25 / 0.5 / 0.75 / 1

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

## Leader after the opening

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

## Scale check: opening rewards against rounds 10-50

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

## Same-state checks

- same_state_oracle_std (ORACLE), 5 arms: pulled arm's same-state test RMSE equal to the next round's test RMSE on 550100 / 550100 rounds; arm chosen among tied means on 3232 / 550100 rounds (round 0, w=0.5 by convention, included).

## Most-pulled arm equal to the best fixed weight: share of seeds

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
