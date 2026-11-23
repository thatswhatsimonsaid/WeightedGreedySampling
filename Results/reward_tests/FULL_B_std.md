# Test B_std: same-state comparison, standardized or ranked across arms, no forced opening (ORACLE: pool labels and held-out test RMSE)

Datasets: beer, bodyfat, concrete_cs, concrete_flow, concrete_slump, dgp_three_regime, dgp_two_regime, housing, mpg, no2, pm10, qsar, yacht. Seeds per dataset: beer 100, bodyfat 100, concrete_cs 100, concrete_flow 100, concrete_slump 100, dgp_three_regime 100, dgp_two_regime 100, housing 100, mpg 100, no2 100, pm10 100, qsar 100, yacht 100. Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.

## Change in area vs passive, mean over 13 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| same_state_oracle_std (ORACLE) | -7.10% | -2.91% |
| same_state_oracle_rank (ORACLE) | -7.10% | -2.94% |
| drop_rem, Step 2 (ORACLE) | -6.38% | -2.45% |
| RandomArm (v2) | -6.16% | -2.33% |
| Fixed w=0.75 | -7.15% | -2.84% |
| best fixed weight | -8.66% | -3.27% |

## Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| same_state_oracle_std (ORACLE) | RandomArm (v2) | 4 / 0 / 9 | 7 / 0 / 6 |
| same_state_oracle_rank (ORACLE) | RandomArm (v2) | 4 / 0 / 9 | 7 / 0 / 6 |
| same_state_oracle_std (ORACLE) | Fixed w=0.75 | 3 / 1 / 9 | 3 / 2 / 8 |
| same_state_oracle_rank (ORACLE) | Fixed w=0.75 | 3 / 1 / 9 | 4 / 1 / 8 |
| same_state_oracle_std (ORACLE) | best fixed weight | 0 / 5 / 8 | 1 / 3 / 9 |
| same_state_oracle_rank (ORACLE) | best fixed weight | 0 / 5 / 8 | 1 / 2 / 10 |
| same_state_oracle_std (ORACLE) | drop_rem, Step 2 (ORACLE) | 5 / 0 / 8 | 8 / 0 / 5 |

## Per dataset vs RandomArm (v2) (% of reference area [95% CI])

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

## Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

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

## Per dataset vs best fixed weight (% of reference area [95% CI])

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

## Per dataset: same_state_oracle_std (ORACLE) vs drop_rem, Step 2 (ORACLE) (% of reference area [95% CI])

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

## Median final pulls, w=0.25 / 0.5 / 0.75 (most-pulled arm)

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

## Most-pulled arm per seed: share of seeds, w=0.25 / 0.5 / 0.75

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

## Leader after the opening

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

## Same-state checks

- same_state_oracle_std (ORACLE): pulled arm's same-state test RMSE equal to the next round's test RMSE on 550100 / 550100 rounds; arm chosen among tied means on 3461 / 550100 rounds (round 0, w=0.5 by convention, included).
- same_state_oracle_rank (ORACLE): pulled arm's same-state test RMSE equal to the next round's test RMSE on 550100 / 550100 rounds; arm chosen among tied means on 9300 / 550100 rounds (round 0, w=0.5 by convention, included).

## Pulls of same_state_oracle_std (ORACLE) and same_state_oracle_rank (ORACLE)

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
