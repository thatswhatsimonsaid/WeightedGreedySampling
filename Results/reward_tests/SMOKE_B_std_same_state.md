# Test B_std: same-state comparison, standardized or ranked across arms, no forced opening (ORACLE: pool labels and held-out test RMSE)

Datasets: bodyfat, concrete_slump, mpg. Seeds per dataset: bodyfat 20, concrete_slump 20, mpg 20. Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.

## Change in area vs passive, mean over 3 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| same_state_oracle_std (ORACLE) | -14.55% | -6.22% |
| same_state_oracle_rank (ORACLE) | -14.56% | -6.22% |
| RandomArm (v2) | -10.95% | -4.02% |
| Fixed w=0.75 | -15.19% | -6.41% |
| best fixed weight | -16.69% | -6.75% |

## Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| same_state_oracle_std (ORACLE) | RandomArm (v2) | 1 / 0 / 2 | 2 / 0 / 1 |
| same_state_oracle_rank (ORACLE) | RandomArm (v2) | 1 / 0 / 2 | 2 / 0 / 1 |
| same_state_oracle_std (ORACLE) | Fixed w=0.75 | 0 / 0 / 3 | 0 / 0 / 3 |
| same_state_oracle_rank (ORACLE) | Fixed w=0.75 | 0 / 1 / 2 | 0 / 1 / 2 |
| same_state_oracle_std (ORACLE) | best fixed weight | 0 / 1 / 2 | 0 / 0 / 3 |
| same_state_oracle_rank (ORACLE) | best fixed weight | 0 / 1 / 2 | 0 / 1 / 2 |

## Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | same_state_oracle_std (ORACLE), 25% | same_state_oracle_std (ORACLE), full | same_state_oracle_rank (ORACLE), 25% | same_state_oracle_rank (ORACLE), full |
|---|---|---|---|---|
| bodyfat | -2.97% [-7.51%, +1.05%] tie | -0.92% [-2.47%, +0.58%] tie | -3.62% [-7.88%, +0.15%] tie | -1.81% [-3.24%, -0.48%] better |
| concrete_slump | -7.89% [-14.70%, -2.23%] better | -5.28% [-8.24%, -2.56%] better | -8.37% [-15.11%, -2.68%] better | -4.70% [-7.67%, -1.99%] better |
| mpg | -1.20% [-3.19%, +0.87%] tie | -0.64% [-1.26%, -0.00%] better | -0.17% [-2.26%, +2.00%] tie | -0.36% [-1.02%, +0.33%] tie |

## Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | same_state_oracle_std (ORACLE), 25% | same_state_oracle_std (ORACLE), full | same_state_oracle_rank (ORACLE), 25% | same_state_oracle_rank (ORACLE), full |
|---|---|---|---|---|
| bodyfat | -0.04% [-2.44%, +2.25%] tie | +0.42% [-0.41%, +1.29%] tie | -0.72% [-2.87%, +1.35%] tie | -0.48% [-1.21%, +0.20%] tie |
| concrete_slump | +0.65% [-5.10%, +6.99%] tie | -0.34% [-2.48%, +1.80%] tie | +0.13% [-5.45%, +6.41%] tie | +0.27% [-1.71%, +2.34%] tie |
| mpg | +1.53% [-0.24%, +3.39%] tie | +0.51% [-0.06%, +1.04%] tie | +2.58% [+0.54%, +4.81%] worse | +0.79% [+0.21%, +1.39%] worse |

## Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | same_state_oracle_std (ORACLE), 25% | same_state_oracle_std (ORACLE), full | same_state_oracle_rank (ORACLE), 25% | same_state_oracle_rank (ORACLE), full |
|---|---|---|---|---|---|---|
| bodyfat | Fixed w=0.75 | Fixed w=1.00 | -0.04% [-2.44%, +2.25%] tie | +0.54% [-0.86%, +1.84%] tie | -0.72% [-2.87%, +1.35%] tie | -0.36% [-1.52%, +0.75%] tie |
| concrete_slump | Fixed w=1.00 | Fixed w=1.00 | +6.32% [+0.23%, +13.64%] worse | +0.66% [-1.90%, +3.29%] tie | +5.77% [-0.37%, +13.10%] tie | +1.27% [-1.20%, +3.81%] tie |
| mpg | Fixed w=0.75 | Fixed w=0.75 | +1.53% [-0.24%, +3.39%] tie | +0.51% [-0.06%, +1.04%] tie | +2.58% [+0.54%, +4.81%] worse | +0.79% [+0.21%, +1.39%] worse |

## Median final pulls, w=0.25 / 0.5 / 0.75 (most-pulled arm)

| Dataset | same_state_oracle_std (ORACLE) | same_state_oracle_rank (ORACLE) | Best fixed (25%) | Best fixed (full) |
|---|---|---|---|---|
| bodyfat | 72.5 / 33.5 / 79 (w=0.75) | 28.5 / 80 / 82 (w=0.75) | Fixed w=0.75 | Fixed w=1.00 |
| concrete_slump | 21.5 / 11.5 / 40.5 (w=0.75) | 22.5 / 5.5 / 40.5 (w=0.75) | Fixed w=1.00 | Fixed w=1.00 |
| mpg | 35.5 / 167.5 / 97 (w=0.5) | 27 / 197 / 54 (w=0.5) | Fixed w=0.75 | Fixed w=0.75 |

## Most-pulled arm per seed: share of seeds, w=0.25 / 0.5 / 0.75

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | same_state_oracle_std (ORACLE) | same_state_oracle_rank (ORACLE) |
|---|---|---|
| bodyfat | 0.50 / 0.15 / 0.35 | 0.20 / 0.45 / 0.35 |
| concrete_slump | 0.35 / 0.15 / 0.50 | 0.35 / 0.25 / 0.40 |
| mpg | 0.10 / 0.50 / 0.40 | 0.25 / 0.55 / 0.20 |
| Datasets where w=0.75 is the most common most-pulled arm | 1 / 3 | 1 / 3 |

## Leader after the opening

Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share of seeds whose most-pulled arm is the leader at the first round whose logged means include the credit for every pull of rounds 0-2 / median over seeds of the last round at which the leader changed. That round is 2 when a pull is credited in its own round and 2 + k when the credit arrives k rounds later (multistep_k; k = 1 for drop_rem); the last row gives it. Under delayed credit, arms not yet credited have mean 0.

| Dataset | same_state_oracle_std (ORACLE) | same_state_oracle_rank (ORACLE) |
|---|---|---|
| bodyfat | 0.25 / 180 | 0.30 / 163.5 |
| concrete_slump | 0.35 / 47.5 | 0.25 / 50.5 |
| mpg | 0.40 / 169 | 0.30 / 236.5 |
| Round the leader is read at | 2 | 2 |

## Same-state checks

- same_state_oracle_std (ORACLE): pulled arm's same-state test RMSE equal to the next round's test RMSE on 13260 / 13260 rounds; arm chosen among tied means on 171 / 13260 rounds (round 0, w=0.5 by convention, included).
- same_state_oracle_rank (ORACLE): pulled arm's same-state test RMSE equal to the next round's test RMSE on 13260 / 13260 rounds; arm chosen among tied means on 405 / 13260 rounds (round 0, w=0.5 by convention, included).
