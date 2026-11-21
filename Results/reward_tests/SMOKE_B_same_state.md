# Test B: same-state comparison (ORACLE: pool labels and held-out test RMSE)

Datasets: bodyfat, concrete_slump, mpg. Seeds per dataset: bodyfat 20, concrete_slump 20, mpg 20. Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.

## Change in area vs passive, mean over 3 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| same_state_oracle (ORACLE) | -14.22% | -5.89% |
| same_state_oracle_raw (ORACLE) | -14.22% | -5.89% |
| RandomArm (v2) | -10.95% | -4.02% |
| Fixed w=0.75 | -15.19% | -6.41% |
| best fixed weight | -16.69% | -6.75% |

## Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| same_state_oracle (ORACLE) | RandomArm (v2) | 2 / 0 / 1 | 3 / 0 / 0 |
| same_state_oracle_raw (ORACLE) | RandomArm (v2) | 2 / 0 / 1 | 3 / 0 / 0 |
| same_state_oracle (ORACLE) | Fixed w=0.75 | 0 / 0 / 3 | 0 / 0 / 3 |
| same_state_oracle_raw (ORACLE) | Fixed w=0.75 | 0 / 0 / 3 | 0 / 0 / 3 |
| same_state_oracle (ORACLE) | best fixed weight | 0 / 1 / 2 | 0 / 0 / 3 |
| same_state_oracle_raw (ORACLE) | best fixed weight | 0 / 1 / 2 | 0 / 0 / 3 |

## Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | same_state_oracle (ORACLE), 25% | same_state_oracle (ORACLE), full | same_state_oracle_raw (ORACLE), 25% | same_state_oracle_raw (ORACLE), full |
|---|---|---|---|---|
| bodyfat | -3.14% [-5.68%, -0.47%] better | -1.41% [-2.34%, -0.56%] better | -3.14% [-5.68%, -0.47%] better | -1.41% [-2.34%, -0.56%] better |
| concrete_slump | -5.80% [-11.88%, +0.04%] tie | -3.53% [-6.36%, -0.70%] better | -5.80% [-11.88%, +0.04%] tie | -3.53% [-6.36%, -0.70%] better |
| mpg | -2.04% [-3.70%, -0.45%] better | -0.90% [-1.42%, -0.37%] better | -2.04% [-3.70%, -0.45%] better | -0.90% [-1.42%, -0.37%] better |

## Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | same_state_oracle (ORACLE), 25% | same_state_oracle (ORACLE), full | same_state_oracle_raw (ORACLE), 25% | same_state_oracle_raw (ORACLE), full |
|---|---|---|---|---|
| bodyfat | -0.22% [-2.09%, +1.61%] tie | -0.08% [-0.96%, +0.87%] tie | -0.22% [-2.09%, +1.61%] tie | -0.08% [-0.96%, +0.87%] tie |
| concrete_slump | +2.94% [-2.55%, +9.22%] tie | +1.50% [-0.79%, +3.84%] tie | +2.94% [-2.55%, +9.22%] tie | +1.50% [-0.79%, +3.84%] tie |
| mpg | +0.65% [-1.14%, +2.50%] tie | +0.25% [-0.36%, +0.88%] tie | +0.65% [-1.14%, +2.50%] tie | +0.25% [-0.36%, +0.88%] tie |

## Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | same_state_oracle (ORACLE), 25% | same_state_oracle (ORACLE), full | same_state_oracle_raw (ORACLE), 25% | same_state_oracle_raw (ORACLE), full |
|---|---|---|---|---|---|---|
| bodyfat | Fixed w=0.75 | Fixed w=1.00 | -0.22% [-2.09%, +1.61%] tie | +0.04% [-1.17%, +1.23%] tie | -0.22% [-2.09%, +1.61%] tie | +0.04% [-1.17%, +1.23%] tie |
| concrete_slump | Fixed w=1.00 | Fixed w=1.00 | +8.73% [+1.46%, +16.82%] worse | +2.52% [-0.12%, +5.28%] tie | +8.73% [+1.46%, +16.82%] worse | +2.52% [-0.12%, +5.28%] tie |
| mpg | Fixed w=0.75 | Fixed w=0.75 | +0.65% [-1.14%, +2.50%] tie | +0.25% [-0.36%, +0.88%] tie | +0.65% [-1.14%, +2.50%] tie | +0.25% [-0.36%, +0.88%] tie |

## Median final pulls, w=0.25 / 0.5 / 0.75 (most-pulled arm)

| Dataset | same_state_oracle (ORACLE) | same_state_oracle_raw (ORACLE) | Best fixed (25%) | Best fixed (full) |
|---|---|---|---|---|
| bodyfat | 6 / 5 / 11 (w=0.75) | 6 / 5 / 11 (w=0.75) | Fixed w=0.75 | Fixed w=1.00 |
| concrete_slump | 1 / 1 / 85.5 (w=0.75) | 1 / 1 / 85.5 (w=0.75) | Fixed w=1.00 | Fixed w=1.00 |
| mpg | 4.5 / 2.5 / 36 (w=0.75) | 4.5 / 2.5 / 36 (w=0.75) | Fixed w=0.75 | Fixed w=0.75 |

## Most-pulled arm per seed: share of seeds, w=0.25 / 0.5 / 0.75

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | same_state_oracle (ORACLE) | same_state_oracle_raw (ORACLE) |
|---|---|---|
| bodyfat | 0.25 / 0.30 / 0.45 | 0.25 / 0.30 / 0.45 |
| concrete_slump | 0.20 / 0.15 / 0.65 | 0.20 / 0.15 / 0.65 |
| mpg | 0.35 / 0.25 / 0.40 | 0.35 / 0.25 / 0.40 |
| Datasets where w=0.75 is the most common most-pulled arm | 3 / 3 | 3 / 3 |

## Same-state diagnostics

- Rounds where the pulled arm's same-state test RMSE equals the next round's test RMSE: 26520 / 26520.
- Runs with the same pull sequence in same_state_oracle (ORACLE) and same_state_oracle_raw (ORACLE): 60 / 60.

### Diagnostic 1: per-round spread of d_k relative to seed noise

Per round t: gap = mean over seeds of (max_k d_k - min_k d_k); noise = standard deviation of d_k across seeds (ddof=1), averaged over the three arms; the table gives the mean of gap / noise over rounds (rounds with zero noise skipped).

| Dataset | same_state_oracle (ORACLE), all rounds | same_state_oracle (ORACLE), first 25% of rounds | same_state_oracle (ORACLE), share of rounds with 3 distinct candidates | same_state_oracle_raw (ORACLE), all rounds | same_state_oracle_raw (ORACLE), first 25% of rounds | same_state_oracle_raw (ORACLE), share of rounds with 3 distinct candidates |
|---|---|---|---|---|---|---|
| bodyfat | 1.25 | 1.09 | 0.62 | 1.25 | 1.09 | 0.62 |
| concrete_slump | 1.21 | 1.06 | 0.57 | 1.21 | 1.06 | 0.57 |
| mpg | 1.24 | 1.28 | 0.62 | 1.24 | 1.28 | 0.62 |

### Diagnostic 2: share of rounds where the largest d_k is the best fixed weight

Best fixed arm = lowest mean area among the arm weights w in {0.25, 0.5, 0.75}; the best fixed weight over all five is listed beside it. Tied maxima share the round equally.

| Dataset | Best fixed (25%) | Best fixed (full) | Best fixed arm (25%) | Best fixed arm (full) | same_state_oracle (ORACLE), all rounds vs best arm (full) | same_state_oracle (ORACLE), first 25% of rounds vs best arm (25%) | same_state_oracle_raw (ORACLE), all rounds vs best arm (full) | same_state_oracle_raw (ORACLE), first 25% of rounds vs best arm (25%) |
|---|---|---|---|---|---|---|---|---|
| bodyfat | Fixed w=0.75 | Fixed w=1.00 | Fixed w=0.75 | Fixed w=0.75 | 0.34 | 0.37 | 0.34 | 0.37 |
| concrete_slump | Fixed w=1.00 | Fixed w=1.00 | Fixed w=0.75 | Fixed w=0.75 | 0.37 | 0.34 | 0.37 | 0.34 |
| mpg | Fixed w=0.75 | Fixed w=0.75 | Fixed w=0.75 | Fixed w=0.75 | 0.37 | 0.39 | 0.37 | 0.39 |
