# Test B diagnostics: same-state comparison of the arms (ORACLE)

d_k = test-RMSE drop from adding arm k's candidate, with its pool label, to the labelled set, all three from the same state. Rounds are pooled over seeds; binomial CIs are Wilson 95% intervals that treat rounds as independent. First 25% = the rounds areas() counts in the 25% budget.

## 1. Per-round spread of d_k relative to seed noise

Per round t: gap = mean over seeds of (max_k d_k - min_k d_k); noise = standard deviation of d_k across seeds (ddof=1), averaged over the three arms; the table gives the median of gap / noise over rounds (rounds with zero noise skipped).

| Dataset | Variant | Seeds | Median over rounds | Median over first 25% of rounds |
|---|---|---|---|---|
| bodyfat | same_state_oracle (ORACLE) | 20 | 1.32 | 1.15 |
| bodyfat | same_state_oracle_std (ORACLE) | 20 | 1.38 | 1.21 |
| bodyfat | same_state_oracle_rank (ORACLE) | 20 | 1.34 | 1.18 |
| concrete_slump | same_state_oracle (ORACLE) | 20 | 1.31 | 1.23 |
| concrete_slump | same_state_oracle_std (ORACLE) | 20 | 1.29 | 1.13 |
| concrete_slump | same_state_oracle_rank (ORACLE) | 20 | 1.3 | 1.17 |
| mpg | same_state_oracle (ORACLE) | 20 | 1.26 | 1.36 |
| mpg | same_state_oracle_std (ORACLE) | 20 | 1.38 | 1.35 |
| mpg | same_state_oracle_rank (ORACLE) | 20 | 1.31 | 1.31 |

## 2. Share of rounds where the largest d_k is the best fixed weight

Best fixed = lowest mean area among w in {0, 0.25, 0.5, 0.75, 1} at 100 seeds, as in SUMMARY_v2.md (matching budget: full for all rounds, 25% for the first 25% of rounds). Where it is w=0 or w=1, which no arm has, the arm scored is the best of w in {0.25, 0.5, 0.75}. Tied maxima share the round equally. Chance = 1/3.

| Dataset | Variant | Seeds | Best fixed (25% / full) | Arm scored (25% / full) | All rounds | First 25% of rounds | Distinct candidates, all rounds | Distinct candidates, first 25% | Chance |
|---|---|---|---|---|---|---|---|---|---|
| bodyfat | same_state_oracle (ORACLE) | 20 | Fixed w=0.75 / Fixed w=0.75 | Fixed w=0.75 / Fixed w=0.75 | 0.336 [0.322, 0.350] | 0.370 [0.342, 0.399] | 0.323 [0.306, 0.341] | 0.357 [0.320, 0.396] | 0.333 |
| bodyfat | same_state_oracle_std (ORACLE) | 20 | Fixed w=0.75 / Fixed w=0.75 | Fixed w=0.75 / Fixed w=0.75 | 0.365 [0.351, 0.379] | 0.360 [0.333, 0.389] | 0.345 [0.328, 0.362] | 0.363 [0.327, 0.401] | 0.333 |
| bodyfat | same_state_oracle_rank (ORACLE) | 20 | Fixed w=0.75 / Fixed w=0.75 | Fixed w=0.75 / Fixed w=0.75 | 0.378 [0.363, 0.392] | 0.371 [0.343, 0.400] | 0.356 [0.339, 0.374] | 0.384 [0.348, 0.421] | 0.333 |
| concrete_slump | same_state_oracle (ORACLE) | 20 | Fixed w=1.00 / Fixed w=1.00 | Fixed w=0.75 / Fixed w=0.75 | 0.368 [0.346, 0.390] | 0.344 [0.302, 0.389] | 0.349 [0.321, 0.379] | 0.314 [0.259, 0.375] | 0.333 |
| concrete_slump | same_state_oracle_std (ORACLE) | 20 | Fixed w=1.00 / Fixed w=1.00 | Fixed w=0.75 / Fixed w=0.75 | 0.387 [0.364, 0.409] | 0.358 [0.316, 0.403] | 0.375 [0.346, 0.406] | 0.323 [0.267, 0.383] | 0.333 |
| concrete_slump | same_state_oracle_rank (ORACLE) | 20 | Fixed w=1.00 / Fixed w=1.00 | Fixed w=0.75 / Fixed w=0.75 | 0.373 [0.351, 0.395] | 0.367 [0.325, 0.412] | 0.349 [0.320, 0.378] | 0.344 [0.287, 0.406] | 0.333 |
| mpg | same_state_oracle (ORACLE) | 20 | Fixed w=0.75 / Fixed w=0.75 | Fixed w=0.75 / Fixed w=0.75 | 0.375 [0.363, 0.386] | 0.394 [0.371, 0.417] | 0.365 [0.350, 0.379] | 0.383 [0.356, 0.411] | 0.333 |
| mpg | same_state_oracle_std (ORACLE) | 20 | Fixed w=0.75 / Fixed w=0.75 | Fixed w=0.75 / Fixed w=0.75 | 0.366 [0.354, 0.377] | 0.378 [0.355, 0.401] | 0.356 [0.343, 0.369] | 0.378 [0.352, 0.404] | 0.333 |
| mpg | same_state_oracle_rank (ORACLE) | 20 | Fixed w=0.75 / Fixed w=0.75 | Fixed w=0.75 / Fixed w=0.75 | 0.353 [0.342, 0.364] | 0.362 [0.340, 0.385] | 0.335 [0.322, 0.348] | 0.358 [0.332, 0.384] | 0.333 |

## 3. Sign of d_0.75 - d_0.25 against the fixed-weight areas

Agreement = d_0.75 > d_0.25 when fixed w=0.75 has the lower mean area (100 seeds) and d_0.75 < d_0.25 when fixed w=0.25 has; rounds with d_0.75 = d_0.25 (same candidate) are left out. All rounds use the full-budget order, the first 25% the 25%-budget order. Cell: share [95% CI] (rounds used / rounds).

| Dataset | Variant | Seeds | Lower area (full / 25%) | All rounds | First 25% of rounds |
|---|---|---|---|---|---|
| bodyfat | same_state_oracle (ORACLE) | 20 | 0.75 lower / 0.75 lower | 0.491 [0.476, 0.506] (4154 / 4480) | 0.523 [0.492, 0.554] (998 / 1120) |
| bodyfat | same_state_oracle_std (ORACLE) | 20 | 0.75 lower / 0.75 lower | 0.537 [0.522, 0.552] (4183 / 4480) | 0.521 [0.490, 0.552] (1015 / 1120) |
| bodyfat | same_state_oracle_rank (ORACLE) | 20 | 0.75 lower / 0.75 lower | 0.559 [0.544, 0.574] (4191 / 4480) | 0.534 [0.503, 0.565] (1003 / 1120) |
| concrete_slump | same_state_oracle (ORACLE) | 20 | 0.75 lower / 0.75 lower | 0.529 [0.505, 0.553] (1629 / 1800) | 0.463 [0.415, 0.513] (395 / 460) |
| concrete_slump | same_state_oracle_std (ORACLE) | 20 | 0.75 lower / 0.75 lower | 0.540 [0.515, 0.564] (1597 / 1800) | 0.476 [0.427, 0.525] (391 / 460) |
| concrete_slump | same_state_oracle_rank (ORACLE) | 20 | 0.75 lower / 0.75 lower | 0.533 [0.508, 0.557] (1611 / 1800) | 0.492 [0.443, 0.542] (390 / 460) |
| mpg | same_state_oracle (ORACLE) | 20 | 0.75 lower / 0.75 lower | 0.517 [0.505, 0.529] (6689 / 6980) | 0.526 [0.503, 0.550] (1708 / 1760) |
| mpg | same_state_oracle_std (ORACLE) | 20 | 0.75 lower / 0.75 lower | 0.538 [0.526, 0.549] (6791 / 6980) | 0.566 [0.542, 0.589] (1707 / 1760) |
| mpg | same_state_oracle_rank (ORACLE) | 20 | 0.75 lower / 0.75 lower | 0.529 [0.517, 0.541] (6787 / 6980) | 0.559 [0.535, 0.582] (1708 / 1760) |
