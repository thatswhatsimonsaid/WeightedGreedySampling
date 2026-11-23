# Test B diagnostics: same-state comparison of the arms (ORACLE)

d_k = test-RMSE drop from adding arm k's candidate, with its pool label, to the labelled set, all three from the same state. Rounds are pooled over seeds; binomial CIs are Wilson 95% intervals that treat rounds as independent. First 25% = the rounds areas() counts in the 25% budget.

## 1. Per-round spread of d_k relative to seed noise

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

## 2. Share of rounds where the largest d_k is the best fixed weight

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

## 3. Sign of d_0.75 - d_0.25 against the fixed-weight areas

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

## 4. Share of rounds where the largest d_k is the best of the three arm weights, where the best fixed weight is w=0 or w=1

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
