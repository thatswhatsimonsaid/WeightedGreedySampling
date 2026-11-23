# Same-state bandit without the oracle: label-free and budgeted estimates of the per-arm error drop

Five arms {0, 0.25, 0.5, 0.75, 1}, full information, d_k standardized across arms per round, no forced opening (as same_state_oracle_std, five arms = ss_true_test); only d_k differs. ORACLE = the candidate's pool label or the held-out test set enters the reward. v2 start: datasets bodyfat, concrete_slump, mpg; seeds per dataset bodyfat 20, concrete_slump 20, mpg 20. valid start: datasets bodyfat, concrete_slump, mpg; seeds per dataset bodyfat 20, concrete_slump 20, mpg 20. The v2 start is paired with the v2 random arm and the September passive and fixed-weight runs; the valid start with the same comparators rerun from it (random arm over the v2 arms {0.25, 0.5, 0.75}).

## Checks

- ss_true_loo (ORACLE): pulled arm's oracle refit equal to the next round's test RMSE on 13260 / 13260 rounds; rewards equal to the standardized d_k to 0.0e+00; arm chosen among tied means on 150 / 13260 rounds (round 0, w=0.5 by convention, included).
- ss_impute_loo: pulled arm's oracle refit equal to the next round's test RMSE on 13260 / 13260 rounds; rewards equal to the standardized d_k to 0.0e+00; arm chosen among tied means on 161 / 13260 rounds (round 0, w=0.5 by convention, included).
- ss_plugin_loo: pulled arm's oracle refit equal to the next round's test RMSE on 13260 / 13260 rounds; rewards equal to the standardized d_k to 0.0e+00; arm chosen among tied means on 139 / 13260 rounds (round 0, w=0.5 by convention, included).
- ss_true_valid (ORACLE): pulled arm's oracle refit equal to the next round's test RMSE on 11940 / 11940 rounds; rewards equal to the standardized d_k to 0.0e+00; arm chosen among tied means on 145 / 11940 rounds (round 0, w=0.5 by convention, included).
- ss_impute_valid: pulled arm's oracle refit equal to the next round's test RMSE on 11940 / 11940 rounds; rewards equal to the standardized d_k to 0.0e+00; arm chosen among tied means on 170 / 11940 rounds (round 0, w=0.5 by convention, included).
- Leave-one-out closed form against a direct loop of sklearn Ridge refits on 50 random rounds of ss_true_loo (the error before and after each of the five candidates, 300 values): largest difference 1.9e-11 (4.1e-12 relative), within 1e-8; logged values against the closed form recomputed from the rebuilt labelled set: 0.0e+00.

## Proxy quality: each variant's d_k against the oracle d_k of the same round

Oracle d_k = held-out test-RMSE drop from adding arm k's candidate with its pool label, logged in every run after the choice (for ss_true_test it is the variant's own d_k). Spearman = correlation of the ranks across the five arms in one round (average ranks for ties; rounds where either is constant are skipped), median over rounds and seeds. Same argmax = share of rounds whose largest variant d_k is an oracle maximum (tied maxima share the round), Wilson 95% CI treating rounds as independent; chance 1/5. Distinct = rounds where the five arms' candidates are all different. First 25% = the rounds areas() counts in the 25% budget.

| Dataset | Variant | Seeds | Spearman, all rounds | Spearman, first 25% | Same argmax, all rounds | Same argmax, first 25% | Distinct: Spearman, all rounds | Distinct: Spearman, first 25% | Distinct: same argmax, all rounds | Distinct: same argmax, first 25% | Rounds with 5 distinct candidates |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bodyfat | ss_true_test (ORACLE) | 20 | 1.00 | 1.00 | 1.000 [0.999, 1.000] | 1.000 [0.997, 1.000] | 1.00 | 1.00 | 1.000 [0.998, 1.000] | 1.000 [0.990, 1.000] | 0.38 |
| bodyfat | ss_true_loo (ORACLE) | 20 | -0.10 | -0.05 | 0.247 [0.235, 0.260] | 0.288 [0.263, 0.316] | -0.10 | -0.10 | 0.162 [0.145, 0.181] | 0.156 [0.122, 0.198] | 0.36 |
| bodyfat | ss_impute_loo | 20 | 0.05 | 0.00 | 0.280 [0.267, 0.293] | 0.301 [0.275, 0.328] | 0.10 | 0.00 | 0.213 [0.195, 0.232] | 0.189 [0.152, 0.232] | 0.40 |
| bodyfat | ss_plugin_loo | 20 | 0.00 | -0.05 | 0.278 [0.265, 0.292] | 0.280 [0.255, 0.307] | 0.00 | 0.00 | 0.223 [0.205, 0.241] | 0.182 [0.145, 0.225] | 0.46 |
| concrete_slump | ss_true_test (ORACLE) | 20 | 1.00 | 1.00 | 1.000 [0.998, 1.000] | 1.000 [0.992, 1.000] | 1.00 | 1.00 | 1.000 [0.991, 1.000] | 1.000 [0.968, 1.000] | 0.23 |
| concrete_slump | ss_true_loo (ORACLE) | 20 | -0.05 | -0.16 | 0.233 [0.214, 0.253] | 0.270 [0.231, 0.312] | -0.10 | -0.30 | 0.098 [0.076, 0.127] | 0.064 [0.030, 0.132] | 0.29 |
| concrete_slump | ss_impute_loo | 20 | -0.05 | 0.10 | 0.279 [0.259, 0.300] | 0.330 [0.289, 0.375] | 0.00 | 0.00 | 0.196 [0.165, 0.230] | 0.173 [0.111, 0.260] | 0.32 |
| concrete_slump | ss_plugin_loo | 20 | -0.10 | -0.16 | 0.276 [0.255, 0.297] | 0.291 [0.252, 0.334] | -0.10 | -0.10 | 0.163 [0.135, 0.196] | 0.149 [0.091, 0.235] | 0.31 |
| mpg | ss_true_test (ORACLE) | 20 | 1.00 | 1.00 | 1.000 [0.999, 1.000] | 1.000 [0.998, 1.000] | 1.00 | 1.00 | 1.000 [0.998, 1.000] | 1.000 [0.993, 1.000] | 0.33 |
| mpg | ss_true_loo (ORACLE) | 20 | 0.10 | 0.05 | 0.242 [0.232, 0.252] | 0.246 [0.226, 0.267] | -0.20 | 0.00 | 0.126 [0.113, 0.140] | 0.135 [0.109, 0.166] | 0.33 |
| mpg | ss_impute_loo | 20 | -0.05 | 0.05 | 0.244 [0.234, 0.254] | 0.252 [0.233, 0.273] | -0.10 | 0.00 | 0.194 [0.181, 0.207] | 0.208 [0.181, 0.237] | 0.50 |
| mpg | ss_plugin_loo | 20 | 0.00 | 0.05 | 0.278 [0.267, 0.288] | 0.266 [0.246, 0.287] | 0.00 | 0.00 | 0.241 [0.228, 0.255] | 0.237 [0.211, 0.266] | 0.53 |
| bodyfat | ss_true_valid (ORACLE) | 20 | -0.10 | -0.30 | 0.283 [0.269, 0.297] | 0.251 [0.225, 0.278] | -0.10 | -0.40 | 0.238 [0.216, 0.261] | 0.168 [0.131, 0.213] | 0.34 |
| bodyfat | ss_impute_valid | 20 | 0.00 | 0.00 | 0.294 [0.280, 0.308] | 0.300 [0.273, 0.329] | 0.00 | 0.05 | 0.211 [0.189, 0.234] | 0.202 [0.159, 0.254] | 0.31 |
| concrete_slump | ss_true_valid (ORACLE) | 20 | 0.00 | 0.00 | 0.298 [0.276, 0.321] | 0.315 [0.271, 0.362] | 0.00 | 0.00 | 0.207 [0.171, 0.249] | 0.255 [0.182, 0.343] | 0.25 |
| concrete_slump | ss_impute_valid | 20 | 0.00 | -0.11 | 0.298 [0.276, 0.320] | 0.270 [0.229, 0.316] | 0.10 | -0.15 | 0.172 [0.136, 0.216] | 0.133 [0.079, 0.214] | 0.21 |
| mpg | ss_true_valid (ORACLE) | 20 | 0.30 | 0.37 | 0.379 [0.367, 0.391] | 0.368 [0.344, 0.392] | 0.10 | 0.10 | 0.327 [0.302, 0.353] | 0.238 [0.194, 0.288] | 0.21 |
| mpg | ss_impute_valid | 20 | 0.05 | 0.00 | 0.315 [0.304, 0.327] | 0.290 [0.268, 0.313] | 0.00 | 0.10 | 0.201 [0.177, 0.226] | 0.168 [0.134, 0.209] | 0.16 |

## v2 start: leave-one-out variants and the oracle

### Change in area vs Passive, mean over 3 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| ss_true_test (ORACLE) | -14.22% | -6.29% |
| ss_true_loo (ORACLE) | -11.98% | -4.87% |
| ss_impute_loo | -10.77% | -4.33% |
| ss_plugin_loo | -10.23% | -4.51% |
| RandomArm (v2) | -10.95% | -4.02% |
| Fixed w=0.75 | -15.19% | -6.41% |
| best fixed weight | -16.69% | -6.75% |

### Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| ss_true_test (ORACLE) | RandomArm (v2) | 1 / 0 / 2 | 1 / 0 / 2 |
| ss_true_loo (ORACLE) | RandomArm (v2) | 0 / 0 / 3 | 0 / 0 / 3 |
| ss_impute_loo | RandomArm (v2) | 0 / 0 / 3 | 0 / 0 / 3 |
| ss_plugin_loo | RandomArm (v2) | 0 / 0 / 3 | 0 / 0 / 3 |
| ss_true_test (ORACLE) | Fixed w=0.75 | 0 / 0 / 3 | 0 / 0 / 3 |
| ss_true_loo (ORACLE) | Fixed w=0.75 | 0 / 1 / 2 | 0 / 1 / 2 |
| ss_impute_loo | Fixed w=0.75 | 0 / 1 / 2 | 0 / 1 / 2 |
| ss_plugin_loo | Fixed w=0.75 | 0 / 3 / 0 | 0 / 2 / 1 |
| ss_true_test (ORACLE) | best fixed weight | 0 / 1 / 2 | 0 / 0 / 3 |
| ss_true_loo (ORACLE) | best fixed weight | 0 / 2 / 1 | 0 / 2 / 1 |
| ss_impute_loo | best fixed weight | 0 / 1 / 2 | 0 / 1 / 2 |
| ss_plugin_loo | best fixed weight | 0 / 3 / 0 | 0 / 2 / 1 |
| ss_true_loo (ORACLE) | ss_true_test (ORACLE) | 0 / 0 / 3 | 0 / 1 / 2 |
| ss_impute_loo | ss_true_test (ORACLE) | 0 / 1 / 2 | 0 / 1 / 2 |
| ss_plugin_loo | ss_true_test (ORACLE) | 0 / 2 / 1 | 0 / 2 / 1 |

### Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | ss_true_test (ORACLE), 25% | ss_true_test (ORACLE), full | ss_true_loo (ORACLE), 25% | ss_true_loo (ORACLE), full | ss_impute_loo, 25% | ss_impute_loo, full | ss_plugin_loo, 25% | ss_plugin_loo, full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | -3.33% [-8.11%, +0.91%] tie | -1.97% [-4.33%, +0.07%] tie | +1.36% [-3.34%, +6.37%] tie | +0.22% [-1.54%, +2.00%] tie | -1.41% [-6.00%, +2.98%] tie | -0.98% [-2.77%, +0.68%] tie | +2.25% [-1.39%, +6.23%] tie | +0.03% [-1.63%, +1.70%] tie |
| concrete_slump | -6.48% [-13.36%, -0.03%] better | -4.55% [-7.36%, -1.79%] better | -5.42% [-13.92%, +2.51%] tie | -2.97% [-6.67%, +0.64%] tie | +2.83% [-3.64%, +9.18%] tie | +0.49% [-2.30%, +3.15%] tie | +0.20% [-7.87%, +7.72%] tie | -1.41% [-4.84%, +1.94%] tie |
| mpg | -1.21% [-2.81%, +0.37%] tie | -0.58% [-1.31%, +0.11%] tie | +0.88% [-1.75%, +3.47%] tie | +0.12% [-0.66%, +0.89%] tie | -1.01% [-2.94%, +1.09%] tie | -0.50% [-1.26%, +0.33%] tie | +0.16% [-2.12%, +2.48%] tie | -0.13% [-0.78%, +0.52%] tie |

### Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | ss_true_test (ORACLE), 25% | ss_true_test (ORACLE), full | ss_true_loo (ORACLE), 25% | ss_true_loo (ORACLE), full | ss_impute_loo, 25% | ss_impute_loo, full | ss_plugin_loo, 25% | ss_plugin_loo, full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | -0.42% [-3.55%, +2.60%] tie | -0.64% [-2.12%, +0.74%] tie | +4.42% [-0.13%, +9.40%] tie | +1.58% [-0.36%, +3.55%] tie | +1.56% [-2.27%, +5.06%] tie | +0.36% [-0.98%, +1.59%] tie | +5.33% [+1.41%, +9.14%] worse | +1.39% [-0.08%, +2.62%] tie |
| concrete_slump | +2.20% [-4.03%, +9.28%] tie | +0.43% [-2.37%, +3.50%] tie | +3.35% [-3.19%, +10.11%] tie | +2.08% [-0.99%, +4.99%] tie | +12.37% [+6.22%, +18.80%] worse | +5.73% [+2.92%, +8.67%] worse | +9.50% [+1.72%, +17.43%] worse | +3.73% [+0.97%, +6.40%] worse |
| mpg | +1.51% [-0.25%, +3.26%] tie | +0.57% [-0.19%, +1.35%] tie | +3.66% [+0.91%, +6.58%] worse | +1.28% [+0.38%, +2.22%] worse | +1.72% [-0.46%, +4.06%] tie | +0.65% [-0.21%, +1.61%] tie | +2.92% [+0.89%, +5.08%] worse | +1.02% [+0.41%, +1.68%] worse |

### Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | ss_true_test (ORACLE), 25% | ss_true_test (ORACLE), full | ss_true_loo (ORACLE), 25% | ss_true_loo (ORACLE), full | ss_impute_loo, 25% | ss_impute_loo, full | ss_plugin_loo, 25% | ss_plugin_loo, full |
|---|---|---|---|---|---|---|---|---|---|---|
| bodyfat | Fixed w=0.75 | Fixed w=1.00 | -0.42% [-3.55%, +2.60%] tie | -0.53% [-1.90%, +0.73%] tie | +4.42% [-0.13%, +9.40%] tie | +1.70% [-0.12%, +3.63%] tie | +1.56% [-2.27%, +5.06%] tie | +0.48% [-0.52%, +1.46%] tie | +5.33% [+1.41%, +9.14%] worse | +1.50% [-0.01%, +3.01%] tie |
| concrete_slump | Fixed w=1.00 | Fixed w=1.00 | +7.95% [+1.74%, +15.33%] worse | +1.44% [-1.24%, +4.52%] tie | +9.17% [+3.22%, +15.21%] worse | +3.11% [+0.69%, +5.50%] worse | +18.70% [+11.53%, +25.77%] worse | +6.79% [+3.67%, +10.04%] worse | +15.66% [+7.75%, +23.27%] worse | +4.77% [+2.41%, +6.96%] worse |
| mpg | Fixed w=0.75 | Fixed w=0.75 | +1.51% [-0.25%, +3.26%] tie | +0.57% [-0.19%, +1.35%] tie | +3.66% [+0.91%, +6.58%] worse | +1.28% [+0.38%, +2.22%] worse | +1.72% [-0.46%, +4.06%] tie | +0.65% [-0.21%, +1.61%] tie | +2.92% [+0.89%, +5.08%] worse | +1.02% [+0.41%, +1.68%] worse |

### Per dataset vs ss_true_test (ORACLE) (% of reference area [95% CI])

| Dataset | ss_true_loo (ORACLE), 25% | ss_true_loo (ORACLE), full | ss_impute_loo, 25% | ss_impute_loo, full | ss_plugin_loo, 25% | ss_plugin_loo, full |
|---|---|---|---|---|---|---|
| bodyfat | +4.86% [-0.57%, +10.45%] tie | +2.24% [+0.14%, +4.61%] worse | +1.99% [-1.35%, +5.34%] tie | +1.01% [-0.22%, +2.35%] tie | +5.78% [+1.68%, +10.18%] worse | +2.04% [+0.54%, +3.69%] worse |
| concrete_slump | +1.13% [-3.66%, +6.09%] tie | +1.65% [-1.07%, +4.51%] tie | +9.96% [+5.27%, +14.74%] worse | +5.28% [+3.75%, +6.86%] worse | +7.14% [+0.55%, +13.48%] worse | +3.29% [+0.80%, +5.69%] worse |
| mpg | +2.11% [-0.67%, +5.01%] tie | +0.70% [-0.41%, +1.88%] tie | +0.21% [-1.34%, +1.84%] tie | +0.08% [-0.67%, +0.85%] tie | +1.39% [-0.54%, +3.32%] tie | +0.45% [-0.36%, +1.24%] tie |

### Median final pulls, w=0 / 0.25 / 0.5 / 0.75 / 1 (most-pulled arm)

| Dataset | ss_true_test (ORACLE) | ss_true_loo (ORACLE) | ss_impute_loo | ss_plugin_loo | Best fixed (25%) | Best fixed (full) |
|---|---|---|---|---|---|---|
| bodyfat | 29 / 38.5 / 15 / 49.5 / 29 (w=0.75) | 23 / 0 / 21 / 33 / 53.5 (w=1) | 1 / 1 / 12 / 27.5 / 135.5 (w=1) | 7.5 / 16.5 / 37.5 / 39 / 91.5 (w=1) | Fixed w=0.75 | Fixed w=1.00 |
| concrete_slump | 12 / 7.5 / 11 / 13 / 11.5 (w=0.75) | 4 / 13.5 / 9.5 / 2 / 46.5 (w=1) | 7 / 22 / 7.5 / 10 / 31 (w=1) | 13.5 / 29 / 9.5 / 9.5 / 12.5 (w=0.25) | Fixed w=1.00 | Fixed w=1.00 |
| mpg | 20.5 / 4 / 6.5 / 111.5 / 15 (w=0.75) | 125 / 75 / 10.5 / 6 / 62 (w=0) | 13.5 / 81 / 26.5 / 63.5 / 127.5 (w=1) | 11 / 143.5 / 46.5 / 71.5 / 36 (w=0.25) | Fixed w=0.75 | Fixed w=0.75 |

### Most-pulled arm per seed: share of seeds, w=0 / 0.25 / 0.5 / 0.75 / 1

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | ss_true_test (ORACLE) | ss_true_loo (ORACLE) | ss_impute_loo | ss_plugin_loo |
|---|---|---|---|---|
| bodyfat | 0.15 / 0.35 / 0.10 / 0.15 / 0.25 | 0.25 / 0.15 / 0.15 / 0.15 / 0.30 | 0.00 / 0.00 / 0.10 / 0.25 / 0.65 | 0.00 / 0.10 / 0.10 / 0.25 / 0.55 |
| concrete_slump | 0.30 / 0.00 / 0.30 / 0.20 / 0.20 | 0.00 / 0.10 / 0.10 / 0.05 / 0.75 | 0.15 / 0.35 / 0.10 / 0.05 / 0.35 | 0.10 / 0.40 / 0.15 / 0.10 / 0.25 |
| mpg | 0.15 / 0.15 / 0.10 / 0.45 / 0.15 | 0.40 / 0.35 / 0.00 / 0.10 / 0.15 | 0.00 / 0.15 / 0.10 / 0.25 / 0.50 | 0.00 / 0.60 / 0.20 / 0.20 / 0.00 |
| Datasets where w=0.75 is the most common most-pulled arm | 1 / 3 | 0 / 3 | 0 / 3 | 0 / 3 |

### Leader after the opening

Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share of seeds whose most-pulled arm is the leader at round 4 (K - 1 with K = 5 arms, as in FULL_five_arm.md; every arm is credited from round 0) / median over seeds of the last round at which the leader changed.

| Dataset | ss_true_test (ORACLE) | ss_true_loo (ORACLE) | ss_impute_loo | ss_plugin_loo |
|---|---|---|---|---|
| bodyfat | 0.10 / 199.5 | 0.20 / 192 | 0.20 / 207.5 | 0.05 / 205.5 |
| concrete_slump | 0.25 / 62 | 0.60 / 79 | 0.15 / 74.5 | 0.20 / 76.5 |
| mpg | 0.40 / 197.5 | 0.20 / 282.5 | 0.15 / 298 | 0.20 / 300.5 |

## Valid start: 10% of the pool labelled at round 0

### Comparators from the v2 start and from the valid start

Each comparator's % change in area vs passive from its own start (v2: the v2 random arm and the September runs; valid: the reruns), mean over datasets, on the seeds scored below; then the valid-start run against the same selector's v2 run at equal label counts (the v2 curve from round n_valid on, first 25% = the valid start's 25% budget), mean over datasets of the paired % and the per-dataset verdicts (better = lower area with the validation set).

| Comparator | v2 start: vs passive, 25% | v2 start: vs passive, full | Valid start: vs passive, 25% | Valid start: vs passive, full | Valid vs v2 start, same label count: mean %, 25% | Same label count: mean %, full | Same label count: better / worse / tie, 25% | Same label count: better / worse / tie, full |
|---|---|---|---|---|---|---|---|---|
| Passive | — | — | — | — | +0.23% | +0.14% | 0 / 0 / 3 | 0 / 0 / 3 |
| RandomArm | -10.95% | -4.02% | -4.64% | -2.24% | -0.01% | -0.49% | 0 / 0 / 3 | 0 / 0 / 3 |
| Fixed w=0.00 | -7.28% | -3.20% | -4.22% | -1.77% | +1.64% | +0.67% | 1 / 1 / 1 | 1 / 1 / 1 |
| Fixed w=0.25 | -13.07% | -5.59% | -3.73% | -1.89% | +5.87% | +1.98% | 0 / 2 / 1 | 0 / 2 / 1 |
| Fixed w=0.50 | -13.12% | -5.97% | -4.18% | -1.89% | +4.31% | +2.10% | 0 / 1 / 2 | 0 / 2 / 1 |
| Fixed w=0.75 | -15.19% | -6.41% | -5.81% | -2.51% | +2.42% | +1.15% | 0 / 0 / 3 | 0 / 0 / 3 |
| Fixed w=1.00 | -15.93% | -6.36% | -4.70% | -1.90% | +5.29% | +1.72% | 0 / 2 / 1 | 0 / 2 / 1 |

### Change in area vs Passive (valid), mean over 3 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| ss_true_valid (ORACLE) | -4.31% | -1.99% |
| ss_impute_valid | -4.60% | -1.98% |
| RandomArm (valid) | -4.64% | -2.24% |
| Fixed w=0.75 (valid) | -5.81% | -2.51% |
| best fixed weight | -5.81% | -2.52% |

### Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| ss_true_valid (ORACLE) | RandomArm (valid) | 0 / 0 / 3 | 0 / 0 / 3 |
| ss_impute_valid | RandomArm (valid) | 0 / 0 / 3 | 0 / 0 / 3 |
| ss_true_valid (ORACLE) | Fixed w=0.75 (valid) | 0 / 1 / 2 | 0 / 2 / 1 |
| ss_impute_valid | Fixed w=0.75 (valid) | 0 / 1 / 2 | 0 / 0 / 3 |
| ss_true_valid (ORACLE) | best fixed weight | 0 / 1 / 2 | 0 / 2 / 1 |
| ss_impute_valid | best fixed weight | 0 / 1 / 2 | 0 / 0 / 3 |
| ss_true_valid (ORACLE) | ss_true_test (ORACLE), same label count | 0 / 1 / 2 | 0 / 1 / 2 |
| ss_impute_valid | ss_true_test (ORACLE), same label count | 0 / 1 / 2 | 0 / 2 / 1 |

### Per dataset vs RandomArm (valid) (% of reference area [95% CI])

| Dataset | ss_true_valid (ORACLE), 25% | ss_true_valid (ORACLE), full | ss_impute_valid, 25% | ss_impute_valid, full |
|---|---|---|---|---|
| bodyfat | +0.37% [-1.79%, +2.68%] tie | +0.29% [-1.10%, +1.50%] tie | -1.40% [-3.82%, +0.71%] tie | -0.64% [-2.05%, +0.44%] tie |
| concrete_slump | +0.61% [-3.37%, +5.18%] tie | +0.21% [-1.91%, +2.28%] tie | +1.28% [-3.24%, +5.81%] tie | +1.23% [-0.66%, +3.22%] tie |
| mpg | +0.06% [-1.02%, +1.23%] tie | +0.27% [-0.20%, +0.79%] tie | +0.28% [-1.02%, +1.68%] tie | +0.23% [-0.63%, +1.12%] tie |

### Per dataset vs Fixed w=0.75 (valid) (% of reference area [95% CI])

| Dataset | ss_true_valid (ORACLE), 25% | ss_true_valid (ORACLE), full | ss_impute_valid, 25% | ss_impute_valid, full |
|---|---|---|---|---|
| bodyfat | +3.50% [+1.86%, +5.28%] worse | +1.35% [+0.73%, +1.99%] worse | +1.67% [+0.07%, +3.40%] worse | +0.41% [-0.52%, +1.32%] tie |
| concrete_slump | +0.14% [-3.18%, +3.80%] tie | -0.46% [-2.03%, +1.14%] tie | +0.80% [-3.15%, +5.53%] tie | +0.55% [-1.26%, +2.31%] tie |
| mpg | +1.15% [-0.09%, +2.42%] tie | +0.70% [+0.20%, +1.25%] worse | +1.38% [-0.05%, +2.94%] tie | +0.67% [-0.22%, +1.56%] tie |

### Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | ss_true_valid (ORACLE), 25% | ss_true_valid (ORACLE), full | ss_impute_valid, 25% | ss_impute_valid, full |
|---|---|---|---|---|---|---|
| bodyfat | Fixed w=0.75 (valid) | Fixed w=0.75 (valid) | +3.50% [+1.86%, +5.28%] worse | +1.35% [+0.73%, +1.99%] worse | +1.67% [+0.07%, +3.40%] worse | +0.41% [-0.52%, +1.32%] tie |
| concrete_slump | Fixed w=0.75 (valid) | Fixed w=0.25 (valid) | +0.14% [-3.18%, +3.80%] tie | -0.44% [-2.50%, +1.55%] tie | +0.80% [-3.15%, +5.53%] tie | +0.58% [-1.56%, +2.92%] tie |
| mpg | Fixed w=0.75 (valid) | Fixed w=0.75 (valid) | +1.15% [-0.09%, +2.42%] tie | +0.70% [+0.20%, +1.25%] worse | +1.38% [-0.05%, +2.94%] tie | +0.67% [-0.22%, +1.56%] tie |

### Per dataset vs ss_true_test (ORACLE), same label count (% of reference area [95% CI])

Equal label counts: the oracle's curve from round n_valid on against the variant's whole curve (see the top of the file).

| Dataset | ss_true_valid (ORACLE), 25% | ss_true_valid (ORACLE), full | ss_impute_valid, 25% | ss_impute_valid, full |
|---|---|---|---|---|
| bodyfat | +9.04% [+4.57%, +13.57%] worse | +3.64% [+1.92%, +5.32%] worse | +7.11% [+3.42%, +10.70%] worse | +2.68% [+1.14%, +4.17%] worse |
| concrete_slump | +6.20% [-0.59%, +12.67%] tie | +2.53% [-0.22%, +5.15%] tie | +6.91% [-1.49%, +15.84%] tie | +3.58% [+0.18%, +7.26%] worse |
| mpg | +1.57% [-0.06%, +3.28%] tie | +0.64% [-0.15%, +1.43%] tie | +1.80% [-0.14%, +3.80%] tie | +0.60% [-0.39%, +1.70%] tie |

### Median final pulls, w=0 / 0.25 / 0.5 / 0.75 / 1 (most-pulled arm)

| Dataset | ss_true_valid (ORACLE) | ss_impute_valid | Best fixed (25%) | Best fixed (full) |
|---|---|---|---|---|
| bodyfat | 46 / 8 / 5 / 15 / 25 (w=0) | 59.5 / 3.5 / 6.5 / 3.5 / 14 (w=0) | Fixed w=0.75 (valid) | Fixed w=0.75 (valid) |
| concrete_slump | 12.5 / 7 / 9 / 2 / 6 (w=0) | 16 / 8 / 6 / 0.5 / 3.5 (w=0) | Fixed w=0.75 (valid) | Fixed w=0.25 (valid) |
| mpg | 83 / 1 / 2 / 1.5 / 89 (w=1) | 292.5 / 1.5 / 2 / 2 / 0 (w=0) | Fixed w=0.75 (valid) | Fixed w=0.75 (valid) |

### Most-pulled arm per seed: share of seeds, w=0 / 0.25 / 0.5 / 0.75 / 1

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | ss_true_valid (ORACLE) | ss_impute_valid |
|---|---|---|
| bodyfat | 0.40 / 0.25 / 0.05 / 0.15 / 0.15 | 0.40 / 0.10 / 0.20 / 0.05 / 0.25 |
| concrete_slump | 0.35 / 0.10 / 0.20 / 0.15 / 0.20 | 0.35 / 0.15 / 0.15 / 0.10 / 0.25 |
| mpg | 0.45 / 0.00 / 0.00 / 0.20 / 0.35 | 0.75 / 0.00 / 0.00 / 0.00 / 0.25 |
| Datasets where w=0.75 is the most common most-pulled arm | 0 / 3 | 0 / 3 |

### Leader after the opening

Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share of seeds whose most-pulled arm is the leader at round 4 (K - 1 with K = 5 arms, as in FULL_five_arm.md; every arm is credited from round 0) / median over seeds of the last round at which the leader changed.

| Dataset | ss_true_valid (ORACLE) | ss_impute_valid |
|---|---|---|
| bodyfat | 0.30 / 117.5 | 0.25 / 79 |
| concrete_slump | 0.50 / 66 | 0.35 / 45.5 |
| mpg | 0.55 / 157.5 | 0.40 / 26.5 |
