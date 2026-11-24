# Held-out validation set as the evaluation set

Five arms {0, 0.25, 0.5, 0.75, 1}, full information, d_k standardized across arms per round, no forced opening, as ss_true_test (same_state_oracle_std, five arms); only d_k differs: the RMSE on n_h held-out points before less after adding arm k's candidate, refit on the labelled set only. The held-out points are round(h * pool) points of the v2 pool labelled at round 0 (seeded; on a seed the 5% points are among the 10% points), in neither the labelled set nor the pool at any round; the initial labelled set is v2's, and a run has n_h fewer rounds than the v2 run on its seed. ORACLE = the candidate's pool label (ho_true_*) or the held-out test set (ss_true_test) enters the reward. Datasets: bodyfat, concrete_slump, mpg, yacht; seeds per dataset: bodyfat 20, concrete_slump 20, mpg 20, yacht 20. Held-out points n_h (h=5% / h=10%): bodyfat 11 / 22, concrete_slump 4 / 9, mpg 17 / 35, yacht 14 / 28. Comparators, not rerun, on the same seeds: the v2 random arm, the September passive and fixed-weight runs, and ss_true_test.

## Checks

- ho_true_05 (ORACLE): held-out points in neither the labelled set nor the pool on 17920 / 17920 rounds (checked by the loop every round; a violation stops the run); held-out points among any arm's candidates: 0; pulled arm's oracle refit equal to the next round's test RMSE on 17840 / 17840 rounds; rewards equal to the standardized d_k to 0.0e+00; arm chosen among tied means on 189 / 17840 rounds (round 0, w=0.5 by convention, included).
- ho_true_10 (ORACLE): held-out points in neither the labelled set nor the pool on 16960 / 16960 rounds (checked by the loop every round; a violation stops the run); held-out points among any arm's candidates: 0; pulled arm's oracle refit equal to the next round's test RMSE on 16880 / 16880 rounds; rewards equal to the standardized d_k to 0.0e+00; arm chosen among tied means on 196 / 16880 rounds (round 0, w=0.5 by convention, included).
- ho_impute_05: held-out points in neither the labelled set nor the pool on 17920 / 17920 rounds (checked by the loop every round; a violation stops the run); held-out points among any arm's candidates: 0; pulled arm's oracle refit equal to the next round's test RMSE on 17840 / 17840 rounds; rewards equal to the standardized d_k to 0.0e+00; arm chosen among tied means on 207 / 17840 rounds (round 0, w=0.5 by convention, included).
- ho_impute_10: held-out points in neither the labelled set nor the pool on 16960 / 16960 rounds (checked by the loop every round; a violation stops the run); held-out points among any arm's candidates: 0; pulled arm's oracle refit equal to the next round's test RMSE on 16880 / 16880 rounds; rewards equal to the standardized d_k to 0.0e+00; arm chosen among tied means on 194 / 16880 rounds (round 0, w=0.5 by convention, included).
- Held-out errors logged by the ho_true runs against sklearn Ridge refits on the rebuilt labelled set, scored on the held-out points, on 50 random rounds (the error before and after each of the five candidates, 300 values): largest difference 1.8e-13 (3.3e-14 relative), within 1e-8.
- ho_true_05 (ORACLE): median Spearman of the held-out d_k against the test d_k, across the five arms per round (all rounds / rounds with five distinct candidates): bodyfat -0.05 / -0.10; concrete_slump 0.13 / 0.10; mpg 0.16 / 0.10; yacht 0.25 / 0.30.
- ho_true_10 (ORACLE): median Spearman of the held-out d_k against the test d_k, across the five arms per round (all rounds / rounds with five distinct candidates): bodyfat 0.10 / 0.00; concrete_slump 0.40 / 0.30; mpg 0.25 / 0.30; yacht 0.25 / 0.40.

## Proxy quality: each variant's d_k against the oracle d_k of the same round

Oracle d_k = held-out test-RMSE drop from adding arm k's candidate with its pool label, logged in every run after the choice (for ss_true_test it is the variant's own d_k). Spearman = correlation of the ranks across the five arms in one round (average ranks for ties; rounds where either is constant are skipped), median over rounds and seeds. Same argmax = share of rounds whose largest variant d_k is an oracle maximum (tied maxima share the round), Wilson 95% CI treating rounds as independent; chance 1/5. Distinct = rounds where the five arms' candidates are all different. First 25% = the rounds areas() counts in the 25% budget.

| Dataset | Variant | Seeds | Spearman, all rounds | Spearman, first 25% | Same argmax, all rounds | Same argmax, first 25% | Distinct: Spearman, all rounds | Distinct: Spearman, first 25% | Distinct: same argmax, all rounds | Distinct: same argmax, first 25% | Rounds with 5 distinct candidates |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bodyfat | ss_true_test (ORACLE) | 20 | 1.00 | 1.00 | 1.000 [0.999, 1.000] | 1.000 [0.997, 1.000] | 1.00 | 1.00 | 1.000 [0.998, 1.000] | 1.000 [0.990, 1.000] | 0.38 |
| bodyfat | ho_true_05 (ORACLE) | 20 | -0.05 | 0.25 | 0.290 [0.276, 0.304] | 0.400 [0.371, 0.430] | -0.10 | 0.10 | 0.230 [0.211, 0.251] | 0.312 [0.267, 0.362] | 0.41 |
| bodyfat | ho_true_10 (ORACLE) | 20 | 0.10 | 0.63 | 0.349 [0.334, 0.364] | 0.495 [0.464, 0.526] | 0.00 | 0.30 | 0.259 [0.237, 0.283] | 0.347 [0.293, 0.406] | 0.35 |
| bodyfat | ho_impute_05 | 20 | 0.00 | 0.05 | 0.276 [0.263, 0.289] | 0.330 [0.302, 0.358] | 0.00 | 0.10 | 0.206 [0.188, 0.226] | 0.239 [0.197, 0.287] | 0.40 |
| bodyfat | ho_impute_10 | 20 | 0.00 | 0.10 | 0.282 [0.269, 0.297] | 0.343 [0.315, 0.373] | 0.00 | 0.00 | 0.191 [0.171, 0.213] | 0.212 [0.169, 0.262] | 0.34 |
| concrete_slump | ss_true_test (ORACLE) | 20 | 1.00 | 1.00 | 1.000 [0.998, 1.000] | 1.000 [0.992, 1.000] | 1.00 | 1.00 | 1.000 [0.991, 1.000] | 1.000 [0.968, 1.000] | 0.23 |
| concrete_slump | ho_true_05 (ORACLE) | 20 | 0.13 | 0.18 | 0.349 [0.327, 0.372] | 0.409 [0.364, 0.456] | 0.10 | 0.10 | 0.273 [0.233, 0.318] | 0.325 [0.234, 0.432] | 0.24 |
| concrete_slump | ho_true_10 (ORACLE) | 20 | 0.40 | 0.59 | 0.419 [0.395, 0.443] | 0.497 [0.449, 0.546] | 0.30 | 0.40 | 0.307 [0.264, 0.354] | 0.217 [0.136, 0.328] | 0.25 |
| concrete_slump | ho_impute_05 | 20 | 0.05 | 0.10 | 0.324 [0.302, 0.346] | 0.352 [0.309, 0.398] | 0.10 | 0.00 | 0.210 [0.172, 0.254] | 0.194 [0.131, 0.279] | 0.22 |
| concrete_slump | ho_impute_10 | 20 | 0.05 | 0.10 | 0.334 [0.311, 0.357] | 0.343 [0.298, 0.390] | 0.00 | 0.00 | 0.228 [0.186, 0.276] | 0.212 [0.138, 0.310] | 0.21 |
| mpg | ss_true_test (ORACLE) | 20 | 1.00 | 1.00 | 1.000 [0.999, 1.000] | 1.000 [0.998, 1.000] | 1.00 | 1.00 | 1.000 [0.998, 1.000] | 1.000 [0.993, 1.000] | 0.33 |
| mpg | ho_true_05 (ORACLE) | 20 | 0.16 | 0.40 | 0.365 [0.354, 0.377] | 0.413 [0.390, 0.437] | 0.10 | 0.40 | 0.323 [0.304, 0.342] | 0.369 [0.329, 0.412] | 0.35 |
| mpg | ho_true_10 (ORACLE) | 20 | 0.25 | 0.58 | 0.357 [0.345, 0.369] | 0.449 [0.425, 0.474] | 0.30 | 0.50 | 0.347 [0.329, 0.366] | 0.382 [0.344, 0.421] | 0.41 |
| mpg | ho_impute_05 | 20 | 0.05 | 0.05 | 0.321 [0.310, 0.332] | 0.293 [0.272, 0.316] | 0.00 | 0.00 | 0.232 [0.212, 0.254] | 0.215 [0.183, 0.250] | 0.23 |
| mpg | ho_impute_10 | 20 | 0.00 | 0.05 | 0.307 [0.296, 0.319] | 0.297 [0.275, 0.320] | 0.00 | 0.10 | 0.239 [0.218, 0.261] | 0.271 [0.231, 0.315] | 0.24 |
| yacht | ss_true_test (ORACLE) | 20 | 1.00 | 1.00 | 1.000 [0.999, 1.000] | 1.000 [0.997, 1.000] | 1.00 | 1.00 | 1.000 [0.996, 1.000] | 1.000 [0.991, 1.000] | 0.18 |
| yacht | ho_true_05 (ORACLE) | 20 | 0.25 | 0.60 | 0.411 [0.397, 0.424] | 0.493 [0.466, 0.520] | 0.30 | 0.50 | 0.364 [0.333, 0.395] | 0.409 [0.363, 0.458] | 0.17 |
| yacht | ho_true_10 (ORACLE) | 20 | 0.25 | 0.68 | 0.413 [0.399, 0.427] | 0.514 [0.486, 0.541] | 0.40 | 0.70 | 0.370 [0.339, 0.402] | 0.443 [0.398, 0.490] | 0.18 |
| yacht | ho_impute_05 | 20 | 0.05 | 0.05 | 0.280 [0.267, 0.292] | 0.280 [0.257, 0.305] | 0.00 | 0.00 | 0.195 [0.175, 0.217] | 0.221 [0.186, 0.261] | 0.27 |
| yacht | ho_impute_10 | 20 | 0.05 | 0.10 | 0.266 [0.253, 0.278] | 0.253 [0.230, 0.278] | 0.00 | 0.10 | 0.178 [0.160, 0.199] | 0.197 [0.163, 0.235] | 0.29 |

## Equal label counts

Each comparator's round t + n_h against the variant's round t: both have n_0 + n_h + t labels (n_h of the variant's held out), so the comparator's v2 curve is taken from round n_h on. 25% and full = the first 25% and all of the variant's rounds.

### Change in area vs Passive, mean over 4 datasets

| Selector | h=5%: first 25% | h=5%: full budget | h=10%: first 25% | h=10%: full budget |
|---|---|---|---|---|
| ho_true_* (ORACLE) | +1.26% | -0.38% | +15.39% | +3.75% |
| ho_impute_* | +7.56% | +1.82% | +17.62% | +4.71% |
| ss_true_test (ORACLE) | -10.82% | -4.57% | -7.25% | -3.19% |
| RandomArm (v2) | -7.81% | -2.74% | -3.49% | -1.26% |
| Fixed w=0.75 | -10.24% | -4.16% | -6.10% | -2.65% |
| best fixed weight | -11.86% | -4.79% | -8.12% | -3.41% |

### Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| ho_true_05 (ORACLE) | Passive | 2 / 2 / 0 | 2 / 1 / 1 |
| ho_true_05 (ORACLE) | RandomArm (v2) | 0 / 3 / 1 | 0 / 3 / 1 |
| ho_true_05 (ORACLE) | Fixed w=0.75 | 0 / 3 / 1 | 0 / 4 / 0 |
| ho_true_05 (ORACLE) | best fixed weight | 0 / 4 / 0 | 0 / 4 / 0 |
| ho_true_05 (ORACLE) | ss_true_test (ORACLE) | 0 / 3 / 1 | 0 / 4 / 0 |
| ho_true_10 (ORACLE) | Passive | 0 / 4 / 0 | 0 / 2 / 2 |
| ho_true_10 (ORACLE) | RandomArm (v2) | 0 / 4 / 0 | 0 / 4 / 0 |
| ho_true_10 (ORACLE) | Fixed w=0.75 | 0 / 4 / 0 | 0 / 4 / 0 |
| ho_true_10 (ORACLE) | best fixed weight | 0 / 4 / 0 | 0 / 4 / 0 |
| ho_true_10 (ORACLE) | ss_true_test (ORACLE) | 0 / 4 / 0 | 0 / 4 / 0 |
| ho_impute_05 | Passive | 1 / 2 / 1 | 0 / 2 / 2 |
| ho_impute_05 | RandomArm (v2) | 0 / 4 / 0 | 0 / 3 / 1 |
| ho_impute_05 | Fixed w=0.75 | 0 / 4 / 0 | 0 / 4 / 0 |
| ho_impute_05 | best fixed weight | 0 / 4 / 0 | 0 / 4 / 0 |
| ho_impute_05 | ss_true_test (ORACLE) | 0 / 4 / 0 | 0 / 4 / 0 |
| ho_impute_10 | Passive | 0 / 4 / 0 | 0 / 2 / 2 |
| ho_impute_10 | RandomArm (v2) | 0 / 4 / 0 | 0 / 4 / 0 |
| ho_impute_10 | Fixed w=0.75 | 0 / 4 / 0 | 0 / 4 / 0 |
| ho_impute_10 | best fixed weight | 0 / 4 / 0 | 0 / 4 / 0 |
| ho_impute_10 | ss_true_test (ORACLE) | 0 / 4 / 0 | 0 / 4 / 0 |

### Per dataset vs Passive (% of reference area [95% CI])

| Dataset | ho_true_05 (ORACLE), 25% | ho_true_05 (ORACLE), full | ho_true_10 (ORACLE), 25% | ho_true_10 (ORACLE), full | ho_impute_05, 25% | ho_impute_05, full | ho_impute_10, 25% | ho_impute_10, full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | -9.00% [-15.16%, -2.73%] better | -3.80% [-6.47%, -1.20%] better | +12.07% [+6.41%, +17.38%] worse | +2.68% [-0.31%, +5.35%] tie | -6.38% [-11.75%, -1.21%] better | -1.96% [-4.44%, +0.43%] tie | +12.28% [+6.29%, +18.26%] worse | +2.95% [-0.49%, +6.58%] tie |
| concrete_slump | -9.79% [-18.46%, -2.53%] better | -3.81% [-7.58%, -0.36%] better | +14.67% [+3.30%, +26.07%] worse | +3.42% [-1.23%, +8.28%] tie | -1.61% [-14.11%, +10.99%] tie | -2.20% [-6.93%, +2.34%] tie | +16.13% [+2.95%, +29.65%] worse | +4.39% [-0.77%, +9.73%] tie |
| mpg | +6.81% [+3.13%, +10.46%] worse | +1.41% [-0.08%, +2.74%] tie | +9.61% [+6.91%, +12.53%] worse | +2.21% [+1.06%, +3.32%] worse | +7.16% [+4.12%, +10.41%] worse | +2.35% [+0.90%, +3.71%] worse | +12.15% [+8.44%, +16.02%] worse | +3.15% [+1.61%, +4.51%] worse |
| yacht | +17.04% [+12.04%, +22.19%] worse | +4.69% [+2.96%, +6.38%] worse | +25.24% [+19.40%, +31.13%] worse | +6.68% [+4.81%, +8.50%] worse | +31.06% [+24.05%, +38.05%] worse | +9.10% [+6.55%, +11.68%] worse | +29.93% [+24.42%, +35.18%] worse | +8.36% [+6.49%, +10.21%] worse |

### Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | ho_true_05 (ORACLE), 25% | ho_true_05 (ORACLE), full | ho_true_10 (ORACLE), 25% | ho_true_10 (ORACLE), full | ho_impute_05, 25% | ho_impute_05, full | ho_impute_10, 25% | ho_impute_10, full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | +9.80% [+5.78%, +13.91%] worse | +2.06% [+0.41%, +3.64%] worse | +19.85% [+15.94%, +23.89%] worse | +4.93% [+3.26%, +6.64%] worse | +12.96% [+8.91%, +17.01%] worse | +4.02% [+2.10%, +5.87%] worse | +20.08% [+15.94%, +24.67%] worse | +5.21% [+2.68%, +7.98%] worse |
| concrete_slump | -0.54% [-7.87%, +6.08%] tie | -0.45% [-3.52%, +2.40%] tie | +20.51% [+10.53%, +30.21%] worse | +5.16% [+1.34%, +8.78%] worse | +8.48% [+0.27%, +16.63%] worse | +1.22% [-1.67%, +4.08%] tie | +22.05% [+11.15%, +32.25%] worse | +6.14% [+1.74%, +9.99%] worse |
| mpg | +10.16% [+7.12%, +13.85%] worse | +2.82% [+1.87%, +3.90%] worse | +11.82% [+8.94%, +14.97%] worse | +3.33% [+2.51%, +4.13%] worse | +10.52% [+6.82%, +14.56%] worse | +3.78% [+2.56%, +4.99%] worse | +14.42% [+10.66%, +18.60%] worse | +4.28% [+3.30%, +5.30%] worse |
| yacht | +19.17% [+15.51%, +22.90%] worse | +5.17% [+4.05%, +6.31%] worse | +26.02% [+20.66%, +31.27%] worse | +6.84% [+5.14%, +8.47%] worse | +33.45% [+26.45%, +40.37%] worse | +9.59% [+7.20%, +11.94%] worse | +30.75% [+25.60%, +36.08%] worse | +8.53% [+6.72%, +10.41%] worse |

### Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | ho_true_05 (ORACLE), 25% | ho_true_05 (ORACLE), full | ho_true_10 (ORACLE), 25% | ho_true_10 (ORACLE), full | ho_impute_05, 25% | ho_impute_05, full | ho_impute_10, 25% | ho_impute_10, full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | +12.64% [+8.40%, +16.60%] worse | +3.15% [+1.41%, +4.80%] worse | +23.78% [+19.48%, +28.17%] worse | +6.09% [+4.24%, +7.91%] worse | +15.89% [+10.30%, +20.68%] worse | +5.13% [+2.69%, +7.23%] worse | +24.01% [+19.27%, +29.08%] worse | +6.37% [+3.71%, +9.17%] worse |
| concrete_slump | +4.84% [-0.75%, +11.29%] tie | +3.43% [+1.06%, +5.88%] worse | +26.91% [+19.16%, +35.31%] worse | +9.12% [+6.27%, +12.01%] worse | +14.34% [+6.07%, +23.27%] worse | +5.17% [+2.35%, +7.92%] worse | +28.53% [+20.09%, +37.05%] worse | +10.14% [+7.10%, +13.17%] worse |
| mpg | +13.71% [+10.78%, +17.12%] worse | +4.04% [+3.12%, +5.07%] worse | +14.69% [+11.83%, +17.98%] worse | +4.31% [+3.58%, +5.09%] worse | +14.08% [+10.86%, +17.65%] worse | +5.00% [+3.85%, +6.16%] worse | +17.35% [+13.63%, +21.61%] worse | +5.28% [+4.28%, +6.30%] worse |
| yacht | +19.10% [+15.78%, +22.90%] worse | +5.08% [+3.77%, +6.45%] worse | +26.34% [+21.38%, +31.50%] worse | +6.85% [+5.27%, +8.42%] worse | +33.37% [+27.14%, +39.69%] worse | +9.50% [+7.17%, +11.74%] worse | +31.08% [+25.61%, +36.47%] worse | +8.53% [+6.58%, +10.34%] worse |

### Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed, h=5% (25% / full) | Best fixed, h=10% (25% / full) | ho_true_05 (ORACLE), 25% | ho_true_05 (ORACLE), full | ho_true_10 (ORACLE), 25% | ho_true_10 (ORACLE), full | ho_impute_05, 25% | ho_impute_05, full | ho_impute_10, 25% | ho_impute_10, full |
|---|---|---|---|---|---|---|---|---|---|---|
| bodyfat | w=0.75 / w=1.00 | w=1.00 / w=1.00 | +12.64% [+8.40%, +16.60%] worse | +3.24% [+1.97%, +4.62%] worse | +25.50% [+20.50%, +30.94%] worse | +6.57% [+4.75%, +8.41%] worse | +15.89% [+10.30%, +20.68%] worse | +5.22% [+3.35%, +6.95%] worse | +25.73% [+21.35%, +30.12%] worse | +6.85% [+4.75%, +9.26%] worse |
| concrete_slump | w=1.00 / w=0.25 | w=0.25 / w=0.25 | +11.48% [+5.61%, +17.89%] worse | +5.38% [+2.69%, +8.15%] worse | +35.60% [+27.94%, +43.42%] worse | +11.49% [+8.69%, +13.97%] worse | +21.59% [+12.12%, +31.54%] worse | +7.15% [+4.41%, +9.85%] worse | +37.33% [+27.69%, +47.95%] worse | +12.53% [+8.94%, +16.09%] worse |
| mpg | w=0.75 / w=0.75 | w=0.75 / w=0.75 | +13.71% [+10.78%, +17.12%] worse | +4.04% [+3.12%, +5.07%] worse | +14.69% [+11.83%, +17.98%] worse | +4.31% [+3.58%, +5.09%] worse | +14.08% [+10.86%, +17.65%] worse | +5.00% [+3.85%, +6.16%] worse | +17.35% [+13.63%, +21.61%] worse | +5.28% [+4.28%, +6.30%] worse |
| yacht | w=0.50 / w=0.50 | w=0.50 / w=0.50 | +20.76% [+16.01%, +25.26%] worse | +5.86% [+4.37%, +7.28%] worse | +27.65% [+22.49%, +32.94%] worse | +7.47% [+6.06%, +8.86%] worse | +35.23% [+27.73%, +42.50%] worse | +10.31% [+7.93%, +12.64%] worse | +32.44% [+27.27%, +37.58%] worse | +9.16% [+7.65%, +10.67%] worse |

### Per dataset vs ss_true_test (ORACLE) (% of reference area [95% CI])

| Dataset | ho_true_05 (ORACLE), 25% | ho_true_05 (ORACLE), full | ho_true_10 (ORACLE), 25% | ho_true_10 (ORACLE), full | ho_impute_05, 25% | ho_impute_05, full | ho_impute_10, 25% | ho_impute_10, full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | +14.61% [+11.38%, +17.86%] worse | +4.22% [+2.87%, +5.58%] worse | +26.31% [+20.59%, +32.58%] worse | +7.25% [+5.44%, +9.10%] worse | +17.92% [+13.31%, +22.31%] worse | +6.22% [+4.33%, +8.09%] worse | +26.55% [+21.80%, +31.73%] worse | +7.53% [+5.44%, +10.08%] worse |
| concrete_slump | +6.21% [-0.50%, +12.70%] tie | +4.09% [+1.41%, +6.91%] worse | +30.01% [+20.87%, +39.97%] worse | +10.04% [+6.85%, +13.16%] worse | +15.84% [+9.55%, +22.30%] worse | +5.84% [+3.76%, +7.95%] worse | +31.66% [+22.52%, +40.64%] worse | +11.06% [+7.64%, +14.33%] worse |
| mpg | +13.17% [+10.49%, +16.38%] worse | +3.72% [+2.78%, +4.71%] worse | +14.59% [+11.72%, +17.65%] worse | +4.09% [+3.20%, +4.95%] worse | +13.54% [+9.92%, +17.38%] worse | +4.68% [+3.47%, +5.88%] worse | +17.26% [+13.51%, +21.40%] worse | +5.05% [+3.86%, +6.19%] worse |
| yacht | +19.41% [+15.33%, +23.87%] worse | +5.52% [+4.23%, +6.87%] worse | +27.22% [+22.54%, +32.24%] worse | +7.39% [+5.98%, +8.82%] worse | +33.72% [+26.89%, +40.81%] worse | +9.96% [+7.64%, +12.25%] worse | +32.00% [+26.61%, +37.72%] worse | +9.08% [+7.48%, +10.77%] worse |

## Same round index (held-out labels not charged)

Each comparator's round t against the variant's round t: the comparator has n_h fewer labels at every round, so this pairing leaves out the cost of the held-out labels. 25% and full = the first 25% and all of the variant's rounds.

### Change in area vs Passive, mean over 4 datasets

| Selector | h=5%: first 25% | h=5%: full budget | h=10%: first 25% | h=10%: full budget |
|---|---|---|---|---|
| ho_true_* (ORACLE) | -12.15% | -4.91% | -11.91% | -5.14% |
| ho_impute_* | -6.79% | -2.82% | -10.17% | -4.25% |
| ss_true_test (ORACLE) | -11.22% | -5.09% | -11.50% | -5.30% |
| RandomArm (v2) | -9.50% | -3.45% | -9.87% | -3.60% |
| Fixed w=0.75 | -12.61% | -5.28% | -13.01% | -5.51% |
| best fixed weight | -14.00% | -5.73% | -14.44% | -6.00% |

### Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| ho_true_05 (ORACLE) | Passive | 3 / 0 / 1 | 3 / 0 / 1 |
| ho_true_05 (ORACLE) | RandomArm (v2) | 1 / 0 / 3 | 1 / 0 / 3 |
| ho_true_05 (ORACLE) | Fixed w=0.75 | 0 / 1 / 3 | 0 / 1 / 3 |
| ho_true_05 (ORACLE) | best fixed weight | 0 / 1 / 3 | 0 / 1 / 3 |
| ho_true_05 (ORACLE) | ss_true_test (ORACLE) | 1 / 1 / 2 | 0 / 1 / 3 |
| ho_true_10 (ORACLE) | Passive | 3 / 0 / 1 | 3 / 0 / 1 |
| ho_true_10 (ORACLE) | RandomArm (v2) | 0 / 0 / 4 | 1 / 0 / 3 |
| ho_true_10 (ORACLE) | Fixed w=0.75 | 0 / 1 / 3 | 0 / 1 / 3 |
| ho_true_10 (ORACLE) | best fixed weight | 0 / 1 / 3 | 0 / 1 / 3 |
| ho_true_10 (ORACLE) | ss_true_test (ORACLE) | 0 / 0 / 4 | 0 / 0 / 4 |
| ho_impute_05 | Passive | 2 / 0 / 2 | 2 / 0 / 2 |
| ho_impute_05 | RandomArm (v2) | 0 / 1 / 3 | 0 / 2 / 2 |
| ho_impute_05 | Fixed w=0.75 | 0 / 2 / 2 | 0 / 2 / 2 |
| ho_impute_05 | best fixed weight | 0 / 3 / 1 | 0 / 4 / 0 |
| ho_impute_05 | ss_true_test (ORACLE) | 0 / 3 / 1 | 0 / 3 / 1 |
| ho_impute_10 | Passive | 3 / 0 / 1 | 3 / 0 / 1 |
| ho_impute_10 | RandomArm (v2) | 0 / 0 / 4 | 0 / 0 / 4 |
| ho_impute_10 | Fixed w=0.75 | 0 / 1 / 3 | 0 / 1 / 3 |
| ho_impute_10 | best fixed weight | 0 / 3 / 1 | 0 / 2 / 2 |
| ho_impute_10 | ss_true_test (ORACLE) | 0 / 2 / 2 | 0 / 1 / 3 |

### Per dataset vs Passive (% of reference area [95% CI])

| Dataset | ho_true_05 (ORACLE), 25% | ho_true_05 (ORACLE), full | ho_true_10 (ORACLE), 25% | ho_true_10 (ORACLE), full | ho_impute_05, 25% | ho_impute_05, full | ho_impute_10, 25% | ho_impute_10, full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | -20.90% [-26.99%, -14.71%] better | -8.54% [-11.47%, -5.64%] better | -19.75% [-25.32%, -14.00%] better | -8.29% [-11.55%, -5.19%] better | -18.62% [-23.86%, -13.16%] better | -6.78% [-9.40%, -4.18%] better | -19.60% [-24.75%, -14.36%] better | -8.05% [-11.51%, -4.57%] better |
| concrete_slump | -16.96% [-24.70%, -10.24%] better | -7.14% [-10.77%, -3.82%] better | -16.52% [-25.22%, -8.56%] better | -7.81% [-12.50%, -3.34%] better | -9.43% [-20.54%, +1.75%] tie | -5.58% [-10.26%, -1.18%] better | -15.45% [-26.24%, -4.90%] better | -6.95% [-12.27%, -1.75%] better |
| mpg | -5.19% [-9.57%, -1.12%] better | -2.12% [-3.92%, -0.54%] better | -7.01% [-11.13%, -3.13%] better | -2.77% [-4.46%, -1.20%] better | -4.88% [-9.05%, -0.95%] better | -1.21% [-2.97%, +0.33%] tie | -4.85% [-9.40%, -0.67%] better | -1.88% [-3.97%, -0.14%] better |
| yacht | -5.56% [-14.18%, +2.29%] tie | -1.85% [-4.98%, +1.06%] tie | -4.35% [-14.55%, +4.60%] tie | -1.68% [-5.29%, +1.60%] tie | +5.76% [-3.11%, +13.88%] tie | +2.28% [-1.07%, +5.56%] tie | -0.76% [-9.39%, +6.89%] tie | -0.13% [-3.32%, +2.89%] tie |

### Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | ho_true_05 (ORACLE), 25% | ho_true_05 (ORACLE), full | ho_true_10 (ORACLE), 25% | ho_true_10 (ORACLE), full | ho_impute_05, 25% | ho_impute_05, full | ho_impute_10, 25% | ho_impute_10, full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | -1.73% [-5.54%, +1.67%] tie | -1.53% [-3.25%, +0.01%] tie | +0.57% [-2.15%, +3.20%] tie | -0.91% [-2.77%, +0.90%] tie | +1.11% [-3.22%, +5.26%] tie | +0.36% [-1.68%, +2.34%] tie | +0.76% [-3.51%, +5.15%] tie | -0.66% [-3.42%, +2.24%] tie |
| concrete_slump | -10.01% [-18.61%, -2.74%] better | -4.29% [-8.10%, -0.84%] better | -9.13% [-20.29%, +0.18%] tie | -4.89% [-9.89%, -0.49%] better | -1.85% [-9.41%, +5.26%] tie | -2.68% [-5.96%, +0.41%] tie | -7.98% [-19.89%, +2.14%] tie | -4.01% [-9.92%, +0.85%] tie |
| mpg | +1.40% [-1.03%, +4.16%] tie | +0.37% [-0.52%, +1.30%] tie | -0.31% [-3.15%, +2.41%] tie | -0.18% [-1.16%, +0.71%] tie | +1.74% [-1.74%, +5.16%] tie | +1.30% [+0.08%, +2.47%] worse | +2.00% [-1.68%, +5.75%] tie | +0.74% [-0.43%, +1.90%] tie |
| yacht | -1.37% [-4.61%, +1.66%] tie | -0.62% [-1.73%, +0.48%] tie | +0.11% [-4.24%, +4.47%] tie | -0.39% [-2.06%, +1.33%] tie | +10.46% [+4.72%, +16.23%] worse | +3.56% [+1.34%, +5.83%] worse | +3.87% [-0.02%, +8.44%] tie | +1.17% [-0.40%, +3.05%] tie |

### Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | ho_true_05 (ORACLE), 25% | ho_true_05 (ORACLE), full | ho_true_10 (ORACLE), 25% | ho_true_10 (ORACLE), full | ho_impute_05, 25% | ho_impute_05, full | ho_impute_10, 25% | ho_impute_10, full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | +1.21% [-2.10%, +4.26%] tie | -0.12% [-1.58%, +1.27%] tie | +3.55% [-0.36%, +7.72%] tie | +0.56% [-1.14%, +2.24%] tie | +4.13% [-0.61%, +8.38%] tie | +1.79% [-0.39%, +3.75%] tie | +3.74% [-1.18%, +8.65%] tie | +0.83% [-1.67%, +3.56%] tie |
| concrete_slump | -1.57% [-6.92%, +4.38%] tie | +0.88% [-1.44%, +3.28%] tie | -0.38% [-7.15%, +6.94%] tie | +0.47% [-2.00%, +3.05%] tie | +7.35% [-0.17%, +15.18%] tie | +2.58% [-0.03%, +5.11%] tie | +0.88% [-5.33%, +7.10%] tie | +1.41% [-1.32%, +4.02%] tie |
| mpg | +4.24% [+1.98%, +6.60%] worse | +1.59% [+0.74%, +2.46%] worse | +2.50% [+0.62%, +4.49%] worse | +1.09% [+0.44%, +1.74%] worse | +4.58% [+1.93%, +7.27%] worse | +2.53% [+1.46%, +3.63%] worse | +4.88% [+2.35%, +7.63%] worse | +2.03% [+1.16%, +2.90%] worse |
| yacht | -1.72% [-4.52%, +0.87%] tie | -0.75% [-1.88%, +0.47%] tie | -0.28% [-4.29%, +3.60%] tie | -0.53% [-2.04%, +0.97%] tie | +10.06% [+5.74%, +14.35%] worse | +3.43% [+1.65%, +5.14%] worse | +3.46% [-0.01%, +7.27%] tie | +1.04% [-0.48%, +2.58%] tie |

### Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed, h=5% (25% / full) | Best fixed, h=10% (25% / full) | ho_true_05 (ORACLE), 25% | ho_true_05 (ORACLE), full | ho_true_10 (ORACLE), 25% | ho_true_10 (ORACLE), full | ho_impute_05, 25% | ho_impute_05, full | ho_impute_10, 25% | ho_impute_10, full |
|---|---|---|---|---|---|---|---|---|---|---|
| bodyfat | w=0.75 / w=1.00 | w=0.75 / w=1.00 | +1.21% [-2.10%, +4.26%] tie | +0.00% [-1.08%, +1.14%] tie | +3.55% [-0.36%, +7.72%] tie | +0.72% [-0.71%, +2.18%] tie | +4.13% [-0.61%, +8.38%] tie | +1.92% [+0.32%, +3.48%] worse | +3.74% [-1.18%, +8.65%] tie | +0.98% [-0.90%, +3.07%] tie |
| concrete_slump | w=1.00 / w=1.00 | w=1.00 / w=1.00 | +4.11% [-1.12%, +9.60%] tie | +1.94% [-0.10%, +3.90%] tie | +5.63% [-0.70%, +12.35%] tie | +1.64% [-0.90%, +4.09%] tie | +13.55% [+5.77%, +22.04%] worse | +3.66% [+0.79%, +6.71%] worse | +6.98% [+2.35%, +11.58%] worse | +2.59% [-0.26%, +5.38%] tie |
| mpg | w=0.75 / w=0.75 | w=0.75 / w=0.75 | +4.24% [+1.98%, +6.60%] worse | +1.59% [+0.74%, +2.46%] worse | +2.50% [+0.62%, +4.49%] worse | +1.09% [+0.44%, +1.74%] worse | +4.58% [+1.93%, +7.27%] worse | +2.53% [+1.46%, +3.63%] worse | +4.88% [+2.35%, +7.63%] worse | +2.03% [+1.16%, +2.90%] worse |
| yacht | w=0.50 / w=0.50 | w=0.50 / w=0.50 | -0.72% [-4.81%, +2.71%] tie | -0.01% [-1.43%, +1.27%] tie | +0.70% [-3.50%, +4.47%] tie | +0.24% [-1.07%, +1.48%] tie | +11.18% [+5.36%, +16.62%] worse | +4.20% [+2.23%, +6.17%] worse | +4.47% [+0.38%, +8.66%] worse | +1.82% [+0.61%, +3.13%] worse |

### Per dataset vs ss_true_test (ORACLE) (% of reference area [95% CI])

| Dataset | ho_true_05 (ORACLE), 25% | ho_true_05 (ORACLE), full | ho_true_10 (ORACLE), 25% | ho_true_10 (ORACLE), full | ho_impute_05, 25% | ho_impute_05, full | ho_impute_10, 25% | ho_impute_10, full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | +1.62% [-1.58%, +4.84%] tie | +0.55% [-0.90%, +2.01%] tie | +3.90% [-0.26%, +8.50%] tie | +1.29% [-0.38%, +3.01%] tie | +4.55% [+0.75%, +8.42%] worse | +2.48% [+0.66%, +4.32%] worse | +4.10% [+0.50%, +8.12%] worse | +1.55% [-0.30%, +3.86%] tie |
| concrete_slump | -3.82% [-12.42%, +3.44%] tie | +0.42% [-3.01%, +3.59%] tie | -2.96% [-13.03%, +5.63%] tie | -0.02% [-4.11%, +3.63%] tie | +4.90% [+0.29%, +10.04%] worse | +2.11% [-0.02%, +4.35%] tie | -1.73% [-10.46%, +5.39%] tie | +0.91% [-3.77%, +4.77%] tie |
| mpg | +2.57% [+0.71%, +4.67%] worse | +0.98% [+0.09%, +1.89%] worse | +0.77% [-1.27%, +2.73%] tie | +0.46% [-0.50%, +1.31%] tie | +2.91% [-0.10%, +5.94%] tie | +1.92% [+0.72%, +3.10%] worse | +3.11% [+0.23%, +6.10%] worse | +1.38% [+0.13%, +2.58%] worse |
| yacht | -4.11% [-7.10%, -1.28%] better | -1.14% [-2.36%, +0.11%] tie | -2.84% [-7.41%, +1.51%] tie | -0.96% [-2.76%, +0.87%] tie | +7.39% [+2.56%, +12.35%] worse | +3.01% [+1.02%, +4.98%] worse | +0.80% [-4.13%, +6.08%] tie | +0.60% [-1.31%, +2.67%] tie |

## Lock-in

### Most-pulled arm per seed: share of seeds, w=0 / 0.25 / 0.5 / 0.75 / 1

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | ss_true_test (ORACLE) | ho_true_05 (ORACLE) | ho_true_10 (ORACLE) | ho_impute_05 | ho_impute_10 |
|---|---|---|---|---|---|
| bodyfat | 0.15 / 0.35 / 0.10 / 0.15 / 0.25 | 0.20 / 0.20 / 0.15 / 0.25 / 0.20 | 0.20 / 0.00 / 0.25 / 0.25 / 0.30 | 0.25 / 0.15 / 0.15 / 0.35 / 0.10 | 0.25 / 0.20 / 0.15 / 0.15 / 0.25 |
| concrete_slump | 0.30 / 0.00 / 0.30 / 0.20 / 0.20 | 0.30 / 0.15 / 0.25 / 0.15 / 0.15 | 0.20 / 0.15 / 0.05 / 0.20 / 0.40 | 0.20 / 0.10 / 0.25 / 0.15 / 0.30 | 0.30 / 0.10 / 0.20 / 0.15 / 0.25 |
| mpg | 0.15 / 0.15 / 0.10 / 0.45 / 0.15 | 0.20 / 0.15 / 0.05 / 0.35 / 0.25 | 0.30 / 0.05 / 0.15 / 0.20 / 0.30 | 0.60 / 0.00 / 0.05 / 0.05 / 0.30 | 0.40 / 0.15 / 0.10 / 0.05 / 0.30 |
| yacht | 0.05 / 0.20 / 0.10 / 0.55 / 0.10 | 0.15 / 0.05 / 0.20 / 0.20 / 0.40 | 0.10 / 0.15 / 0.15 / 0.35 / 0.25 | 0.25 / 0.05 / 0.10 / 0.00 / 0.60 | 0.30 / 0.20 / 0.05 / 0.05 / 0.40 |
| Datasets where w=0.75 is the most common most-pulled arm | 2 / 4 | 2 / 4 | 1 / 4 | 1 / 4 | 0 / 4 |

### Leader after the opening

Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share of seeds whose most-pulled arm is the leader at round 4 (K - 1 with K = 5 arms, as in FULL_five_arm.md; every arm is credited from round 0) / median over seeds of the last round at which the leader changed.

| Dataset | ss_true_test (ORACLE) | ho_true_05 (ORACLE) | ho_true_10 (ORACLE) | ho_impute_05 | ho_impute_10 |
|---|---|---|---|---|---|
| bodyfat | 0.10 / 199.5 | 0.35 / 169 | 0.30 / 159 | 0.35 / 140.5 | 0.05 / 117 |
| concrete_slump | 0.25 / 62 | 0.20 / 64 | 0.40 / 69 | 0.35 / 47 | 0.35 / 44.5 |
| mpg | 0.40 / 197.5 | 0.35 / 242.5 | 0.35 / 201.5 | 0.25 / 102 | 0.25 / 169 |
| yacht | 0.20 / 131.5 | 0.30 / 121 | 0.30 / 166 | 0.50 / 152 | 0.40 / 155 |
