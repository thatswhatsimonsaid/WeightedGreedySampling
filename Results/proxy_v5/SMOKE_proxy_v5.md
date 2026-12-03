# Proxy tests v5: unbiased evaluation sets and non-model labels

Five arms {0, 0.25, 0.5, 0.75, 1}, full information, d_k standardized across arms per round, no forced opening, as ss_true_test; d_k = LOO error before less after adding arm k's candidate, on the evaluation set of the variant: iw = importance-weighted LOO over the labelled set with the softmax query (tau = 1); rand = LOO over the initial points and the eps = 0.1 random queries. Labels: true = the pool label; boot = 10 bootstrap predictions; full = pool labels of every distinct candidate bought on rounds 0, 10, 20, ... (all charged). ctrl_softmax and ctrl_eps = ss_true_test with the softmax and eps queries. ORACLE = the pool label of an unlabelled candidate or the test set enters the reward. Datasets: bodyfat, concrete_slump, mpg, yacht; seeds per dataset: bodyfat 20, concrete_slump 20, mpg 20, yacht 20. Comparators, not rerun, on the same seeds: the v2 random arm, the September passive and fixed-weight runs, and ss_true_test.

## Checks

- iw_true (ORACLE): selector-path test-set reads 0, oracle-logging reads 93800; pulled arm's oracle refit equal to the next round's test RMSE on 2513 / 2513 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; weights rebuilt from the logged q: largest difference in the largest normalized weight or the ESS 0.0e+00, smallest q 1.31e-04 (all > 0: True).
- iw_boot: selector-path test-set reads 0 (run with AssertNoTestAccess, which stops a run at the first read), oracle-logging reads 93800; pulled arm's oracle refit equal to the next round's test RMSE on 2392 / 2392 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; weights rebuilt from the logged q: largest difference in the largest normalized weight or the ESS 0.0e+00, smallest q 1.31e-04 (all > 0: True).
- iw_full: selector-path test-set reads 0 (run with AssertNoTestAccess, which stops a run at the first read), oracle-logging reads 72435; pulled arm's oracle refit equal to the next round's test RMSE on 1591 / 1591 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; 1492 full-label rounds, rounds whose labels charged differ from the distinct candidates (full-label rounds) or from 1 (other rounds): 0; weights rebuilt from the logged q: largest difference in the largest normalized weight or the ESS 0.0e+00, smallest q 2.67e-04 (all > 0: True).
- rand_true (ORACLE): selector-path test-set reads 0, oracle-logging reads 93800; pulled arm's oracle refit equal to the next round's test RMSE on 16965 / 16965 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; evaluation points rebuilt as the initial points plus the eps-round queries: rounds that differ 0, eps rounds with one query each: True.
- rand_boot: selector-path test-set reads 0 (run with AssertNoTestAccess, which stops a run at the first read), oracle-logging reads 93800; pulled arm's oracle refit equal to the next round's test RMSE on 16971 / 16971 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; evaluation points rebuilt as the initial points plus the eps-round queries: rounds that differ 0, eps rounds with one query each: True.
- rand_full: selector-path test-set reads 0 (run with AssertNoTestAccess, which stops a run at the first read), oracle-logging reads 71645; pulled arm's oracle refit equal to the next round's test RMSE on 11675 / 11675 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; 1474 full-label rounds, rounds whose labels charged differ from the distinct candidates (full-label rounds) or from 1 (other rounds): 0; evaluation points rebuilt as the initial points plus the eps-round queries: rounds that differ 0, eps rounds with one query each: True.
- ctrl_softmax (ORACLE): selector-path test-set reads 112640, oracle-logging reads 93800; pulled arm's oracle refit equal to the next round's test RMSE on 2566 / 2566 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; weights rebuilt from the logged q: largest difference in the largest normalized weight or the ESS 0.0e+00, smallest q 1.31e-04 (all > 0: True).
- ctrl_eps (ORACLE): selector-path test-set reads 112640, oracle-logging reads 93800; pulled arm's oracle refit equal to the next round's test RMSE on 16962 / 16962 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; evaluation points rebuilt as the initial points plus the eps-round queries: rounds that differ 0, eps rounds with one query each: True.
- Early-stop check, iw_true (ORACLE): median Spearman against the oracle d_k, all rounds: bodyfat -0.05; concrete_slump 0.05; mpg 0.16; yacht 0.25; datasets at or below 0.1: 2 / 4.
- Early-stop check, rand_true (ORACLE): median Spearman against the oracle d_k, all rounds: bodyfat -0.10; concrete_slump -0.05; mpg -0.20; yacht 0.03; datasets at or below 0.1: 4 / 4.

## Proxy quality: each variant's d_k against the oracle d_k of the same round

Oracle d_k = test-RMSE drop from adding arm k's candidate with its pool label, logged every round after the choice (for ctrl_* it is the variant's own d_k). Scored rounds = the rounds with a d_k (for *_full, the full-label rounds only). Spearman = correlation of the ranks across the five arms in one round (average ranks for ties; rounds where either is constant are skipped), median over rounds and seeds. Best-arm agreement = share of rounds whose largest variant d_k is an oracle maximum (tied maxima share the round), Wilson 95% CI treating rounds as independent; chance 1/5. First 25% = rounds that start within the first 25% of the label budget.

| Dataset | Variant | Seeds | Scored rounds | Spearman | Best-arm agreement | Spearman, first 25% | Best-arm agreement, first 25% | Spearman, 5 distinct candidates | Best-arm agreement, 5 distinct candidates |
|---|---|---|---|---|---|---|---|---|---|
| bodyfat | iw_true (ORACLE) | 20 | all rounds | -0.05 | 0.318 [0.304, 0.331] | 0.11 | 0.375 [0.347, 0.404] | 0.00 | 0.202 [0.175, 0.232] |
| bodyfat | iw_boot | 20 | all rounds | -0.05 | 0.326 [0.312, 0.340] | 0.05 | 0.389 [0.361, 0.418] | 0.10 | 0.208 [0.180, 0.239] |
| bodyfat | iw_full | 20 | full-label rounds | 0.00 | 0.337 [0.290, 0.387] | -0.25 | 0.330 [0.246, 0.427] | 0.05 | 0.266 [0.196, 0.350] |
| bodyfat | rand_true (ORACLE) | 20 | all rounds | -0.10 | 0.275 [0.262, 0.288] | -0.13 | 0.269 [0.244, 0.296] | -0.10 | 0.226 [0.206, 0.247] |
| bodyfat | rand_boot | 20 | all rounds | 0.00 | 0.271 [0.258, 0.284] | 0.10 | 0.314 [0.287, 0.342] | 0.00 | 0.193 [0.175, 0.212] |
| bodyfat | rand_full | 20 | full-label rounds | 0.00 | 0.313 [0.267, 0.364] | 0.08 | 0.350 [0.264, 0.447] | 0.00 | 0.276 [0.210, 0.354] |
| bodyfat | ctrl_softmax (ORACLE) | 20 | all rounds | 1.00 | 1.000 [0.999, 1.000] | 1.00 | 1.000 [0.997, 1.000] | 1.00 | 1.000 [0.995, 1.000] |
| bodyfat | ctrl_eps (ORACLE) | 20 | all rounds | 1.00 | 1.000 [0.999, 1.000] | 1.00 | 1.000 [0.997, 1.000] | 1.00 | 1.000 [0.998, 1.000] |
| concrete_slump | iw_true (ORACLE) | 20 | all rounds | 0.05 | 0.340 [0.318, 0.362] | -0.11 | 0.375 [0.331, 0.421] | 0.10 | 0.261 [0.208, 0.321] |
| concrete_slump | iw_boot | 20 | all rounds | 0.05 | 0.361 [0.339, 0.384] | -0.11 | 0.370 [0.327, 0.417] | -0.10 | 0.223 [0.173, 0.282] |
| concrete_slump | iw_full | 20 | full-label rounds | 0.10 | 0.346 [0.276, 0.425] | 0.25 | 0.425 [0.285, 0.578] | 0.10 | 0.357 [0.207, 0.542] |
| concrete_slump | rand_true (ORACLE) | 20 | all rounds | -0.05 | 0.294 [0.273, 0.315] | 0.11 | 0.341 [0.298, 0.386] | -0.10 | 0.187 [0.154, 0.225] |
| concrete_slump | rand_boot | 20 | all rounds | -0.05 | 0.289 [0.269, 0.311] | -0.08 | 0.302 [0.261, 0.347] | 0.00 | 0.200 [0.162, 0.244] |
| concrete_slump | rand_full | 20 | full-label rounds | 0.11 | 0.373 [0.300, 0.451] | -0.25 | 0.350 [0.221, 0.505] | 0.10 | 0.233 [0.118, 0.409] |
| concrete_slump | ctrl_softmax (ORACLE) | 20 | all rounds | 1.00 | 1.000 [0.998, 1.000] | 1.00 | 1.000 [0.991, 1.000] | 1.00 | 1.000 [0.984, 1.000] |
| concrete_slump | ctrl_eps (ORACLE) | 20 | all rounds | 1.00 | 1.000 [0.998, 1.000] | 1.00 | 1.000 [0.991, 1.000] | 1.00 | 1.000 [0.990, 1.000] |
| mpg | iw_true (ORACLE) | 20 | all rounds | 0.16 | 0.346 [0.335, 0.357] | 0.25 | 0.356 [0.334, 0.379] | 0.00 | 0.281 [0.255, 0.308] |
| mpg | iw_boot | 20 | all rounds | 0.10 | 0.334 [0.323, 0.345] | 0.05 | 0.320 [0.298, 0.342] | 0.00 | 0.215 [0.193, 0.239] |
| mpg | iw_full | 20 | full-label rounds | 0.08 | 0.297 [0.260, 0.337] | -0.05 | 0.293 [0.224, 0.373] | 0.10 | 0.249 [0.199, 0.307] |
| mpg | rand_true (ORACLE) | 20 | all rounds | -0.20 | 0.235 [0.225, 0.245] | -0.11 | 0.251 [0.231, 0.272] | -0.10 | 0.186 [0.169, 0.204] |
| mpg | rand_boot | 20 | all rounds | 0.00 | 0.277 [0.267, 0.288] | 0.00 | 0.285 [0.264, 0.307] | 0.00 | 0.211 [0.195, 0.227] |
| mpg | rand_full | 20 | full-label rounds | 0.05 | 0.311 [0.273, 0.351] | 0.16 | 0.279 [0.211, 0.358] | 0.00 | 0.265 [0.217, 0.318] |
| mpg | ctrl_softmax (ORACLE) | 20 | all rounds | 1.00 | 1.000 [0.999, 1.000] | 1.00 | 1.000 [0.998, 1.000] | 1.00 | 1.000 [0.996, 1.000] |
| mpg | ctrl_eps (ORACLE) | 20 | all rounds | 1.00 | 1.000 [0.999, 1.000] | 1.00 | 1.000 [0.998, 1.000] | 1.00 | 1.000 [0.998, 1.000] |
| yacht | iw_true (ORACLE) | 20 | all rounds | 0.25 | 0.370 [0.358, 0.383] | 0.20 | 0.348 [0.323, 0.374] | 0.30 | 0.312 [0.275, 0.352] |
| yacht | iw_boot | 20 | all rounds | 0.16 | 0.391 [0.379, 0.404] | 0.05 | 0.352 [0.327, 0.378] | 0.10 | 0.256 [0.217, 0.299] |
| yacht | iw_full | 20 | full-label rounds | 0.16 | 0.384 [0.340, 0.430] | 0.13 | 0.325 [0.248, 0.413] | 0.30 | 0.323 [0.222, 0.444] |
| yacht | rand_true (ORACLE) | 20 | all rounds | 0.03 | 0.316 [0.304, 0.329] | 0.16 | 0.346 [0.322, 0.372] | 0.00 | 0.246 [0.222, 0.272] |
| yacht | rand_boot | 20 | all rounds | 0.05 | 0.299 [0.287, 0.311] | -0.05 | 0.253 [0.231, 0.277] | 0.10 | 0.237 [0.216, 0.260] |
| yacht | rand_full | 20 | full-label rounds | 0.25 | 0.387 [0.343, 0.434] | 0.20 | 0.336 [0.258, 0.425] | 0.20 | 0.342 [0.261, 0.435] |
| yacht | ctrl_softmax (ORACLE) | 20 | all rounds | 1.00 | 1.000 [0.999, 1.000] | 1.00 | 1.000 [0.997, 1.000] | 1.00 | 1.000 [0.996, 1.000] |
| yacht | ctrl_eps (ORACLE) | 20 | all rounds | 1.00 | 1.000 [0.999, 1.000] | 1.00 | 1.000 [0.997, 1.000] | 1.00 | 1.000 [0.996, 1.000] |

## Equal labels: area under the test-RMSE curve

Every curve on the total-label axis (n_0 to n_0 + pool); 25% and full = the first 25% and all of the budget, the same label counts for every selector.

### Change in area vs Passive, mean over 4 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| iw_true (ORACLE) | -10.19% | -3.87% |
| iw_boot | -8.91% | -3.27% |
| iw_full | -10.71% | -4.18% |
| rand_true (ORACLE) | -8.53% | -3.20% |
| rand_boot | -5.83% | -2.31% |
| rand_full | -9.42% | -4.00% |
| ctrl_softmax (ORACLE) | -12.15% | -4.99% |
| ctrl_eps (ORACLE) | -10.87% | -4.74% |
| ss_true_test (ORACLE) | -11.03% | -4.89% |
| RandomArm (v2) | -9.23% | -3.31% |
| Fixed w=0.75 | -12.34% | -5.07% |
| best fixed weight | -13.71% | -5.50% |

### Paired counts per dataset, 95% CI over seeds: better / tie / worse (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| iw_true (ORACLE) | RandomArm (v2) | 1 / 2 / 1 | 1 / 3 / 0 |
| iw_true (ORACLE) | Fixed w=0.75 | 1 / 1 / 2 | 1 / 1 / 2 |
| iw_true (ORACLE) | best fixed weight | 1 / 0 / 3 | 1 / 0 / 3 |
| iw_true (ORACLE) | ss_true_test (ORACLE) | 1 / 1 / 2 | 1 / 1 / 2 |
| iw_boot | RandomArm (v2) | 0 / 3 / 1 | 0 / 3 / 1 |
| iw_boot | Fixed w=0.75 | 1 / 1 / 2 | 1 / 1 / 2 |
| iw_boot | best fixed weight | 0 / 1 / 3 | 0 / 2 / 2 |
| iw_boot | ss_true_test (ORACLE) | 1 / 1 / 2 | 1 / 1 / 2 |
| iw_full | RandomArm (v2) | 0 / 4 / 0 | 1 / 3 / 0 |
| iw_full | Fixed w=0.75 | 0 / 2 / 2 | 0 / 2 / 2 |
| iw_full | best fixed weight | 0 / 2 / 2 | 0 / 2 / 2 |
| iw_full | ss_true_test (ORACLE) | 0 / 3 / 1 | 0 / 3 / 1 |
| rand_true (ORACLE) | RandomArm (v2) | 0 / 3 / 1 | 0 / 2 / 2 |
| rand_true (ORACLE) | Fixed w=0.75 | 0 / 2 / 2 | 0 / 1 / 3 |
| rand_true (ORACLE) | best fixed weight | 0 / 2 / 2 | 0 / 1 / 3 |
| rand_true (ORACLE) | ss_true_test (ORACLE) | 0 / 3 / 1 | 0 / 2 / 2 |
| rand_boot | RandomArm (v2) | 0 / 3 / 1 | 0 / 3 / 1 |
| rand_boot | Fixed w=0.75 | 0 / 0 / 4 | 0 / 0 / 4 |
| rand_boot | best fixed weight | 0 / 0 / 4 | 0 / 0 / 4 |
| rand_boot | ss_true_test (ORACLE) | 0 / 1 / 3 | 0 / 1 / 3 |
| rand_full | RandomArm (v2) | 0 / 4 / 0 | 1 / 3 / 0 |
| rand_full | Fixed w=0.75 | 0 / 3 / 1 | 0 / 3 / 1 |
| rand_full | best fixed weight | 0 / 2 / 2 | 0 / 3 / 1 |
| rand_full | ss_true_test (ORACLE) | 0 / 2 / 2 | 0 / 2 / 2 |
| ctrl_softmax (ORACLE) | RandomArm (v2) | 1 / 3 / 0 | 2 / 2 / 0 |
| ctrl_softmax (ORACLE) | Fixed w=0.75 | 1 / 2 / 1 | 1 / 2 / 1 |
| ctrl_softmax (ORACLE) | best fixed weight | 1 / 2 / 1 | 1 / 2 / 1 |
| ctrl_softmax (ORACLE) | ss_true_test (ORACLE) | 1 / 2 / 1 | 1 / 2 / 1 |
| ctrl_eps (ORACLE) | RandomArm (v2) | 0 / 4 / 0 | 2 / 2 / 0 |
| ctrl_eps (ORACLE) | Fixed w=0.75 | 0 / 4 / 0 | 0 / 4 / 0 |
| ctrl_eps (ORACLE) | best fixed weight | 0 / 4 / 0 | 0 / 4 / 0 |
| ctrl_eps (ORACLE) | ss_true_test (ORACLE) | 0 / 4 / 0 | 0 / 4 / 0 |

### Per dataset vs Passive (% of reference area [95% CI])

| Dataset | iw_true (ORACLE), 25% | iw_true (ORACLE), full | iw_boot, 25% | iw_boot, full | iw_full, 25% | iw_full, full | rand_true (ORACLE), 25% | rand_true (ORACLE), full | rand_boot, 25% | rand_boot, full | rand_full, 25% | rand_full, full | ctrl_softmax (ORACLE), 25% | ctrl_softmax (ORACLE), full | ctrl_eps (ORACLE), 25% | ctrl_eps (ORACLE), full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bodyfat | -14.88% [-19.67%, -9.68%] better | -5.37% [-7.66%, -2.90%] better | -11.72% [-16.01%, -7.05%] better | -4.06% [-6.88%, -1.39%] better | -16.31% [-21.58%, -10.71%] better | -5.61% [-8.12%, -3.07%] better | -18.29% [-24.03%, -12.62%] better | -6.45% [-9.01%, -3.97%] better | -16.43% [-22.06%, -10.39%] better | -6.03% [-9.01%, -3.12%] better | -18.85% [-24.95%, -12.57%] better | -7.33% [-10.36%, -4.38%] better | -16.11% [-21.34%, -10.57%] better | -6.05% [-8.65%, -3.40%] better | -20.12% [-25.87%, -14.56%] better | -8.25% [-11.03%, -5.69%] better |
| concrete_slump | -10.95% [-20.50%, -1.74%] better | -4.79% [-8.97%, -0.98%] better | -11.08% [-21.13%, -2.53%] better | -4.74% [-10.13%, +0.12%] tie | -14.75% [-23.35%, -7.41%] better | -6.79% [-11.25%, -2.81%] better | -14.93% [-26.24%, -5.06%] better | -6.26% [-11.30%, -1.75%] better | -6.81% [-18.57%, +3.70%] tie | -3.12% [-8.37%, +1.88%] tie | -12.09% [-21.55%, -3.69%] better | -6.70% [-11.35%, -2.40%] better | -14.73% [-23.62%, -6.57%] better | -7.47% [-11.41%, -3.69%] better | -14.38% [-26.22%, -3.31%] better | -6.76% [-11.74%, -2.29%] better |
| mpg | -4.17% [-7.60%, -0.65%] better | -1.75% [-3.17%, -0.43%] better | -3.97% [-8.03%, +0.31%] tie | -1.57% [-3.24%, +0.24%] tie | -6.20% [-10.73%, -1.76%] better | -2.55% [-4.45%, -0.89%] better | -2.61% [-8.30%, +3.32%] tie | -1.20% [-3.41%, +0.99%] tie | -3.67% [-8.45%, +1.38%] tie | -1.76% [-3.59%, +0.03%] tie | -4.23% [-8.38%, -0.25%] better | -1.69% [-3.40%, -0.09%] better | -6.30% [-10.26%, -2.27%] better | -2.67% [-4.37%, -1.09%] better | -7.23% [-11.61%, -3.16%] better | -3.03% [-4.82%, -1.43%] better |
| yacht | -10.77% [-20.29%, -1.82%] better | -3.56% [-6.81%, -0.49%] better | -8.85% [-18.39%, +0.21%] tie | -2.72% [-6.00%, +0.38%] tie | -5.59% [-16.56%, +4.63%] tie | -1.79% [-5.59%, +1.89%] tie | +1.72% [-10.36%, +12.43%] tie | +1.13% [-2.89%, +4.87%] tie | +3.59% [-5.80%, +11.94%] tie | +1.68% [-1.64%, +4.82%] tie | -2.51% [-13.26%, +7.51%] tie | -0.28% [-3.89%, +3.06%] tie | -11.45% [-20.46%, -3.41%] better | -3.78% [-6.84%, -1.01%] better | -1.73% [-10.76%, +6.37%] tie | -0.90% [-4.09%, +2.05%] tie |

### Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | iw_true (ORACLE), 25% | iw_true (ORACLE), full | iw_boot, 25% | iw_boot, full | iw_full, 25% | iw_full, full | rand_true (ORACLE), 25% | rand_true (ORACLE), full | rand_boot, 25% | rand_boot, full | rand_full, 25% | rand_full, full | ctrl_softmax (ORACLE), 25% | ctrl_softmax (ORACLE), full | ctrl_eps (ORACLE), 25% | ctrl_eps (ORACLE), full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bodyfat | +5.16% [+1.61%, +8.78%] worse | +1.56% [-0.14%, +3.20%] tie | +9.06% [+4.74%, +13.33%] worse | +2.97% [+1.32%, +4.44%] worse | +3.39% [-0.11%, +6.72%] tie | +1.31% [-0.27%, +2.86%] tie | +0.95% [-3.58%, +4.90%] tie | +0.40% [-1.12%, +1.83%] tie | +3.24% [-0.02%, +6.66%] tie | +0.86% [-0.48%, +2.15%] tie | +0.26% [-3.78%, +4.17%] tie | -0.54% [-2.52%, +1.25%] tie | +3.64% [-0.13%, +7.62%] tie | +0.84% [-0.87%, +2.53%] tie | -1.32% [-4.96%, +2.29%] tie | -1.52% [-2.96%, -0.17%] better |
| concrete_slump | -3.71% [-12.93%, +5.82%] tie | -1.98% [-6.43%, +2.21%] tie | -3.85% [-13.76%, +4.51%] tie | -1.92% [-6.37%, +1.91%] tie | -7.81% [-17.16%, +0.62%] tie | -4.04% [-8.06%, -0.35%] better | -8.01% [-17.68%, +0.91%] tie | -3.50% [-7.57%, +0.42%] tie | +0.77% [-8.47%, +9.05%] tie | -0.26% [-4.20%, +3.28%] tie | -4.94% [-13.08%, +2.25%] tie | -3.94% [-6.98%, -1.15%] better | -7.79% [-17.00%, +0.38%] tie | -4.74% [-8.38%, -1.26%] better | -7.41% [-18.21%, +2.83%] tie | -4.01% [-8.13%, -0.26%] better |
| mpg | +2.23% [-1.02%, +5.41%] tie | +0.63% [-0.39%, +1.61%] tie | +2.44% [-0.56%, +5.37%] tie | +0.81% [-0.32%, +1.91%] tie | +0.06% [-1.99%, +2.07%] tie | -0.19% [-0.82%, +0.43%] tie | +3.89% [+0.74%, +7.33%] worse | +1.19% [+0.19%, +2.23%] worse | +2.76% [-0.43%, +6.18%] tie | +0.62% [-0.35%, +1.57%] tie | +2.17% [-1.03%, +5.33%] tie | +0.69% [-0.36%, +1.77%] tie | -0.04% [-3.75%, +3.12%] tie | -0.31% [-1.90%, +0.92%] tie | -1.04% [-3.13%, +1.08%] tie | -0.68% [-1.46%, +0.14%] tie |
| yacht | -6.96% [-12.03%, -1.88%] better | -2.40% [-4.18%, -0.70%] better | -4.96% [-9.67%, +0.09%] tie | -1.56% [-3.18%, +0.16%] tie | -1.56% [-6.33%, +2.90%] tie | -0.61% [-2.31%, +1.04%] tie | +6.06% [-0.04%, +11.71%] tie | +2.34% [+0.15%, +4.50%] worse | +8.02% [+3.30%, +12.57%] worse | +2.90% [+1.53%, +4.37%] worse | +1.66% [-3.98%, +7.91%] tie | +0.91% [-1.06%, +2.99%] tie | -7.67% [-11.96%, -3.47%] better | -2.63% [-4.11%, -1.18%] better | +2.46% [-1.55%, +6.36%] tie | +0.28% [-1.12%, +1.67%] tie |

### Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | iw_true (ORACLE), 25% | iw_true (ORACLE), full | iw_boot, 25% | iw_boot, full | iw_full, 25% | iw_full, full | rand_true (ORACLE), 25% | rand_true (ORACLE), full | rand_boot, 25% | rand_boot, full | rand_full, 25% | rand_full, full | ctrl_softmax (ORACLE), 25% | ctrl_softmax (ORACLE), full | ctrl_eps (ORACLE), 25% | ctrl_eps (ORACLE), full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bodyfat | +8.33% [+4.61%, +12.16%] worse | +2.94% [+1.62%, +4.36%] worse | +12.35% [+7.36%, +17.72%] worse | +4.37% [+2.53%, +6.31%] worse | +6.51% [+1.52%, +11.22%] worse | +2.68% [+0.86%, +4.57%] worse | +3.99% [-0.45%, +8.06%] tie | +1.77% [+0.47%, +2.94%] worse | +6.36% [+1.85%, +10.94%] worse | +2.23% [+0.30%, +4.09%] worse | +3.28% [-0.65%, +7.16%] tie | +0.81% [-0.75%, +2.20%] tie | +6.77% [+3.31%, +10.24%] worse | +2.21% [+0.94%, +3.39%] worse | +1.66% [-1.53%, +4.76%] tie | -0.19% [-1.32%, +0.84%] tie |
| concrete_slump | +5.23% [-2.06%, +12.59%] tie | +3.13% [-0.55%, +6.46%] tie | +5.07% [-3.53%, +14.40%] tie | +3.19% [-0.59%, +7.34%] tie | +0.74% [-5.63%, +7.70%] tie | +0.96% [-1.93%, +3.93%] tie | +0.52% [-6.57%, +7.84%] tie | +1.53% [-1.15%, +4.31%] tie | +10.12% [+1.69%, +19.38%] worse | +4.94% [+1.93%, +8.23%] worse | +3.88% [-2.65%, +10.00%] tie | +1.06% [-1.65%, +3.62%] tie | +0.76% [-7.47%, +9.36%] tie | +0.22% [-3.31%, +3.67%] tie | +1.18% [-5.77%, +9.10%] tie | +0.99% [-0.86%, +3.03%] tie |
| mpg | +5.04% [+1.94%, +8.20%] worse | +1.80% [+0.83%, +2.77%] worse | +5.26% [+1.56%, +9.12%] worse | +1.98% [+0.71%, +3.29%] worse | +2.82% [+0.60%, +5.14%] worse | +0.97% [+0.23%, +1.72%] worse | +6.75% [+3.43%, +10.40%] worse | +2.36% [+1.27%, +3.51%] worse | +5.60% [+2.66%, +8.71%] worse | +1.78% [+0.81%, +2.78%] worse | +4.98% [+2.85%, +7.09%] worse | +1.86% [+1.10%, +2.65%] worse | +2.71% [-0.69%, +5.75%] tie | +0.84% [-0.73%, +2.06%] tie | +1.69% [-0.59%, +4.23%] tie | +0.47% [-0.43%, +1.47%] tie |
| yacht | -7.27% [-11.86%, -2.69%] better | -2.53% [-4.32%, -0.73%] better | -5.27% [-10.03%, -0.49%] better | -1.68% [-3.43%, -0.04%] better | -1.88% [-5.42%, +1.70%] tie | -0.74% [-2.14%, +0.67%] tie | +5.71% [+0.87%, +10.37%] worse | +2.21% [+0.51%, +3.88%] worse | +7.66% [+3.10%, +12.10%] worse | +2.76% [+1.29%, +4.21%] worse | +1.32% [-3.13%, +7.09%] tie | +0.78% [-0.87%, +2.84%] tie | -7.98% [-11.70%, -4.37%] better | -2.75% [-4.10%, -1.43%] better | +2.12% [-1.26%, +5.73%] tie | +0.15% [-1.18%, +1.44%] tie |

### Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | iw_true (ORACLE), 25% | iw_true (ORACLE), full | iw_boot, 25% | iw_boot, full | iw_full, 25% | iw_full, full | rand_true (ORACLE), 25% | rand_true (ORACLE), full | rand_boot, 25% | rand_boot, full | rand_full, 25% | rand_full, full | ctrl_softmax (ORACLE), 25% | ctrl_softmax (ORACLE), full | ctrl_eps (ORACLE), 25% | ctrl_eps (ORACLE), full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bodyfat | w=0.75 | w=1.00 | +8.33% [+4.61%, +12.16%] worse | +3.06% [+1.52%, +4.75%] worse | +12.35% [+7.36%, +17.72%] worse | +4.49% [+2.35%, +6.49%] worse | +6.51% [+1.52%, +11.22%] worse | +2.80% [+0.91%, +4.90%] worse | +3.99% [-0.45%, +8.06%] tie | +1.88% [+0.51%, +3.28%] worse | +6.36% [+1.85%, +10.94%] worse | +2.35% [+0.55%, +4.14%] worse | +3.28% [-0.65%, +7.16%] tie | +0.92% [-0.50%, +2.25%] tie | +6.77% [+3.31%, +10.24%] worse | +2.32% [+0.88%, +3.89%] worse | +1.66% [-1.53%, +4.76%] tie | -0.07% [-1.26%, +1.06%] tie |
| concrete_slump | w=1.00 | w=1.00 | +11.15% [+2.32%, +19.95%] worse | +4.17% [+0.09%, +8.00%] worse | +10.99% [+1.23%, +21.21%] worse | +4.23% [-0.12%, +8.60%] tie | +6.41% [-0.97%, +14.54%] tie | +1.98% [-1.07%, +4.97%] tie | +6.18% [-1.34%, +13.30%] tie | +2.55% [-0.33%, +5.34%] tie | +16.32% [+8.06%, +24.60%] worse | +6.00% [+3.17%, +8.68%] worse | +9.73% [+3.16%, +16.34%] worse | +2.08% [-0.63%, +4.77%] tie | +6.44% [-2.71%, +15.83%] tie | +1.23% [-1.99%, +4.42%] tie | +6.88% [-0.13%, +14.04%] tie | +2.01% [-0.43%, +4.26%] tie |
| mpg | w=0.75 | w=0.75 | +5.04% [+1.94%, +8.20%] worse | +1.80% [+0.83%, +2.77%] worse | +5.26% [+1.56%, +9.12%] worse | +1.98% [+0.71%, +3.29%] worse | +2.82% [+0.60%, +5.14%] worse | +0.97% [+0.23%, +1.72%] worse | +6.75% [+3.43%, +10.40%] worse | +2.36% [+1.27%, +3.51%] worse | +5.60% [+2.66%, +8.71%] worse | +1.78% [+0.81%, +2.78%] worse | +4.98% [+2.85%, +7.09%] worse | +1.86% [+1.10%, +2.65%] worse | +2.71% [-0.69%, +5.75%] tie | +0.84% [-0.73%, +2.06%] tie | +1.69% [-0.59%, +4.23%] tie | +0.47% [-0.43%, +1.47%] tie |
| yacht | w=0.50 | w=0.50 | -6.29% [-11.86%, -1.18%] better | -1.83% [-3.85%, -0.02%] better | -4.28% [-9.39%, +0.94%] tie | -0.98% [-2.78%, +0.81%] tie | -0.85% [-4.26%, +2.35%] tie | -0.03% [-1.25%, +1.15%] tie | +6.82% [+2.29%, +11.42%] worse | +2.94% [+1.23%, +4.69%] worse | +8.79% [+3.44%, +13.74%] worse | +3.50% [+1.90%, +5.05%] worse | +2.38% [-2.86%, +8.56%] tie | +1.50% [-0.20%, +3.50%] tie | -7.01% [-11.21%, -3.12%] better | -2.06% [-3.46%, -0.78%] better | +3.19% [-0.99%, +7.16%] tie | +0.87% [-0.63%, +2.29%] tie |

### Per dataset vs ss_true_test (ORACLE) (% of reference area [95% CI])

| Dataset | iw_true (ORACLE), 25% | iw_true (ORACLE), full | iw_boot, 25% | iw_boot, full | iw_full, 25% | iw_full, full | rand_true (ORACLE), 25% | rand_true (ORACLE), full | rand_boot, 25% | rand_boot, full | rand_full, 25% | rand_full, full | ctrl_softmax (ORACLE), 25% | ctrl_softmax (ORACLE), full | ctrl_eps (ORACLE), 25% | ctrl_eps (ORACLE), full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bodyfat | +8.79% [+3.79%, +14.06%] worse | +3.61% [+1.48%, +6.00%] worse | +12.82% [+5.78%, +20.12%] worse | +5.05% [+2.23%, +8.03%] worse | +6.96% [+1.04%, +13.00%] worse | +3.35% [+0.91%, +6.10%] worse | +4.43% [-0.36%, +9.21%] tie | +2.43% [+0.66%, +4.21%] worse | +6.81% [+2.25%, +11.89%] worse | +2.89% [+0.64%, +5.39%] worse | +3.72% [+0.53%, +6.84%] worse | +1.46% [+0.15%, +2.81%] worse | +7.22% [+2.70%, +11.94%] worse | +2.87% [+1.06%, +4.93%] worse | +2.09% [-0.99%, +5.27%] tie | +0.46% [-0.79%, +1.89%] tie |
| concrete_slump | +2.96% [-6.38%, +12.26%] tie | +2.69% [-1.28%, +6.39%] tie | +2.81% [-8.85%, +13.40%] tie | +2.75% [-2.37%, +7.55%] tie | -1.42% [-11.21%, +7.49%] tie | +0.53% [-3.51%, +4.50%] tie | -1.64% [-9.04%, +5.05%] tie | +1.10% [-2.19%, +4.55%] tie | +7.75% [-1.01%, +15.69%] tie | +4.50% [+0.86%, +7.84%] worse | +1.64% [-6.41%, +8.81%] tie | +0.63% [-2.28%, +3.32%] tie | -1.40% [-12.15%, +8.80%] tie | -0.21% [-4.20%, +3.77%] tie | -1.00% [-9.38%, +6.36%] tie | +0.56% [-2.61%, +3.42%] tie |
| mpg | +3.48% [+0.76%, +6.32%] worse | +1.22% [+0.30%, +2.17%] worse | +3.70% [+0.73%, +6.84%] worse | +1.40% [+0.42%, +2.39%] worse | +1.29% [-0.93%, +3.51%] tie | +0.39% [-0.54%, +1.37%] tie | +5.16% [+1.71%, +9.11%] worse | +1.78% [+0.49%, +3.20%] worse | +4.03% [+0.72%, +7.84%] worse | +1.20% [-0.02%, +2.55%] tie | +3.42% [+0.56%, +6.47%] worse | +1.28% [+0.09%, +2.55%] worse | +1.18% [-2.14%, +4.31%] tie | +0.27% [-1.07%, +1.51%] tie | +0.18% [-1.77%, +2.23%] tie | -0.10% [-1.11%, +0.92%] tie |
| yacht | -9.43% [-14.99%, -4.52%] better | -2.89% [-4.75%, -1.16%] better | -7.48% [-13.91%, -1.92%] better | -2.05% [-4.25%, -0.05%] better | -4.18% [-10.18%, +1.95%] tie | -1.11% [-3.16%, +0.91%] tie | +3.24% [-2.14%, +8.12%] tie | +1.82% [-0.19%, +3.73%] tie | +5.14% [+1.03%, +9.40%] worse | +2.38% [+0.97%, +3.81%] worse | -1.05% [-6.46%, +5.15%] tie | +0.41% [-1.59%, +2.49%] tie | -10.13% [-15.87%, -4.92%] better | -3.11% [-4.99%, -1.37%] better | -0.27% [-2.45%, +1.64%] tie | -0.22% [-0.87%, +0.42%] tie |

## Lock-in

### Most-pulled arm per seed: share of seeds, w=0 / 0.25 / 0.5 / 0.75 / 1

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | ss_true_test (ORACLE) | iw_true (ORACLE) | iw_boot | iw_full | rand_true (ORACLE) | rand_boot | rand_full | ctrl_softmax (ORACLE) | ctrl_eps (ORACLE) |
|---|---|---|---|---|---|---|---|---|---|
| bodyfat | 0.15 / 0.35 / 0.10 / 0.15 / 0.25 | 0.25 / 0.10 / 0.20 / 0.15 / 0.30 | 0.25 / 0.10 / 0.05 / 0.25 / 0.35 | 0.10 / 0.10 / 0.15 / 0.15 / 0.50 | 0.25 / 0.00 / 0.25 / 0.45 / 0.05 | 0.20 / 0.05 / 0.15 / 0.20 / 0.40 | 0.10 / 0.20 / 0.30 / 0.20 / 0.20 | 0.45 / 0.10 / 0.15 / 0.25 / 0.05 | 0.15 / 0.20 / 0.30 / 0.10 / 0.25 |
| concrete_slump | 0.30 / 0.00 / 0.30 / 0.20 / 0.20 | 0.25 / 0.05 / 0.30 / 0.05 / 0.35 | 0.20 / 0.15 / 0.10 / 0.40 / 0.15 | 0.50 / 0.15 / 0.00 / 0.05 / 0.30 | 0.10 / 0.15 / 0.15 / 0.15 / 0.45 | 0.30 / 0.10 / 0.20 / 0.10 / 0.30 | 0.45 / 0.20 / 0.05 / 0.10 / 0.20 | 0.20 / 0.20 / 0.20 / 0.10 / 0.30 | 0.10 / 0.30 / 0.25 / 0.15 / 0.20 |
| mpg | 0.15 / 0.15 / 0.10 / 0.45 / 0.15 | 0.25 / 0.10 / 0.00 / 0.05 / 0.60 | 0.00 / 0.25 / 0.25 / 0.25 / 0.25 | 0.05 / 0.00 / 0.20 / 0.35 / 0.40 | 0.25 / 0.05 / 0.10 / 0.25 / 0.35 | 0.05 / 0.25 / 0.05 / 0.35 / 0.30 | 0.20 / 0.20 / 0.35 / 0.10 / 0.15 | 0.30 / 0.10 / 0.10 / 0.05 / 0.45 | 0.15 / 0.10 / 0.05 / 0.35 / 0.35 |
| yacht | 0.05 / 0.20 / 0.10 / 0.55 / 0.10 | 0.15 / 0.00 / 0.10 / 0.50 / 0.25 | 0.00 / 0.00 / 0.10 / 0.70 / 0.20 | 0.00 / 0.05 / 0.05 / 0.45 / 0.45 | 0.15 / 0.10 / 0.10 / 0.35 / 0.30 | 0.25 / 0.25 / 0.05 / 0.30 / 0.15 | 0.05 / 0.15 / 0.20 / 0.40 / 0.20 | 0.25 / 0.20 / 0.05 / 0.25 / 0.25 | 0.05 / 0.05 / 0.10 / 0.50 / 0.30 |
| Datasets where w=0.75 is the most common most-pulled arm | 2 / 4 | 1 / 4 | 2 / 4 | 1 / 4 | 2 / 4 | 2 / 4 | 1 / 4 | 0 / 4 | 2 / 4 |

### Leader after round 10

Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share of seeds whose most-pulled arm is the leader at round 10 / median over seeds of the last round at which the leader changed.

| Dataset | ss_true_test (ORACLE) | iw_true (ORACLE) | iw_boot | iw_full | rand_true (ORACLE) | rand_boot | rand_full | ctrl_softmax (ORACLE) | ctrl_eps (ORACLE) |
|---|---|---|---|---|---|---|---|---|---|
| bodyfat | 0.20 / 199.5 | 0.25 / 134.5 | 0.30 / 180.5 | 0.25 / 130 | 0.25 / 185.5 | 0.10 / 156.5 | 0.20 / 140 | 0.30 / 154.5 | 0.10 / 187 |
| concrete_slump | 0.25 / 62 | 0.45 / 57.5 | 0.30 / 71 | 0.55 / 40 | 0.40 / 75 | 0.35 / 74 | 0.70 / 30 | 0.35 / 62.5 | 0.15 / 53.5 |
| mpg | 0.40 / 197.5 | 0.35 / 141 | 0.20 / 287.5 | 0.30 / 165 | 0.35 / 265.5 | 0.25 / 297 | 0.55 / 185 | 0.40 / 137 | 0.15 / 210 |
| yacht | 0.45 / 131.5 | 0.20 / 146.5 | 0.10 / 148 | 0.25 / 100 | 0.20 / 133.5 | 0.45 / 233.5 | 0.15 / 155 | 0.30 / 167 | 0.30 / 143.5 |

## Evaluation sets

### Softmax query: importance weights

Cell: median / 90th percentile of the largest normalized weight max w_i / sum w_i, and median ESS (sum w_i)^2 / sum w_i^2 as a fraction of the labelled-set size, over rounds and seeds.

| Dataset | iw_true (ORACLE) | iw_boot | iw_full | ctrl_softmax (ORACLE) |
|---|---|---|---|---|
| bodyfat | 0.088 / 0.270 / 0.35 | 0.077 / 0.248 / 0.36 | 0.089 / 0.279 / 0.31 | 0.104 / 0.300 / 0.32 |
| concrete_slump | 0.125 / 0.300 / 0.48 | 0.121 / 0.300 / 0.49 | 0.152 / 0.385 / 0.36 | 0.134 / 0.313 / 0.44 |
| mpg | 0.053 / 0.163 / 0.35 | 0.045 / 0.146 / 0.42 | 0.067 / 0.190 / 0.29 | 0.053 / 0.154 / 0.38 |
| yacht | 0.051 / 0.169 / 0.38 | 0.051 / 0.178 / 0.37 | 0.068 / 0.195 / 0.30 | 0.051 / 0.162 / 0.37 |

### Eps query: evaluation points

Cell: median over seeds of the evaluation points (initial points plus eps-round queries) at 25% and at 100% of the budget.

| Dataset | Pool | rand_true (ORACLE) | rand_boot | rand_full | ctrl_eps (ORACLE) |
|---|---|---|---|---|---|
| bodyfat | 224 | 7 / 24 | 7 / 24 | 6 / 16 | 7 / 24 |
| concrete_slump | 90 | 4 / 11 | 4 / 11 | 4 / 9 | 4 / 11 |
| mpg | 349 | 11.5 / 37 | 11.5 / 37 | 8.5 / 26 | 11.5 / 37 |
| yacht | 275 | 9 / 30 | 9 / 30 | 6 / 21 | 9 / 30 |
