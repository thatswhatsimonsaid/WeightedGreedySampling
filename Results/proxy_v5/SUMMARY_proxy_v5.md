# Proxy tests v5: unbiased evaluation sets and non-model labels

Five arms {0, 0.25, 0.5, 0.75, 1}, full information, d_k standardized across arms per round, no forced opening, as ss_true_test; d_k = LOO error before less after adding arm k's candidate, on the evaluation set of the variant: iw = importance-weighted LOO over the labelled set with the softmax query (tau = 1); rand = LOO over the initial points and the eps = 0.1 random queries. Labels: true = the pool label; boot = 10 bootstrap predictions; full = pool labels of every distinct candidate bought on rounds 0, 10, 20, ... (all charged). ctrl_softmax and ctrl_eps = ss_true_test with the softmax and eps queries. ORACLE = the pool label of an unlabelled candidate or the test set enters the reward. Datasets: beer, bodyfat, concrete_cs, concrete_flow, concrete_slump, dgp_three_regime, dgp_two_regime, housing, mpg, no2, pm10, qsar, yacht; seeds per dataset: beer 100, bodyfat 100, concrete_cs 100, concrete_flow 100, concrete_slump 100, dgp_three_regime 100, dgp_two_regime 100, housing 100, mpg 100, no2 100, pm10 100, qsar 100, yacht 100. Comparators, not rerun, on the same seeds: the v2 random arm, the September passive and fixed-weight runs, and ss_true_test.

## Checks

- iw_true (ORACLE): selector-path test-set reads 0, oracle-logging reads 2750500; pulled arm's oracle refit equal to the next round's test RMSE on 57089 / 57089 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; weights rebuilt from the logged q: largest difference in the largest normalized weight or the ESS 1.1e-13, smallest q 3.82e-05 (all > 0: True).
- iw_boot: selector-path test-set reads 0 (run with AssertNoTestAccess, which stops a run at the first read), oracle-logging reads 2750500; pulled arm's oracle refit equal to the next round's test RMSE on 53898 / 53898 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; weights rebuilt from the logged q: largest difference in the largest normalized weight or the ESS 1.1e-13, smallest q 1.50e-05 (all > 0: True).
- iw_full: selector-path test-set reads 0 (run with AssertNoTestAccess, which stops a run at the first read), oracle-logging reads 2068150; pulled arm's oracle refit equal to the next round's test RMSE on 32726 / 32726 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; 42068 full-label rounds, rounds whose labels charged differ from the distinct candidates (full-label rounds) or from 1 (other rounds): 0; weights rebuilt from the logged q: largest difference in the largest normalized weight or the ESS 5.7e-14, smallest q 4.64e-05 (all > 0: True).
- rand_true (ORACLE): selector-path test-set reads 0, oracle-logging reads 2750500; pulled arm's oracle refit equal to the next round's test RMSE on 495460 / 495460 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; evaluation points rebuilt as the initial points plus the eps-round queries: rounds that differ 0, eps rounds with one query each: True.
- rand_boot: selector-path test-set reads 0 (run with AssertNoTestAccess, which stops a run at the first read), oracle-logging reads 2750500; pulled arm's oracle refit equal to the next round's test RMSE on 495413 / 495413 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; evaluation points rebuilt as the initial points plus the eps-round queries: rounds that differ 0, eps rounds with one query each: True.
- rand_full: selector-path test-set reads 0 (run with AssertNoTestAccess, which stops a run at the first read), oracle-logging reads 2047720; pulled arm's oracle refit equal to the next round's test RMSE on 331988 / 331988 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; 41594 full-label rounds, rounds whose labels charged differ from the distinct candidates (full-label rounds) or from 1 (other rounds): 0; evaluation points rebuilt as the initial points plus the eps-round queries: rounds that differ 0, eps rounds with one query each: True.
- ctrl_softmax (ORACLE): selector-path test-set reads 3301900, oracle-logging reads 2750500; pulled arm's oracle refit equal to the next round's test RMSE on 59167 / 59167 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; weights rebuilt from the logged q: largest difference in the largest normalized weight or the ESS 1.1e-13, smallest q 4.12e-05 (all > 0: True).
- ctrl_eps (ORACLE): selector-path test-set reads 3301900, oracle-logging reads 2750500; pulled arm's oracle refit equal to the next round's test RMSE on 495473 / 495473 rounds whose query is that candidate alone; rewards equal to the standardized d_k on the scored rounds to 0.0e+00; runs whose labels do not total the budget: 0; evaluation points rebuilt as the initial points plus the eps-round queries: rounds that differ 0, eps rounds with one query each: True.
- Early-stop check, iw_true (ORACLE): median Spearman against the oracle d_k, all rounds: beer -0.05; bodyfat 0.00; concrete_cs -0.11; concrete_flow -0.10; concrete_slump -0.05; dgp_three_regime 0.30; dgp_two_regime 0.00; housing 0.16; mpg 0.05; no2 0.05; pm10 -0.05; qsar 0.16; yacht 0.11; datasets at or below 0.1: 9 / 13.
- Early-stop check, rand_true (ORACLE): median Spearman against the oracle d_k, all rounds: beer 0.00; bodyfat -0.05; concrete_cs -0.10; concrete_flow -0.05; concrete_slump 0.05; dgp_three_regime 0.20; dgp_two_regime 0.00; housing 0.20; mpg -0.11; no2 0.00; pm10 0.16; qsar 0.10; yacht 0.10; datasets at or below 0.1: 10 / 13.

## Proxy quality: each variant's d_k against the oracle d_k of the same round

Oracle d_k = test-RMSE drop from adding arm k's candidate with its pool label, logged every round after the choice (for ctrl_* it is the variant's own d_k). Scored rounds = the rounds with a d_k (for *_full, the full-label rounds only). Spearman = correlation of the ranks across the five arms in one round (average ranks for ties; rounds where either is constant are skipped), median over rounds and seeds. Best-arm agreement = share of rounds whose largest variant d_k is an oracle maximum (tied maxima share the round), Wilson 95% CI treating rounds as independent; chance 1/5. First 25% = rounds that start within the first 25% of the label budget.

| Dataset | Variant | Seeds | Scored rounds | Spearman | Best-arm agreement | Spearman, first 25% | Best-arm agreement, first 25% | Spearman, 5 distinct candidates | Best-arm agreement, 5 distinct candidates |
|---|---|---|---|---|---|---|---|---|---|
| beer | iw_true (ORACLE) | 100 | all rounds | -0.05 | 0.316 [0.311, 0.321] | -0.05 | 0.325 [0.315, 0.335] | 0.00 | 0.256 [0.246, 0.266] |
| beer | iw_boot | 100 | all rounds | 0.00 | 0.323 [0.318, 0.328] | -0.05 | 0.322 [0.312, 0.332] | 0.00 | 0.220 [0.209, 0.231] |
| beer | iw_full | 100 | full-label rounds | 0.00 | 0.314 [0.296, 0.333] | 0.00 | 0.361 [0.326, 0.397] | 0.00 | 0.277 [0.251, 0.306] |
| beer | rand_true (ORACLE) | 100 | all rounds | 0.00 | 0.308 [0.303, 0.313] | -0.05 | 0.280 [0.270, 0.290] | 0.00 | 0.261 [0.254, 0.269] |
| beer | rand_boot | 100 | all rounds | 0.05 | 0.304 [0.299, 0.309] | 0.00 | 0.301 [0.291, 0.311] | 0.00 | 0.232 [0.224, 0.240] |
| beer | rand_full | 100 | full-label rounds | 0.00 | 0.311 [0.294, 0.330] | -0.05 | 0.337 [0.303, 0.373] | 0.00 | 0.267 [0.243, 0.292] |
| beer | ctrl_softmax (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [0.999, 1.000] |
| beer | ctrl_eps (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| bodyfat | iw_true (ORACLE) | 100 | all rounds | 0.00 | 0.343 [0.337, 0.350] | -0.11 | 0.345 [0.333, 0.358] | 0.00 | 0.244 [0.231, 0.257] |
| bodyfat | iw_boot | 100 | all rounds | 0.05 | 0.332 [0.326, 0.338] | 0.10 | 0.397 [0.384, 0.410] | 0.10 | 0.215 [0.202, 0.227] |
| bodyfat | iw_full | 100 | full-label rounds | 0.05 | 0.337 [0.316, 0.360] | -0.05 | 0.402 [0.360, 0.446] | 0.10 | 0.275 [0.241, 0.312] |
| bodyfat | rand_true (ORACLE) | 100 | all rounds | -0.05 | 0.292 [0.286, 0.298] | -0.05 | 0.313 [0.301, 0.325] | 0.00 | 0.241 [0.232, 0.250] |
| bodyfat | rand_boot | 100 | all rounds | 0.00 | 0.283 [0.277, 0.289] | -0.05 | 0.325 [0.313, 0.338] | 0.00 | 0.209 [0.200, 0.218] |
| bodyfat | rand_full | 100 | full-label rounds | 0.00 | 0.314 [0.293, 0.336] | 0.00 | 0.358 [0.317, 0.401] | 0.00 | 0.259 [0.229, 0.291] |
| bodyfat | ctrl_softmax (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [0.999, 1.000] | 1.00 | 1.000 [0.999, 1.000] |
| bodyfat | ctrl_eps (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [0.999, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| concrete_cs | iw_true (ORACLE) | 100 | all rounds | -0.11 | 0.333 [0.323, 0.343] | -0.11 | 0.294 [0.275, 0.313] | -0.10 | 0.170 [0.142, 0.200] |
| concrete_cs | iw_boot | 100 | all rounds | -0.05 | 0.361 [0.351, 0.371] | 0.05 | 0.354 [0.334, 0.374] | 0.00 | 0.171 [0.143, 0.203] |
| concrete_cs | iw_full | 100 | full-label rounds | -0.10 | 0.361 [0.329, 0.395] | -0.25 | 0.355 [0.292, 0.423] | -0.10 | 0.203 [0.125, 0.312] |
| concrete_cs | rand_true (ORACLE) | 100 | all rounds | -0.10 | 0.319 [0.309, 0.328] | -0.11 | 0.290 [0.272, 0.310] | -0.10 | 0.228 [0.207, 0.250] |
| concrete_cs | rand_boot | 100 | all rounds | -0.05 | 0.326 [0.317, 0.336] | -0.05 | 0.320 [0.300, 0.339] | 0.00 | 0.225 [0.205, 0.246] |
| concrete_cs | rand_full | 100 | full-label rounds | 0.00 | 0.340 [0.307, 0.374] | -0.16 | 0.279 [0.221, 0.344] | 0.10 | 0.274 [0.203, 0.359] |
| concrete_cs | ctrl_softmax (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [0.998, 1.000] | 1.00 | 1.000 [0.993, 1.000] |
| concrete_cs | ctrl_eps (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [0.998, 1.000] | 1.00 | 1.000 [0.998, 1.000] |
| concrete_flow | iw_true (ORACLE) | 100 | all rounds | -0.10 | 0.311 [0.301, 0.320] | -0.10 | 0.357 [0.338, 0.378] | -0.10 | 0.180 [0.160, 0.202] |
| concrete_flow | iw_boot | 100 | all rounds | -0.05 | 0.330 [0.320, 0.340] | -0.10 | 0.362 [0.343, 0.383] | 0.00 | 0.213 [0.192, 0.236] |
| concrete_flow | iw_full | 100 | full-label rounds | 0.00 | 0.325 [0.293, 0.359] | -0.25 | 0.274 [0.217, 0.339] | 0.10 | 0.217 [0.157, 0.291] |
| concrete_flow | rand_true (ORACLE) | 100 | all rounds | -0.05 | 0.300 [0.290, 0.309] | 0.05 | 0.334 [0.314, 0.354] | -0.10 | 0.210 [0.194, 0.226] |
| concrete_flow | rand_boot | 100 | all rounds | -0.05 | 0.296 [0.286, 0.305] | 0.00 | 0.327 [0.308, 0.347] | 0.00 | 0.199 [0.184, 0.216] |
| concrete_flow | rand_full | 100 | full-label rounds | -0.16 | 0.296 [0.265, 0.330] | -0.25 | 0.295 [0.236, 0.362] | -0.10 | 0.245 [0.191, 0.309] |
| concrete_flow | ctrl_softmax (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [0.998, 1.000] | 1.00 | 1.000 [0.997, 1.000] |
| concrete_flow | ctrl_eps (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [0.998, 1.000] | 1.00 | 1.000 [0.998, 1.000] |
| concrete_slump | iw_true (ORACLE) | 100 | all rounds | -0.05 | 0.341 [0.332, 0.351] | -0.11 | 0.390 [0.370, 0.411] | -0.05 | 0.202 [0.180, 0.227] |
| concrete_slump | iw_boot | 100 | all rounds | -0.05 | 0.344 [0.334, 0.354] | -0.11 | 0.385 [0.365, 0.405] | 0.00 | 0.202 [0.181, 0.225] |
| concrete_slump | iw_full | 100 | full-label rounds | 0.05 | 0.345 [0.312, 0.379] | -0.16 | 0.363 [0.300, 0.432] | 0.20 | 0.221 [0.161, 0.295] |
| concrete_slump | rand_true (ORACLE) | 100 | all rounds | 0.05 | 0.321 [0.311, 0.330] | 0.05 | 0.350 [0.330, 0.370] | 0.00 | 0.218 [0.202, 0.235] |
| concrete_slump | rand_boot | 100 | all rounds | -0.05 | 0.296 [0.287, 0.306] | -0.05 | 0.318 [0.299, 0.338] | 0.00 | 0.217 [0.200, 0.235] |
| concrete_slump | rand_full | 100 | full-label rounds | -0.05 | 0.330 [0.297, 0.364] | -0.11 | 0.355 [0.292, 0.423] | 0.10 | 0.211 [0.153, 0.282] |
| concrete_slump | ctrl_softmax (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [0.998, 1.000] | 1.00 | 1.000 [0.997, 1.000] |
| concrete_slump | ctrl_eps (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [0.998, 1.000] | 1.00 | 1.000 [0.998, 1.000] |
| dgp_three_regime | iw_true (ORACLE) | 100 | all rounds | 0.30 | 0.425 [0.422, 0.427] | -0.25 | 0.314 [0.309, 0.319] | 0.00 | 0.354 [0.350, 0.359] |
| dgp_three_regime | iw_boot | 100 | all rounds | -0.05 | 0.295 [0.292, 0.297] | -0.05 | 0.264 [0.259, 0.268] | 0.00 | 0.257 [0.253, 0.261] |
| dgp_three_regime | iw_full | 100 | full-label rounds | 0.25 | 0.406 [0.397, 0.416] | 0.25 | 0.416 [0.397, 0.435] | 0.30 | 0.389 [0.376, 0.402] |
| dgp_three_regime | rand_true (ORACLE) | 100 | all rounds | 0.20 | 0.398 [0.396, 0.401] | 0.10 | 0.379 [0.374, 0.385] | 0.30 | 0.396 [0.393, 0.400] |
| dgp_three_regime | rand_boot | 100 | all rounds | 0.00 | 0.277 [0.275, 0.280] | 0.00 | 0.261 [0.256, 0.266] | 0.00 | 0.255 [0.253, 0.258] |
| dgp_three_regime | rand_full | 100 | full-label rounds | 0.10 | 0.381 [0.372, 0.391] | 0.58 | 0.445 [0.425, 0.464] | 0.00 | 0.350 [0.338, 0.362] |
| dgp_three_regime | ctrl_softmax (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| dgp_three_regime | ctrl_eps (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| dgp_two_regime | iw_true (ORACLE) | 100 | all rounds | 0.00 | 0.332 [0.329, 0.335] | -0.05 | 0.299 [0.293, 0.305] | 0.00 | 0.318 [0.314, 0.322] |
| dgp_two_regime | iw_boot | 100 | all rounds | 0.00 | 0.255 [0.252, 0.258] | 0.00 | 0.219 [0.213, 0.224] | 0.00 | 0.232 [0.229, 0.236] |
| dgp_two_regime | iw_full | 100 | full-label rounds | 0.10 | 0.362 [0.350, 0.373] | 0.05 | 0.355 [0.333, 0.379] | 0.10 | 0.344 [0.331, 0.358] |
| dgp_two_regime | rand_true (ORACLE) | 100 | all rounds | 0.00 | 0.330 [0.327, 0.333] | -0.20 | 0.291 [0.286, 0.297] | 0.00 | 0.321 [0.317, 0.324] |
| dgp_two_regime | rand_boot | 100 | all rounds | 0.00 | 0.258 [0.255, 0.261] | 0.00 | 0.243 [0.237, 0.248] | 0.00 | 0.241 [0.238, 0.245] |
| dgp_two_regime | rand_full | 100 | full-label rounds | 0.30 | 0.401 [0.389, 0.413] | 0.10 | 0.380 [0.358, 0.404] | 0.30 | 0.386 [0.372, 0.400] |
| dgp_two_regime | ctrl_softmax (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| dgp_two_regime | ctrl_eps (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| housing | iw_true (ORACLE) | 100 | all rounds | 0.16 | 0.362 [0.357, 0.366] | 0.16 | 0.370 [0.361, 0.379] | 0.10 | 0.285 [0.276, 0.294] |
| housing | iw_boot | 100 | all rounds | -0.05 | 0.320 [0.316, 0.325] | 0.00 | 0.342 [0.334, 0.351] | -0.10 | 0.237 [0.229, 0.246] |
| housing | iw_full | 100 | full-label rounds | 0.25 | 0.381 [0.365, 0.398] | 0.25 | 0.401 [0.370, 0.433] | 0.30 | 0.350 [0.327, 0.374] |
| housing | rand_true (ORACLE) | 100 | all rounds | 0.20 | 0.339 [0.335, 0.344] | 0.20 | 0.340 [0.331, 0.348] | 0.30 | 0.313 [0.306, 0.320] |
| housing | rand_boot | 100 | all rounds | 0.00 | 0.282 [0.277, 0.286] | 0.00 | 0.282 [0.274, 0.291] | 0.00 | 0.221 [0.215, 0.228] |
| housing | rand_full | 100 | full-label rounds | 0.16 | 0.342 [0.326, 0.358] | 0.25 | 0.365 [0.334, 0.397] | 0.20 | 0.320 [0.300, 0.341] |
| housing | ctrl_softmax (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| housing | ctrl_eps (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| mpg | iw_true (ORACLE) | 100 | all rounds | 0.05 | 0.322 [0.317, 0.327] | 0.05 | 0.328 [0.318, 0.338] | -0.10 | 0.192 [0.182, 0.203] |
| mpg | iw_boot | 100 | all rounds | 0.05 | 0.321 [0.316, 0.325] | 0.05 | 0.335 [0.325, 0.345] | 0.10 | 0.217 [0.207, 0.227] |
| mpg | iw_full | 100 | full-label rounds | 0.00 | 0.291 [0.274, 0.308] | 0.11 | 0.332 [0.299, 0.368] | 0.00 | 0.253 [0.229, 0.278] |
| mpg | rand_true (ORACLE) | 100 | all rounds | -0.11 | 0.253 [0.248, 0.257] | -0.05 | 0.256 [0.247, 0.265] | -0.10 | 0.219 [0.211, 0.226] |
| mpg | rand_boot | 100 | all rounds | 0.00 | 0.274 [0.269, 0.278] | 0.00 | 0.281 [0.272, 0.291] | 0.00 | 0.216 [0.209, 0.223] |
| mpg | rand_full | 100 | full-label rounds | 0.00 | 0.280 [0.264, 0.298] | 0.10 | 0.306 [0.273, 0.341] | 0.00 | 0.248 [0.227, 0.271] |
| mpg | ctrl_softmax (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [0.999, 1.000] |
| mpg | ctrl_eps (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| no2 | iw_true (ORACLE) | 100 | all rounds | 0.05 | 0.307 [0.303, 0.311] | 0.05 | 0.292 [0.283, 0.300] | 0.00 | 0.249 [0.241, 0.257] |
| no2 | iw_boot | 100 | all rounds | 0.00 | 0.290 [0.285, 0.294] | 0.00 | 0.295 [0.287, 0.304] | 0.00 | 0.226 [0.218, 0.233] |
| no2 | iw_full | 100 | full-label rounds | 0.05 | 0.312 [0.296, 0.328] | 0.11 | 0.349 [0.318, 0.381] | 0.00 | 0.277 [0.257, 0.297] |
| no2 | rand_true (ORACLE) | 100 | all rounds | 0.00 | 0.288 [0.284, 0.292] | 0.05 | 0.286 [0.277, 0.294] | 0.00 | 0.256 [0.250, 0.261] |
| no2 | rand_boot | 100 | all rounds | 0.00 | 0.259 [0.255, 0.263] | 0.00 | 0.255 [0.247, 0.263] | 0.00 | 0.219 [0.213, 0.224] |
| no2 | rand_full | 100 | full-label rounds | 0.00 | 0.282 [0.267, 0.298] | 0.10 | 0.329 [0.299, 0.360] | 0.00 | 0.253 [0.235, 0.272] |
| no2 | ctrl_softmax (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| no2 | ctrl_eps (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| pm10 | iw_true (ORACLE) | 100 | all rounds | -0.05 | 0.280 [0.276, 0.284] | -0.10 | 0.265 [0.257, 0.273] | 0.00 | 0.224 [0.217, 0.231] |
| pm10 | iw_boot | 100 | all rounds | 0.00 | 0.278 [0.274, 0.282] | 0.05 | 0.289 [0.281, 0.298] | 0.00 | 0.218 [0.212, 0.225] |
| pm10 | iw_full | 100 | full-label rounds | 0.10 | 0.329 [0.314, 0.346] | 0.11 | 0.342 [0.312, 0.374] | 0.10 | 0.302 [0.281, 0.323] |
| pm10 | rand_true (ORACLE) | 100 | all rounds | 0.16 | 0.327 [0.322, 0.331] | 0.16 | 0.312 [0.303, 0.320] | 0.20 | 0.299 [0.293, 0.305] |
| pm10 | rand_boot | 100 | all rounds | 0.00 | 0.249 [0.245, 0.253] | 0.00 | 0.258 [0.250, 0.266] | 0.00 | 0.207 [0.202, 0.212] |
| pm10 | rand_full | 100 | full-label rounds | 0.10 | 0.320 [0.304, 0.336] | 0.10 | 0.318 [0.288, 0.349] | 0.10 | 0.288 [0.269, 0.307] |
| pm10 | ctrl_softmax (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| pm10 | ctrl_eps (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| qsar | iw_true (ORACLE) | 100 | all rounds | 0.16 | 0.364 [0.359, 0.368] | 0.11 | 0.356 [0.348, 0.365] | 0.10 | 0.296 [0.287, 0.305] |
| qsar | iw_boot | 100 | all rounds | 0.05 | 0.316 [0.312, 0.320] | 0.05 | 0.335 [0.327, 0.344] | 0.10 | 0.240 [0.232, 0.249] |
| qsar | iw_full | 100 | full-label rounds | 0.10 | 0.342 [0.327, 0.358] | 0.10 | 0.367 [0.338, 0.397] | 0.10 | 0.301 [0.280, 0.322] |
| qsar | rand_true (ORACLE) | 100 | all rounds | 0.10 | 0.333 [0.329, 0.337] | 0.16 | 0.352 [0.344, 0.361] | 0.10 | 0.287 [0.281, 0.293] |
| qsar | rand_boot | 100 | all rounds | 0.05 | 0.277 [0.273, 0.281] | 0.05 | 0.285 [0.277, 0.293] | 0.00 | 0.225 [0.220, 0.231] |
| qsar | rand_full | 100 | full-label rounds | 0.10 | 0.348 [0.332, 0.363] | 0.16 | 0.371 [0.342, 0.402] | 0.10 | 0.320 [0.301, 0.340] |
| qsar | ctrl_softmax (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| qsar | ctrl_eps (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [1.000, 1.000] |
| yacht | iw_true (ORACLE) | 100 | all rounds | 0.11 | 0.351 [0.345, 0.357] | -0.05 | 0.311 [0.301, 0.323] | 0.20 | 0.274 [0.258, 0.291] |
| yacht | iw_boot | 100 | all rounds | 0.05 | 0.366 [0.360, 0.371] | -0.05 | 0.322 [0.311, 0.333] | 0.00 | 0.214 [0.196, 0.233] |
| yacht | iw_full | 100 | full-label rounds | 0.25 | 0.398 [0.377, 0.418] | 0.20 | 0.385 [0.347, 0.425] | 0.30 | 0.343 [0.294, 0.396] |
| yacht | rand_true (ORACLE) | 100 | all rounds | 0.10 | 0.352 [0.347, 0.358] | 0.16 | 0.328 [0.317, 0.339] | 0.10 | 0.269 [0.257, 0.281] |
| yacht | rand_boot | 100 | all rounds | 0.00 | 0.291 [0.285, 0.296] | 0.00 | 0.255 [0.245, 0.266] | 0.00 | 0.211 [0.201, 0.220] |
| yacht | rand_full | 100 | full-label rounds | 0.25 | 0.385 [0.365, 0.406] | 0.25 | 0.361 [0.323, 0.400] | 0.30 | 0.322 [0.285, 0.363] |
| yacht | ctrl_softmax (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [0.999, 1.000] | 1.00 | 1.000 [0.999, 1.000] |
| yacht | ctrl_eps (ORACLE) | 100 | all rounds | 1.00 | 1.000 [1.000, 1.000] | 1.00 | 1.000 [0.999, 1.000] | 1.00 | 1.000 [0.999, 1.000] |

## Equal labels: area under the test-RMSE curve

Every curve on the total-label axis (n_0 to n_0 + pool); 25% and full = the first 25% and all of the budget, the same label counts for every selector.

### Change in area vs Passive, mean over 13 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| iw_true (ORACLE) | -5.44% | -2.03% |
| iw_boot | -5.46% | -2.05% |
| iw_full | -5.36% | -2.03% |
| rand_true (ORACLE) | -4.98% | -1.86% |
| rand_boot | -4.42% | -1.65% |
| rand_full | -5.21% | -1.92% |
| ctrl_softmax (ORACLE) | -7.29% | -2.98% |
| ctrl_eps (ORACLE) | -6.90% | -3.00% |
| ss_true_test (ORACLE) | -7.23% | -3.14% |
| RandomArm (v2) | -6.16% | -2.33% |
| Fixed w=0.75 | -7.15% | -2.84% |
| best fixed weight | -8.66% | -3.27% |

### Paired counts per dataset, 95% CI over seeds: better / tie / worse (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| iw_true (ORACLE) | RandomArm (v2) | 3 / 7 / 3 | 3 / 8 / 2 |
| iw_true (ORACLE) | Fixed w=0.75 | 3 / 5 / 5 | 3 / 5 / 5 |
| iw_true (ORACLE) | best fixed weight | 1 / 4 / 8 | 2 / 5 / 6 |
| iw_true (ORACLE) | ss_true_test (ORACLE) | 1 / 5 / 7 | 1 / 1 / 11 |
| iw_boot | RandomArm (v2) | 4 / 6 / 3 | 4 / 6 / 3 |
| iw_boot | Fixed w=0.75 | 4 / 3 / 6 | 4 / 3 / 6 |
| iw_boot | best fixed weight | 1 / 4 / 8 | 2 / 5 / 6 |
| iw_boot | ss_true_test (ORACLE) | 1 / 3 / 9 | 1 / 2 / 10 |
| iw_full | RandomArm (v2) | 2 / 6 / 5 | 2 / 8 / 3 |
| iw_full | Fixed w=0.75 | 2 / 4 / 7 | 2 / 5 / 6 |
| iw_full | best fixed weight | 0 / 5 / 8 | 1 / 3 / 9 |
| iw_full | ss_true_test (ORACLE) | 0 / 5 / 8 | 0 / 3 / 10 |
| rand_true (ORACLE) | RandomArm (v2) | 2 / 7 / 4 | 2 / 7 / 4 |
| rand_true (ORACLE) | Fixed w=0.75 | 2 / 3 / 8 | 3 / 3 / 7 |
| rand_true (ORACLE) | best fixed weight | 0 / 3 / 10 | 1 / 3 / 9 |
| rand_true (ORACLE) | ss_true_test (ORACLE) | 0 / 2 / 11 | 0 / 1 / 12 |
| rand_boot | RandomArm (v2) | 1 / 5 / 7 | 0 / 8 / 5 |
| rand_boot | Fixed w=0.75 | 3 / 1 / 9 | 3 / 2 / 8 |
| rand_boot | best fixed weight | 0 / 1 / 12 | 1 / 2 / 10 |
| rand_boot | ss_true_test (ORACLE) | 0 / 1 / 12 | 0 / 1 / 12 |
| rand_full | RandomArm (v2) | 2 / 7 / 4 | 2 / 7 / 4 |
| rand_full | Fixed w=0.75 | 2 / 3 / 8 | 2 / 3 / 8 |
| rand_full | best fixed weight | 0 / 1 / 12 | 1 / 1 / 11 |
| rand_full | ss_true_test (ORACLE) | 0 / 3 / 10 | 0 / 1 / 12 |
| ctrl_softmax (ORACLE) | RandomArm (v2) | 6 / 5 / 2 | 7 / 5 / 1 |
| ctrl_softmax (ORACLE) | Fixed w=0.75 | 7 / 2 / 4 | 7 / 5 / 1 |
| ctrl_softmax (ORACLE) | best fixed weight | 4 / 4 / 5 | 6 / 4 / 3 |
| ctrl_softmax (ORACLE) | ss_true_test (ORACLE) | 2 / 9 / 2 | 2 / 9 / 2 |
| ctrl_eps (ORACLE) | RandomArm (v2) | 5 / 8 / 0 | 7 / 6 / 0 |
| ctrl_eps (ORACLE) | Fixed w=0.75 | 5 / 4 / 4 | 6 / 6 / 1 |
| ctrl_eps (ORACLE) | best fixed weight | 3 / 4 / 6 | 3 / 7 / 3 |
| ctrl_eps (ORACLE) | ss_true_test (ORACLE) | 0 / 13 / 0 | 0 / 13 / 0 |

### Per dataset vs Passive (% of reference area [95% CI])

| Dataset | iw_true (ORACLE), 25% | iw_true (ORACLE), full | iw_boot, 25% | iw_boot, full | iw_full, 25% | iw_full, full | rand_true (ORACLE), 25% | rand_true (ORACLE), full | rand_boot, 25% | rand_boot, full | rand_full, 25% | rand_full, full | ctrl_softmax (ORACLE), 25% | ctrl_softmax (ORACLE), full | ctrl_eps (ORACLE), 25% | ctrl_eps (ORACLE), full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| beer | -11.08% [-15.97%, -6.88%] better | -3.42% [-4.99%, -2.06%] better | -11.21% [-16.05%, -7.05%] better | -3.73% [-5.28%, -2.38%] better | -11.08% [-16.00%, -6.87%] better | -3.33% [-4.90%, -1.97%] better | -11.27% [-16.03%, -7.16%] better | -3.69% [-5.20%, -2.34%] better | -12.21% [-17.03%, -8.09%] better | -3.81% [-5.36%, -2.46%] better | -11.06% [-15.74%, -6.98%] better | -3.18% [-4.67%, -1.87%] better | -12.18% [-17.16%, -7.92%] better | -3.76% [-5.34%, -2.40%] better | -11.80% [-16.72%, -7.61%] better | -3.73% [-5.32%, -2.36%] better |
| bodyfat | -12.00% [-15.80%, -8.43%] better | -4.74% [-6.40%, -3.13%] better | -11.80% [-15.41%, -8.30%] better | -4.92% [-6.49%, -3.37%] better | -13.09% [-17.04%, -9.49%] better | -5.52% [-7.16%, -3.95%] better | -14.48% [-18.51%, -10.65%] better | -5.87% [-7.49%, -4.33%] better | -15.01% [-18.74%, -11.62%] better | -6.32% [-7.88%, -4.87%] better | -16.31% [-19.96%, -12.90%] better | -6.81% [-8.30%, -5.37%] better | -14.36% [-17.92%, -11.11%] better | -5.58% [-7.13%, -4.09%] better | -16.57% [-20.38%, -13.00%] better | -7.31% [-8.85%, -5.86%] better |
| concrete_cs | -3.19% [-8.30%, +1.69%] tie | -2.79% [-5.27%, -0.38%] better | -2.26% [-7.12%, +2.43%] tie | -2.44% [-4.95%, +0.06%] tie | -2.93% [-8.09%, +1.91%] tie | -2.77% [-5.33%, -0.38%] better | -2.55% [-7.38%, +2.09%] tie | -2.97% [-5.34%, -0.58%] better | -2.26% [-6.86%, +2.03%] tie | -2.54% [-4.73%, -0.35%] better | -2.39% [-6.94%, +1.91%] tie | -2.75% [-5.02%, -0.55%] better | -5.48% [-10.36%, -0.66%] better | -3.93% [-6.34%, -1.52%] better | -4.82% [-9.75%, -0.04%] better | -4.70% [-7.28%, -2.22%] better |
| concrete_flow | -6.17% [-10.93%, -1.40%] better | -2.77% [-4.97%, -0.57%] better | -5.03% [-9.16%, -0.99%] better | -2.35% [-4.47%, -0.29%] better | -6.72% [-11.36%, -2.26%] better | -3.35% [-5.49%, -1.26%] better | -10.12% [-14.09%, -6.11%] better | -4.37% [-6.37%, -2.34%] better | -5.42% [-9.35%, -1.46%] better | -2.63% [-4.73%, -0.47%] better | -8.32% [-12.68%, -4.07%] better | -3.79% [-5.93%, -1.68%] better | -6.57% [-11.05%, -2.17%] better | -4.37% [-6.51%, -2.21%] better | -11.38% [-15.78%, -7.15%] better | -5.68% [-7.87%, -3.55%] better |
| concrete_slump | -3.83% [-8.63%, +1.05%] tie | -2.25% [-4.55%, +0.02%] tie | -3.03% [-7.81%, +1.64%] tie | -1.82% [-4.14%, +0.41%] tie | -5.23% [-9.99%, -0.61%] better | -2.61% [-4.93%, -0.27%] better | -6.98% [-11.88%, -2.02%] better | -3.13% [-5.55%, -0.76%] better | -3.05% [-7.63%, +1.59%] tie | -1.58% [-3.79%, +0.65%] tie | -5.49% [-9.84%, -1.33%] better | -3.04% [-5.34%, -0.80%] better | -7.31% [-11.96%, -2.66%] better | -4.24% [-6.49%, -1.97%] better | -7.09% [-11.86%, -2.41%] better | -4.63% [-6.87%, -2.42%] better |
| dgp_three_regime | -0.08% [-0.38%, +0.22%] tie | +0.04% [-0.08%, +0.16%] tie | +0.10% [-0.28%, +0.52%] tie | +0.02% [-0.09%, +0.13%] tie | -0.28% [-0.55%, -0.01%] better | -0.03% [-0.13%, +0.07%] tie | +0.45% [+0.09%, +0.84%] worse | +0.20% [+0.02%, +0.39%] worse | +1.12% [+0.64%, +1.64%] worse | +0.32% [+0.19%, +0.47%] worse | +0.42% [+0.10%, +0.76%] worse | +0.15% [+0.03%, +0.27%] worse | -0.89% [-1.15%, -0.64%] better | -0.33% [-0.44%, -0.22%] better | -0.98% [-1.26%, -0.71%] better | -0.38% [-0.51%, -0.25%] better |
| dgp_two_regime | -0.15% [-0.61%, +0.25%] tie | -0.03% [-0.22%, +0.13%] tie | -0.25% [-0.68%, +0.13%] tie | -0.09% [-0.23%, +0.05%] tie | -0.18% [-0.58%, +0.17%] tie | -0.05% [-0.18%, +0.08%] tie | +0.14% [-0.36%, +0.62%] tie | +0.01% [-0.15%, +0.17%] tie | +0.12% [-0.39%, +0.58%] tie | +0.10% [-0.08%, +0.27%] tie | +0.07% [-0.38%, +0.53%] tie | +0.00% [-0.16%, +0.16%] tie | -0.63% [-1.08%, -0.26%] better | -0.29% [-0.47%, -0.14%] better | -0.86% [-1.30%, -0.49%] better | -0.42% [-0.58%, -0.28%] better |
| housing | -6.84% [-11.05%, -2.85%] better | -1.74% [-3.36%, -0.15%] better | -8.89% [-12.90%, -5.17%] better | -2.18% [-3.74%, -0.69%] better | -7.79% [-11.87%, -3.90%] better | -1.57% [-3.24%, +0.01%] tie | -2.62% [-6.97%, +1.58%] tie | +0.08% [-1.68%, +1.82%] tie | -5.02% [-9.30%, -0.84%] better | -0.71% [-2.39%, +1.01%] tie | -5.37% [-9.51%, -1.42%] better | -0.61% [-2.28%, +1.04%] tie | -10.65% [-14.70%, -6.85%] better | -3.49% [-5.09%, -1.92%] better | -8.89% [-13.03%, -4.94%] better | -2.15% [-3.80%, -0.50%] better |
| mpg | -5.22% [-7.52%, -3.06%] better | -2.03% [-2.96%, -1.10%] better | -5.35% [-7.53%, -3.32%] better | -2.12% [-3.00%, -1.28%] better | -5.12% [-7.41%, -2.91%] better | -2.28% [-3.17%, -1.42%] better | -5.84% [-8.27%, -3.50%] better | -2.18% [-3.16%, -1.26%] better | -5.81% [-8.15%, -3.57%] better | -2.27% [-3.20%, -1.39%] better | -5.32% [-7.66%, -3.10%] better | -2.16% [-3.10%, -1.26%] better | -7.89% [-10.20%, -5.70%] better | -3.23% [-4.16%, -2.35%] better | -8.19% [-10.47%, -6.03%] better | -3.48% [-4.40%, -2.61%] better |
| no2 | -2.24% [-3.80%, -0.68%] better | -0.41% [-1.05%, +0.23%] tie | -2.24% [-3.80%, -0.71%] better | -0.36% [-0.98%, +0.25%] tie | -2.85% [-4.36%, -1.36%] better | -0.73% [-1.33%, -0.15%] better | -2.05% [-3.53%, -0.54%] better | -0.32% [-0.89%, +0.25%] tie | -1.94% [-3.37%, -0.52%] better | -0.33% [-0.90%, +0.22%] tie | -1.77% [-3.32%, -0.22%] better | -0.21% [-0.85%, +0.43%] tie | -4.53% [-6.03%, -3.04%] better | -1.42% [-2.02%, -0.86%] better | -2.83% [-4.26%, -1.40%] better | -0.85% [-1.44%, -0.28%] better |
| pm10 | -3.69% [-5.16%, -2.22%] better | -1.00% [-1.54%, -0.47%] better | -3.85% [-5.41%, -2.31%] better | -0.85% [-1.48%, -0.22%] better | -3.90% [-5.67%, -2.11%] better | -0.85% [-1.53%, -0.17%] better | -4.74% [-6.44%, -3.05%] better | -1.21% [-1.87%, -0.57%] better | -4.07% [-5.80%, -2.33%] better | -0.98% [-1.66%, -0.30%] better | -4.18% [-5.85%, -2.51%] better | -0.87% [-1.56%, -0.20%] better | -5.86% [-7.42%, -4.30%] better | -1.77% [-2.35%, -1.20%] better | -6.17% [-7.74%, -4.58%] better | -1.86% [-2.50%, -1.21%] better |
| qsar | -7.23% [-9.53%, -5.01%] better | -2.16% [-3.01%, -1.32%] better | -6.85% [-9.17%, -4.59%] better | -2.11% [-2.95%, -1.28%] better | -6.14% [-8.63%, -3.76%] better | -1.90% [-2.79%, -1.03%] better | -6.67% [-9.07%, -4.39%] better | -1.97% [-2.84%, -1.12%] better | -6.47% [-8.90%, -4.21%] better | -2.00% [-2.87%, -1.15%] better | -6.99% [-9.39%, -4.74%] better | -2.06% [-2.90%, -1.24%] better | -8.83% [-11.13%, -6.68%] better | -2.86% [-3.68%, -2.04%] better | -8.13% [-10.36%, -6.07%] better | -2.80% [-3.63%, -2.02%] better |
| yacht | -9.05% [-14.11%, -4.35%] better | -3.06% [-4.74%, -1.47%] better | -10.29% [-15.25%, -5.71%] better | -3.65% [-5.34%, -2.04%] better | -4.39% [-9.31%, +0.28%] tie | -1.34% [-3.03%, +0.31%] tie | +2.02% [-3.14%, +7.00%] tie | +1.18% [-0.59%, +2.93%] tie | +2.54% [-2.26%, +7.22%] tie | +1.26% [-0.46%, +2.97%] tie | -0.99% [-6.11%, +3.77%] tie | +0.31% [-1.46%, +2.00%] tie | -9.57% [-14.47%, -4.99%] better | -3.47% [-5.08%, -1.93%] better | -1.93% [-7.05%, +2.76%] tie | -1.05% [-2.82%, +0.66%] tie |

### Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | iw_true (ORACLE), 25% | iw_true (ORACLE), full | iw_boot, 25% | iw_boot, full | iw_full, 25% | iw_full, full | rand_true (ORACLE), 25% | rand_true (ORACLE), full | rand_boot, 25% | rand_boot, full | rand_full, 25% | rand_full, full | ctrl_softmax (ORACLE), 25% | ctrl_softmax (ORACLE), full | ctrl_eps (ORACLE), 25% | ctrl_eps (ORACLE), full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| beer | +0.39% [-0.97%, +1.83%] tie | +0.10% [-0.43%, +0.64%] tie | +0.24% [-1.14%, +1.69%] tie | -0.22% [-0.70%, +0.28%] tie | +0.39% [-1.19%, +1.96%] tie | +0.19% [-0.38%, +0.77%] tie | +0.17% [-1.02%, +1.35%] tie | -0.17% [-0.63%, +0.26%] tie | -0.89% [-2.19%, +0.38%] tie | -0.30% [-0.81%, +0.21%] tie | +0.41% [-0.98%, +1.79%] tie | +0.34% [-0.13%, +0.81%] tie | -0.85% [-2.03%, +0.27%] tie | -0.25% [-0.67%, +0.17%] tie | -0.43% [-1.51%, +0.66%] tie | -0.22% [-0.69%, +0.27%] tie |
| bodyfat | +7.09% [+4.54%, +9.84%] worse | +2.77% [+1.63%, +3.97%] worse | +7.34% [+4.88%, +9.76%] worse | +2.58% [+1.69%, +3.46%] worse | +5.77% [+3.75%, +7.89%] worse | +1.92% [+1.16%, +2.70%] worse | +4.07% [+1.72%, +6.79%] worse | +1.56% [+0.63%, +2.61%] worse | +3.43% [+1.39%, +5.48%] worse | +1.07% [+0.29%, +1.85%] worse | +1.84% [+0.09%, +3.65%] worse | +0.54% [-0.22%, +1.32%] tie | +4.22% [+2.04%, +6.44%] worse | +1.86% [+1.01%, +2.73%] worse | +1.53% [-0.44%, +3.66%] tie | -0.00% [-0.73%, +0.76%] tie |
| concrete_cs | +0.34% [-3.60%, +4.35%] tie | +0.57% [-1.36%, +2.56%] tie | +1.30% [-2.53%, +5.14%] tie | +0.92% [-0.97%, +2.87%] tie | +0.61% [-2.89%, +4.12%] tie | +0.58% [-1.02%, +2.17%] tie | +1.00% [-2.39%, +4.35%] tie | +0.38% [-1.20%, +1.93%] tie | +1.30% [-2.08%, +4.68%] tie | +0.83% [-0.70%, +2.37%] tie | +1.17% [-1.76%, +4.07%] tie | +0.61% [-0.76%, +1.98%] tie | -2.03% [-5.63%, +1.62%] tie | -0.61% [-2.23%, +1.03%] tie | -1.35% [-4.13%, +1.46%] tie | -1.41% [-2.80%, -0.05%] better |
| concrete_flow | +4.59% [+0.40%, +8.95%] worse | +1.59% [-0.18%, +3.39%] tie | +5.87% [+2.26%, +9.31%] worse | +2.03% [+0.56%, +3.49%] worse | +3.98% [+0.60%, +7.35%] worse | +0.99% [-0.51%, +2.44%] tie | +0.19% [-3.12%, +3.43%] tie | -0.08% [-1.57%, +1.41%] tie | +5.43% [+2.10%, +8.77%] worse | +1.74% [+0.15%, +3.33%] worse | +2.20% [-1.23%, +5.61%] tie | +0.53% [-0.91%, +2.01%] tie | +4.15% [+0.29%, +8.18%] worse | -0.08% [-1.87%, +1.75%] tie | -1.22% [-4.90%, +2.36%] tie | -1.45% [-3.00%, +0.09%] tie |
| concrete_slump | +2.83% [-1.66%, +7.50%] tie | +1.25% [-0.75%, +3.23%] tie | +3.68% [-0.81%, +8.32%] tie | +1.69% [-0.12%, +3.49%] tie | +1.34% [-3.08%, +5.75%] tie | +0.87% [-1.03%, +2.76%] tie | -0.53% [-4.47%, +3.41%] tie | +0.33% [-1.23%, +1.91%] tie | +3.66% [-0.02%, +7.43%] tie | +1.94% [+0.48%, +3.43%] worse | +1.06% [-2.44%, +4.57%] tie | +0.43% [-0.98%, +1.81%] tie | -0.89% [-5.02%, +3.34%] tie | -0.82% [-2.57%, +1.02%] tie | -0.66% [-4.40%, +3.07%] tie | -1.22% [-2.69%, +0.24%] tie |
| dgp_three_regime | -1.78% [-2.26%, -1.31%] better | -0.44% [-0.57%, -0.31%] better | -1.60% [-2.14%, -1.07%] better | -0.46% [-0.61%, -0.31%] better | -1.97% [-2.44%, -1.54%] better | -0.51% [-0.63%, -0.39%] better | -1.26% [-1.76%, -0.75%] better | -0.28% [-0.47%, -0.07%] better | -0.60% [-1.23%, +0.04%] tie | -0.15% [-0.33%, +0.02%] tie | -1.29% [-1.74%, -0.86%] better | -0.33% [-0.45%, -0.20%] better | -2.58% [-3.05%, -2.14%] better | -0.80% [-0.94%, -0.67%] better | -2.67% [-3.13%, -2.23%] better | -0.85% [-0.99%, -0.71%] better |
| dgp_two_regime | -0.78% [-1.19%, -0.39%] better | -0.27% [-0.40%, -0.15%] better | -0.88% [-1.30%, -0.49%] better | -0.33% [-0.46%, -0.19%] better | -0.81% [-1.20%, -0.44%] better | -0.28% [-0.41%, -0.16%] better | -0.49% [-0.94%, -0.04%] better | -0.22% [-0.36%, -0.08%] better | -0.51% [-0.96%, -0.08%] better | -0.14% [-0.29%, +0.01%] tie | -0.56% [-0.97%, -0.16%] better | -0.24% [-0.38%, -0.10%] better | -1.26% [-1.70%, -0.86%] better | -0.53% [-0.67%, -0.40%] better | -1.49% [-1.90%, -1.11%] better | -0.65% [-0.79%, -0.52%] better |
| housing | -0.13% [-2.53%, +2.23%] tie | -0.63% [-1.63%, +0.29%] tie | -2.32% [-4.47%, -0.16%] better | -1.08% [-1.95%, -0.23%] better | -1.14% [-2.84%, +0.65%] tie | -0.46% [-1.07%, +0.19%] tie | +4.40% [+2.12%, +6.64%] worse | +1.21% [+0.40%, +2.00%] worse | +1.83% [-0.25%, +4.03%] tie | +0.41% [-0.34%, +1.20%] tie | +1.46% [-0.29%, +3.23%] tie | +0.52% [-0.11%, +1.14%] tie | -4.20% [-5.82%, -2.59%] better | -2.40% [-3.09%, -1.72%] better | -2.32% [-3.82%, -0.85%] better | -1.04% [-1.64%, -0.49%] better |
| mpg | +2.21% [+0.64%, +3.79%] worse | +0.78% [+0.19%, +1.39%] worse | +2.07% [+0.73%, +3.45%] worse | +0.69% [+0.21%, +1.17%] worse | +2.32% [+1.07%, +3.56%] worse | +0.53% [+0.13%, +0.93%] worse | +1.55% [+0.33%, +2.77%] worse | +0.62% [+0.16%, +1.09%] worse | +1.57% [+0.38%, +2.77%] worse | +0.54% [+0.08%, +0.98%] worse | +2.10% [+0.92%, +3.26%] worse | +0.65% [+0.23%, +1.07%] worse | -0.67% [-2.08%, +0.74%] tie | -0.45% [-0.99%, +0.09%] tie | -0.98% [-2.05%, +0.10%] tie | -0.71% [-1.12%, -0.29%] better |
| no2 | +0.77% [-0.48%, +2.02%] tie | +0.22% [-0.26%, +0.69%] tie | +0.77% [-0.42%, +1.93%] tie | +0.27% [-0.15%, +0.70%] tie | +0.14% [-1.12%, +1.40%] tie | -0.10% [-0.57%, +0.35%] tie | +0.97% [-0.05%, +2.01%] tie | +0.31% [-0.07%, +0.68%] tie | +1.08% [+0.02%, +2.14%] worse | +0.30% [-0.10%, +0.70%] tie | +1.25% [+0.17%, +2.31%] worse | +0.42% [+0.03%, +0.81%] worse | -1.59% [-2.79%, -0.40%] better | -0.80% [-1.26%, -0.35%] better | +0.17% [-0.82%, +1.17%] tie | -0.22% [-0.59%, +0.15%] tie |
| pm10 | +1.39% [-0.03%, +2.80%] tie | +0.29% [-0.25%, +0.81%] tie | +1.22% [-0.07%, +2.56%] tie | +0.44% [-0.00%, +0.88%] tie | +1.17% [+0.13%, +2.22%] worse | +0.44% [+0.09%, +0.79%] worse | +0.28% [-0.54%, +1.12%] tie | +0.07% [-0.23%, +0.36%] tie | +0.99% [+0.08%, +1.91%] worse | +0.31% [-0.02%, +0.64%] tie | +0.88% [-0.12%, +1.85%] tie | +0.42% [+0.08%, +0.77%] worse | -0.89% [-1.97%, +0.16%] tie | -0.49% [-0.91%, -0.10%] better | -1.22% [-2.08%, -0.33%] better | -0.58% [-0.94%, -0.21%] better |
| qsar | +0.06% [-1.09%, +1.21%] tie | +0.02% [-0.40%, +0.46%] tie | +0.47% [-0.74%, +1.74%] tie | +0.08% [-0.36%, +0.54%] tie | +1.23% [+0.10%, +2.44%] worse | +0.29% [-0.09%, +0.70%] tie | +0.66% [-0.10%, +1.44%] tie | +0.22% [-0.10%, +0.55%] tie | +0.87% [+0.07%, +1.75%] worse | +0.19% [-0.12%, +0.53%] tie | +0.31% [-0.51%, +1.14%] tie | +0.13% [-0.18%, +0.45%] tie | -1.68% [-2.73%, -0.63%] better | -0.68% [-1.09%, -0.28%] better | -0.91% [-1.76%, -0.07%] better | -0.63% [-0.97%, -0.29%] better |
| yacht | -5.67% [-8.13%, -3.14%] better | -2.05% [-2.89%, -1.23%] better | -6.95% [-9.55%, -4.43%] better | -2.65% [-3.54%, -1.78%] better | -0.83% [-2.88%, +1.21%] tie | -0.31% [-1.08%, +0.47%] tie | +5.82% [+3.37%, +8.34%] worse | +2.23% [+1.32%, +3.16%] worse | +6.35% [+3.74%, +8.94%] worse | +2.32% [+1.32%, +3.32%] worse | +2.69% [+0.66%, +4.72%] worse | +1.35% [+0.64%, +2.08%] worse | -6.20% [-9.00%, -3.16%] better | -2.47% [-3.43%, -1.50%] better | +1.71% [-0.11%, +3.43%] tie | -0.02% [-0.68%, +0.63%] tie |

### Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | iw_true (ORACLE), 25% | iw_true (ORACLE), full | iw_boot, 25% | iw_boot, full | iw_full, 25% | iw_full, full | rand_true (ORACLE), 25% | rand_true (ORACLE), full | rand_boot, 25% | rand_boot, full | rand_full, 25% | rand_full, full | ctrl_softmax (ORACLE), 25% | ctrl_softmax (ORACLE), full | ctrl_eps (ORACLE), 25% | ctrl_eps (ORACLE), full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| beer | -0.77% [-2.19%, +0.74%] tie | -0.33% [-0.85%, +0.24%] tie | -0.92% [-2.31%, +0.56%] tie | -0.65% [-1.19%, -0.09%] better | -0.77% [-2.09%, +0.55%] tie | -0.24% [-0.72%, +0.24%] tie | -0.98% [-2.12%, +0.11%] tie | -0.60% [-1.05%, -0.18%] better | -2.03% [-3.44%, -0.67%] better | -0.73% [-1.26%, -0.21%] better | -0.75% [-2.01%, +0.51%] tie | -0.09% [-0.55%, +0.37%] tie | -1.99% [-3.24%, -0.77%] better | -0.68% [-1.16%, -0.20%] better | -1.57% [-2.73%, -0.44%] better | -0.65% [-1.14%, -0.16%] better |
| bodyfat | +8.77% [+6.21%, +11.50%] worse | +3.63% [+2.58%, +4.78%] worse | +9.02% [+6.02%, +11.86%] worse | +3.44% [+2.38%, +4.47%] worse | +7.42% [+4.88%, +10.04%] worse | +2.78% [+1.86%, +3.67%] worse | +5.70% [+3.44%, +8.09%] worse | +2.40% [+1.53%, +3.29%] worse | +5.05% [+3.03%, +7.08%] worse | +1.91% [+1.08%, +2.76%] worse | +3.43% [+1.70%, +5.25%] worse | +1.38% [+0.68%, +2.13%] worse | +5.85% [+3.81%, +7.87%] worse | +2.72% [+1.94%, +3.52%] worse | +3.11% [+1.45%, +4.88%] worse | +0.83% [+0.19%, +1.48%] worse |
| concrete_cs | +3.61% [-0.04%, +7.37%] tie | +2.25% [+0.51%, +4.11%] worse | +4.61% [+1.04%, +8.21%] worse | +2.61% [+0.97%, +4.30%] worse | +3.89% [+0.71%, +7.11%] worse | +2.27% [+0.86%, +3.71%] worse | +4.30% [+0.79%, +7.75%] worse | +2.06% [+0.54%, +3.52%] worse | +4.61% [+1.53%, +7.71%] worse | +2.52% [+1.20%, +3.80%] worse | +4.47% [+1.74%, +7.18%] worse | +2.29% [+1.08%, +3.48%] worse | +1.16% [-2.53%, +4.88%] tie | +1.05% [-0.55%, +2.67%] tie | +1.87% [-0.96%, +4.73%] tie | +0.24% [-0.98%, +1.46%] tie |
| concrete_flow | +8.18% [+4.14%, +12.39%] worse | +3.27% [+1.58%, +4.99%] worse | +9.51% [+5.85%, +13.12%] worse | +3.72% [+2.12%, +5.28%] worse | +7.55% [+4.68%, +10.40%] worse | +2.66% [+1.44%, +3.89%] worse | +3.63% [+0.97%, +6.40%] worse | +1.57% [+0.45%, +2.71%] worse | +9.05% [+5.84%, +12.32%] worse | +3.42% [+2.03%, +4.82%] worse | +5.71% [+2.89%, +8.66%] worse | +2.19% [+1.09%, +3.32%] worse | +7.73% [+3.93%, +11.72%] worse | +1.57% [-0.06%, +3.21%] tie | +2.18% [-0.73%, +5.14%] tie | +0.18% [-0.94%, +1.31%] tie |
| concrete_slump | +8.11% [+4.12%, +12.17%] worse | +3.35% [+1.76%, +4.98%] worse | +9.01% [+4.84%, +13.26%] worse | +3.80% [+2.12%, +5.47%] worse | +6.54% [+2.94%, +10.29%] worse | +2.97% [+1.58%, +4.38%] worse | +4.57% [+0.70%, +8.61%] worse | +2.42% [+0.93%, +3.89%] worse | +8.98% [+5.32%, +12.73%] worse | +4.05% [+2.70%, +5.46%] worse | +6.25% [+2.97%, +9.53%] worse | +2.51% [+1.17%, +3.85%] worse | +4.20% [+0.61%, +7.84%] worse | +1.24% [-0.28%, +2.76%] tie | +4.44% [+1.37%, +7.77%] worse | +0.83% [-0.21%, +1.96%] tie |
| dgp_three_regime | -2.39% [-2.92%, -1.87%] better | -0.59% [-0.74%, -0.45%] better | -2.21% [-2.81%, -1.59%] better | -0.61% [-0.77%, -0.44%] better | -2.58% [-3.08%, -2.09%] better | -0.66% [-0.79%, -0.53%] better | -1.87% [-2.46%, -1.26%] better | -0.43% [-0.65%, -0.21%] better | -1.21% [-1.85%, -0.56%] better | -0.31% [-0.48%, -0.13%] better | -1.89% [-2.41%, -1.40%] better | -0.48% [-0.62%, -0.35%] better | -3.18% [-3.69%, -2.69%] better | -0.96% [-1.10%, -0.82%] better | -3.27% [-3.80%, -2.77%] better | -1.00% [-1.15%, -0.86%] better |
| dgp_two_regime | -1.19% [-1.58%, -0.78%] better | -0.43% [-0.56%, -0.30%] better | -1.29% [-1.67%, -0.90%] better | -0.49% [-0.61%, -0.36%] better | -1.22% [-1.62%, -0.81%] better | -0.44% [-0.57%, -0.31%] better | -0.90% [-1.40%, -0.38%] better | -0.38% [-0.54%, -0.22%] better | -0.92% [-1.35%, -0.49%] better | -0.30% [-0.44%, -0.15%] better | -0.97% [-1.42%, -0.51%] better | -0.40% [-0.54%, -0.25%] better | -1.66% [-2.08%, -1.26%] better | -0.69% [-0.83%, -0.56%] better | -1.89% [-2.28%, -1.51%] better | -0.81% [-0.95%, -0.67%] better |
| housing | +0.17% [-1.86%, +2.18%] tie | -0.22% [-1.02%, +0.56%] tie | -2.03% [-3.78%, -0.24%] better | -0.67% [-1.37%, +0.03%] tie | -0.85% [-2.58%, +0.92%] tie | -0.04% [-0.67%, +0.59%] tie | +4.71% [+2.46%, +6.85%] worse | +1.63% [+0.85%, +2.36%] worse | +2.13% [+0.16%, +4.22%] worse | +0.83% [+0.19%, +1.50%] worse | +1.75% [+0.14%, +3.27%] worse | +0.93% [+0.35%, +1.47%] worse | -3.92% [-5.48%, -2.38%] better | -1.99% [-2.64%, -1.37%] better | -2.04% [-3.68%, -0.44%] better | -0.63% [-1.20%, -0.05%] better |
| mpg | +4.85% [+3.30%, +6.44%] worse | +1.69% [+1.08%, +2.32%] worse | +4.70% [+3.31%, +6.18%] worse | +1.59% [+1.07%, +2.13%] worse | +4.96% [+3.67%, +6.26%] worse | +1.43% [+1.02%, +1.84%] worse | +4.17% [+2.92%, +5.44%] worse | +1.53% [+1.08%, +1.97%] worse | +4.19% [+2.97%, +5.42%] worse | +1.44% [+0.97%, +1.91%] worse | +4.73% [+3.65%, +5.83%] worse | +1.56% [+1.15%, +1.97%] worse | +1.90% [+0.52%, +3.26%] worse | +0.45% [-0.13%, +1.01%] tie | +1.57% [+0.42%, +2.79%] worse | +0.19% [-0.24%, +0.63%] tie |
| no2 | +0.46% [-0.73%, +1.69%] tie | +0.16% [-0.32%, +0.63%] tie | +0.46% [-0.71%, +1.60%] tie | +0.21% [-0.21%, +0.63%] tie | -0.17% [-1.41%, +1.06%] tie | -0.16% [-0.61%, +0.28%] tie | +0.66% [-0.54%, +1.81%] tie | +0.25% [-0.15%, +0.63%] tie | +0.77% [-0.36%, +1.87%] tie | +0.24% [-0.15%, +0.62%] tie | +0.94% [-0.10%, +2.00%] tie | +0.36% [-0.03%, +0.76%] tie | -1.89% [-3.14%, -0.65%] better | -0.86% [-1.33%, -0.39%] better | -0.14% [-1.13%, +0.84%] tie | -0.29% [-0.64%, +0.07%] tie |
| pm10 | +1.71% [+0.45%, +2.95%] worse | +0.41% [-0.10%, +0.91%] tie | +1.55% [+0.28%, +2.82%] worse | +0.56% [+0.09%, +1.05%] worse | +1.49% [+0.40%, +2.58%] worse | +0.56% [+0.19%, +0.94%] worse | +0.61% [-0.22%, +1.45%] tie | +0.19% [-0.14%, +0.52%] tie | +1.32% [+0.38%, +2.29%] worse | +0.44% [+0.08%, +0.80%] worse | +1.20% [+0.26%, +2.14%] worse | +0.55% [+0.19%, +0.91%] worse | -0.57% [-1.69%, +0.51%] tie | -0.37% [-0.78%, +0.04%] tie | -0.90% [-1.74%, -0.05%] better | -0.46% [-0.81%, -0.11%] better |
| qsar | +0.49% [-0.67%, +1.67%] tie | -0.04% [-0.47%, +0.38%] tie | +0.90% [-0.40%, +2.25%] tie | +0.01% [-0.45%, +0.48%] tie | +1.67% [+0.55%, +2.84%] worse | +0.23% [-0.17%, +0.64%] tie | +1.10% [+0.07%, +2.05%] worse | +0.16% [-0.23%, +0.53%] tie | +1.31% [+0.28%, +2.31%] worse | +0.13% [-0.28%, +0.53%] tie | +0.75% [-0.18%, +1.64%] tie | +0.07% [-0.29%, +0.41%] tie | -1.25% [-2.43%, -0.11%] better | -0.75% [-1.22%, -0.30%] better | -0.48% [-1.49%, +0.44%] tie | -0.70% [-1.09%, -0.32%] better |
| yacht | -5.51% [-7.77%, -3.24%] better | -1.83% [-2.59%, -1.06%] better | -6.79% [-9.10%, -4.54%] better | -2.42% [-3.20%, -1.67%] better | -0.66% [-2.70%, +1.34%] tie | -0.08% [-0.85%, +0.70%] tie | +6.00% [+3.65%, +8.39%] worse | +2.47% [+1.58%, +3.36%] worse | +6.54% [+3.95%, +9.03%] worse | +2.55% [+1.58%, +3.50%] worse | +2.87% [+0.99%, +4.86%] worse | +1.59% [+0.89%, +2.30%] worse | -6.04% [-8.69%, -3.08%] better | -2.24% [-3.12%, -1.26%] better | +1.89% [+0.20%, +3.54%] worse | +0.21% [-0.43%, +0.84%] tie |

### Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | iw_true (ORACLE), 25% | iw_true (ORACLE), full | iw_boot, 25% | iw_boot, full | iw_full, 25% | iw_full, full | rand_true (ORACLE), 25% | rand_true (ORACLE), full | rand_boot, 25% | rand_boot, full | rand_full, 25% | rand_full, full | ctrl_softmax (ORACLE), 25% | ctrl_softmax (ORACLE), full | ctrl_eps (ORACLE), 25% | ctrl_eps (ORACLE), full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| beer | w=0.25 | w=0.25 | +1.31% [-0.11%, +2.88%] tie | +0.55% [+0.04%, +1.10%] worse | +1.16% [-0.29%, +2.70%] tie | +0.23% [-0.26%, +0.74%] tie | +1.31% [-0.24%, +2.84%] tie | +0.64% [+0.12%, +1.16%] worse | +1.10% [-0.10%, +2.27%] tie | +0.28% [-0.14%, +0.69%] tie | +0.03% [-1.30%, +1.36%] tie | +0.15% [-0.32%, +0.63%] tie | +1.33% [+0.00%, +2.72%] worse | +0.80% [+0.34%, +1.27%] worse | +0.06% [-1.12%, +1.22%] tie | +0.20% [-0.25%, +0.65%] tie | +0.49% [-0.63%, +1.61%] tie | +0.23% [-0.21%, +0.70%] tie |
| bodyfat | w=0.75 | w=0.75 | +8.77% [+6.21%, +11.50%] worse | +3.63% [+2.58%, +4.78%] worse | +9.02% [+6.02%, +11.86%] worse | +3.44% [+2.38%, +4.47%] worse | +7.42% [+4.88%, +10.04%] worse | +2.78% [+1.86%, +3.67%] worse | +5.70% [+3.44%, +8.09%] worse | +2.40% [+1.53%, +3.29%] worse | +5.05% [+3.03%, +7.08%] worse | +1.91% [+1.08%, +2.76%] worse | +3.43% [+1.70%, +5.25%] worse | +1.38% [+0.68%, +2.13%] worse | +5.85% [+3.81%, +7.87%] worse | +2.72% [+1.94%, +3.52%] worse | +3.11% [+1.45%, +4.88%] worse | +0.83% [+0.19%, +1.48%] worse |
| concrete_cs | w=1.00 | w=1.00 | +7.58% [+3.90%, +11.56%] worse | +4.13% [+2.37%, +6.03%] worse | +8.61% [+4.98%, +12.39%] worse | +4.50% [+2.85%, +6.22%] worse | +7.87% [+4.25%, +11.59%] worse | +4.15% [+2.57%, +5.76%] worse | +8.29% [+4.87%, +11.82%] worse | +3.94% [+2.51%, +5.42%] worse | +8.61% [+5.54%, +11.83%] worse | +4.40% [+3.03%, +5.80%] worse | +8.47% [+5.40%, +11.70%] worse | +4.17% [+2.80%, +5.56%] worse | +5.04% [+1.24%, +8.97%] worse | +2.91% [+1.17%, +4.67%] worse | +5.77% [+2.81%, +8.78%] worse | +2.09% [+0.82%, +3.38%] worse |
| concrete_flow | w=1.00 | w=1.00 | +12.64% [+8.39%, +17.00%] worse | +4.28% [+2.50%, +6.06%] worse | +14.01% [+10.44%, +17.72%] worse | +4.73% [+3.08%, +6.34%] worse | +11.97% [+8.65%, +15.37%] worse | +3.66% [+2.17%, +5.13%] worse | +7.89% [+4.89%, +11.00%] worse | +2.56% [+1.33%, +3.83%] worse | +13.54% [+10.10%, +17.04%] worse | +4.43% [+2.96%, +5.91%] worse | +10.06% [+6.92%, +13.20%] worse | +3.19% [+1.95%, +4.42%] worse | +12.16% [+8.00%, +16.55%] worse | +2.56% [+0.70%, +4.43%] worse | +6.38% [+3.40%, +9.52%] worse | +1.16% [-0.10%, +2.43%] tie |
| concrete_slump | w=1.00 | w=1.00 | +11.44% [+7.36%, +15.57%] worse | +3.53% [+1.92%, +5.17%] worse | +12.37% [+8.18%, +16.68%] worse | +3.98% [+2.23%, +5.68%] worse | +9.83% [+6.25%, +13.48%] worse | +3.15% [+1.75%, +4.60%] worse | +7.80% [+4.06%, +11.59%] worse | +2.60% [+1.10%, +4.07%] worse | +12.34% [+8.90%, +15.90%] worse | +4.24% [+2.78%, +5.70%] worse | +9.52% [+6.32%, +12.84%] worse | +2.70% [+1.24%, +4.13%] worse | +7.41% [+3.65%, +11.24%] worse | +1.42% [-0.18%, +3.01%] tie | +7.66% [+4.36%, +11.17%] worse | +1.01% [-0.37%, +2.39%] tie |
| dgp_three_regime | w=1.00 | w=0.75 | -0.08% [-0.41%, +0.28%] tie | -0.59% [-0.74%, -0.45%] better | +0.11% [-0.41%, +0.65%] tie | -0.61% [-0.77%, -0.44%] better | -0.27% [-0.62%, +0.08%] tie | -0.66% [-0.79%, -0.53%] better | +0.46% [-0.03%, +0.98%] tie | -0.43% [-0.65%, -0.21%] better | +1.13% [+0.55%, +1.73%] worse | -0.31% [-0.48%, -0.13%] better | +0.43% [+0.06%, +0.80%] worse | -0.48% [-0.62%, -0.35%] better | -0.89% [-1.20%, -0.59%] better | -0.96% [-1.10%, -0.82%] better | -0.98% [-1.28%, -0.68%] better | -1.00% [-1.15%, -0.86%] better |
| dgp_two_regime | w=1.00 | w=1.00 | +0.52% [+0.28%, +0.76%] worse | +0.12% [-0.00%, +0.24%] tie | +0.42% [+0.22%, +0.63%] worse | +0.07% [-0.04%, +0.18%] tie | +0.49% [+0.32%, +0.67%] worse | +0.11% [+0.03%, +0.19%] worse | +0.81% [+0.44%, +1.23%] worse | +0.17% [+0.04%, +0.31%] worse | +0.79% [+0.51%, +1.09%] worse | +0.26% [+0.13%, +0.39%] worse | +0.75% [+0.49%, +1.04%] worse | +0.16% [+0.04%, +0.27%] worse | +0.03% [-0.15%, +0.21%] tie | -0.14% [-0.26%, -0.02%] better | -0.20% [-0.37%, -0.01%] better | -0.26% [-0.37%, -0.16%] better |
| housing | w=0.25 | w=0.25 | +1.87% [-0.48%, +4.21%] tie | +0.00% [-0.88%, +0.87%] tie | -0.37% [-2.51%, +1.84%] tie | -0.44% [-1.23%, +0.37%] tie | +0.83% [-1.05%, +2.74%] tie | +0.18% [-0.44%, +0.81%] tie | +6.49% [+4.01%, +9.03%] worse | +1.86% [+1.03%, +2.72%] worse | +3.86% [+1.60%, +6.28%] worse | +1.06% [+0.28%, +1.90%] worse | +3.48% [+1.72%, +5.28%] worse | +1.16% [+0.51%, +1.80%] worse | -2.29% [-4.07%, -0.53%] better | -1.77% [-2.40%, -1.15%] better | -0.37% [-2.29%, +1.59%] tie | -0.41% [-1.07%, +0.24%] tie |
| mpg | w=0.75 | w=0.75 | +4.85% [+3.30%, +6.44%] worse | +1.69% [+1.08%, +2.32%] worse | +4.70% [+3.31%, +6.18%] worse | +1.59% [+1.07%, +2.13%] worse | +4.96% [+3.67%, +6.26%] worse | +1.43% [+1.02%, +1.84%] worse | +4.17% [+2.92%, +5.44%] worse | +1.53% [+1.08%, +1.97%] worse | +4.19% [+2.97%, +5.42%] worse | +1.44% [+0.97%, +1.91%] worse | +4.73% [+3.65%, +5.83%] worse | +1.56% [+1.15%, +1.97%] worse | +1.90% [+0.52%, +3.26%] worse | +0.45% [-0.13%, +1.01%] tie | +1.57% [+0.42%, +2.79%] worse | +0.19% [-0.24%, +0.63%] tie |
| no2 | w=0.50 | w=0.50 | +1.42% [+0.13%, +2.76%] worse | +0.35% [-0.13%, +0.84%] tie | +1.42% [+0.25%, +2.58%] worse | +0.40% [-0.01%, +0.81%] tie | +0.78% [-0.48%, +2.04%] tie | +0.03% [-0.40%, +0.46%] tie | +1.62% [+0.55%, +2.68%] worse | +0.44% [+0.07%, +0.80%] worse | +1.73% [+0.70%, +2.74%] worse | +0.43% [+0.06%, +0.78%] worse | +1.90% [+0.92%, +2.93%] worse | +0.55% [+0.19%, +0.93%] worse | -0.96% [-2.15%, +0.26%] tie | -0.67% [-1.10%, -0.25%] better | +0.81% [-0.06%, +1.70%] tie | -0.10% [-0.44%, +0.25%] tie |
| pm10 | w=0.75 | w=0.00 | +1.71% [+0.45%, +2.95%] worse | +0.51% [-0.00%, +1.01%] tie | +1.55% [+0.28%, +2.82%] worse | +0.66% [+0.10%, +1.24%] worse | +1.49% [+0.40%, +2.58%] worse | +0.66% [+0.19%, +1.13%] worse | +0.61% [-0.22%, +1.45%] tie | +0.29% [-0.17%, +0.77%] tie | +1.32% [+0.38%, +2.29%] worse | +0.53% [+0.02%, +1.04%] worse | +1.20% [+0.26%, +2.14%] worse | +0.65% [+0.19%, +1.11%] worse | -0.57% [-1.69%, +0.51%] tie | -0.27% [-0.72%, +0.19%] tie | -0.90% [-1.74%, -0.05%] better | -0.36% [-0.82%, +0.10%] tie |
| qsar | w=0.75 | w=0.25 | +0.49% [-0.67%, +1.67%] tie | +0.19% [-0.25%, +0.63%] tie | +0.90% [-0.40%, +2.25%] tie | +0.25% [-0.23%, +0.72%] tie | +1.67% [+0.55%, +2.84%] worse | +0.46% [+0.05%, +0.89%] worse | +1.10% [+0.07%, +2.05%] worse | +0.39% [-0.01%, +0.79%] tie | +1.31% [+0.28%, +2.31%] worse | +0.36% [-0.03%, +0.75%] tie | +0.75% [-0.18%, +1.64%] tie | +0.30% [-0.05%, +0.64%] tie | -1.25% [-2.43%, -0.11%] better | -0.52% [-0.97%, -0.06%] better | -0.48% [-1.49%, +0.44%] tie | -0.47% [-0.83%, -0.10%] better |
| yacht | w=0.25 | w=0.25 | -3.90% [-6.61%, -1.15%] better | -1.08% [-2.00%, -0.14%] better | -5.20% [-7.91%, -2.46%] better | -1.68% [-2.57%, -0.77%] better | +1.03% [-1.03%, +3.08%] tie | +0.69% [-0.12%, +1.49%] tie | +7.81% [+5.29%, +10.36%] worse | +3.25% [+2.23%, +4.29%] worse | +8.35% [+5.52%, +11.11%] worse | +3.34% [+2.21%, +4.44%] worse | +4.62% [+2.60%, +6.62%] worse | +2.37% [+1.57%, +3.15%] worse | -4.44% [-7.39%, -1.16%] better | -1.49% [-2.39%, -0.47%] better | +3.63% [+1.40%, +5.85%] worse | +0.98% [+0.12%, +1.83%] worse |

### Per dataset vs ss_true_test (ORACLE) (% of reference area [95% CI])

| Dataset | iw_true (ORACLE), 25% | iw_true (ORACLE), full | iw_boot, 25% | iw_boot, full | iw_full, 25% | iw_full, full | rand_true (ORACLE), 25% | rand_true (ORACLE), full | rand_boot, 25% | rand_boot, full | rand_full, 25% | rand_full, full | ctrl_softmax (ORACLE), 25% | ctrl_softmax (ORACLE), full | ctrl_eps (ORACLE), 25% | ctrl_eps (ORACLE), full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| beer | +1.46% [+0.10%, +2.89%] worse | +0.61% [+0.07%, +1.15%] worse | +1.31% [-0.11%, +2.72%] tie | +0.29% [-0.21%, +0.77%] tie | +1.46% [+0.10%, +2.80%] worse | +0.70% [+0.20%, +1.20%] worse | +1.24% [+0.07%, +2.40%] worse | +0.33% [-0.14%, +0.78%] tie | +0.17% [-1.26%, +1.54%] tie | +0.20% [-0.34%, +0.75%] tie | +1.48% [+0.26%, +2.68%] worse | +0.85% [+0.42%, +1.29%] worse | +0.21% [-1.00%, +1.37%] tie | +0.25% [-0.25%, +0.74%] tie | +0.64% [-0.22%, +1.49%] tie | +0.29% [-0.11%, +0.67%] tie |
| bodyfat | +6.91% [+4.45%, +9.48%] worse | +3.00% [+1.99%, +4.04%] worse | +7.16% [+3.70%, +10.34%] worse | +2.81% [+1.46%, +4.05%] worse | +5.59% [+2.94%, +8.23%] worse | +2.15% [+1.10%, +3.19%] worse | +3.90% [+1.85%, +5.97%] worse | +1.78% [+0.99%, +2.52%] worse | +3.26% [+1.06%, +5.41%] worse | +1.29% [+0.29%, +2.28%] worse | +1.67% [-0.15%, +3.44%] tie | +0.76% [-0.03%, +1.51%] tie | +4.05% [+1.57%, +6.37%] worse | +2.09% [+1.22%, +2.93%] worse | +1.36% [-0.14%, +2.89%] tie | +0.22% [-0.40%, +0.85%] tie |
| concrete_cs | +3.01% [-0.73%, +6.86%] tie | +2.46% [+0.62%, +4.45%] worse | +3.99% [+0.36%, +7.72%] worse | +2.82% [+1.11%, +4.57%] worse | +3.28% [-0.06%, +6.52%] tie | +2.47% [+0.97%, +3.89%] worse | +3.69% [+0.38%, +6.99%] worse | +2.26% [+0.75%, +3.75%] worse | +3.99% [+0.86%, +7.15%] worse | +2.72% [+1.24%, +4.16%] worse | +3.86% [+0.79%, +6.94%] worse | +2.50% [+1.10%, +3.90%] worse | +0.57% [-2.62%, +3.82%] tie | +1.26% [-0.21%, +2.78%] tie | +1.27% [-0.37%, +2.99%] tie | +0.44% [-0.35%, +1.21%] tie |
| concrete_flow | +6.96% [+2.94%, +11.05%] worse | +3.45% [+1.84%, +5.10%] worse | +8.27% [+4.56%, +12.07%] worse | +3.90% [+2.42%, +5.34%] worse | +6.33% [+2.77%, +9.91%] worse | +2.83% [+1.38%, +4.29%] worse | +2.46% [-0.75%, +5.73%] tie | +1.75% [+0.48%, +3.05%] worse | +7.82% [+4.39%, +11.31%] worse | +3.60% [+2.21%, +5.06%] worse | +4.51% [+1.06%, +7.88%] worse | +2.37% [+1.02%, +3.67%] worse | +6.51% [+2.51%, +10.69%] worse | +1.75% [+0.18%, +3.37%] worse | +1.02% [-1.55%, +3.62%] tie | +0.36% [-0.74%, +1.44%] tie |
| concrete_slump | +4.19% [-0.37%, +8.77%] tie | +3.16% [+1.32%, +4.97%] worse | +5.05% [+0.49%, +9.54%] worse | +3.61% [+1.83%, +5.34%] worse | +2.68% [-1.33%, +6.70%] tie | +2.78% [+1.14%, +4.39%] worse | +0.78% [-2.99%, +4.56%] tie | +2.23% [+0.65%, +3.86%] worse | +5.03% [+1.39%, +8.74%] worse | +3.87% [+2.37%, +5.38%] worse | +2.39% [-1.10%, +5.94%] tie | +2.33% [+0.90%, +3.81%] worse | +0.42% [-3.85%, +4.77%] tie | +1.06% [-0.70%, +2.84%] tie | +0.65% [-2.34%, +3.81%] tie | +0.65% [-0.54%, +1.89%] tie |
| dgp_three_regime | +0.82% [+0.59%, +1.06%] worse | +0.40% [+0.29%, +0.52%] worse | +1.00% [+0.67%, +1.40%] worse | +0.38% [+0.26%, +0.52%] worse | +0.62% [+0.41%, +0.83%] worse | +0.33% [+0.24%, +0.43%] worse | +1.36% [+0.97%, +1.78%] worse | +0.56% [+0.37%, +0.79%] worse | +2.03% [+1.63%, +2.48%] worse | +0.69% [+0.56%, +0.83%] worse | +1.33% [+1.09%, +1.59%] worse | +0.52% [+0.41%, +0.63%] worse | +0.00% [-0.14%, +0.14%] tie | +0.03% [-0.05%, +0.11%] tie | -0.09% [-0.23%, +0.04%] tie | -0.01% [-0.10%, +0.07%] tie |
| dgp_two_regime | +0.66% [+0.36%, +0.95%] worse | +0.36% [+0.23%, +0.49%] worse | +0.56% [+0.28%, +0.83%] worse | +0.31% [+0.18%, +0.43%] worse | +0.63% [+0.38%, +0.87%] worse | +0.35% [+0.23%, +0.47%] worse | +0.95% [+0.59%, +1.36%] worse | +0.41% [+0.28%, +0.55%] worse | +0.93% [+0.63%, +1.24%] worse | +0.50% [+0.36%, +0.63%] worse | +0.89% [+0.56%, +1.22%] worse | +0.40% [+0.25%, +0.54%] worse | +0.18% [-0.11%, +0.44%] tie | +0.10% [-0.04%, +0.23%] tie | -0.06% [-0.24%, +0.12%] tie | -0.02% [-0.12%, +0.07%] tie |
| housing | +1.03% [-1.11%, +3.14%] tie | +0.03% [-0.83%, +0.87%] tie | -1.19% [-3.09%, +0.72%] tie | -0.42% [-1.19%, +0.35%] tie | +0.00% [-1.86%, +1.92%] tie | +0.21% [-0.43%, +0.86%] tie | +5.61% [+3.49%, +7.72%] worse | +1.89% [+1.14%, +2.63%] worse | +3.01% [+0.95%, +5.11%] worse | +1.08% [+0.35%, +1.84%] worse | +2.63% [+0.81%, +4.43%] worse | +1.19% [+0.53%, +1.84%] worse | -3.10% [-4.81%, -1.41%] better | -1.75% [-2.46%, -1.04%] better | -1.19% [-2.56%, +0.15%] tie | -0.38% [-0.95%, +0.17%] tie |
| mpg | +3.45% [+1.68%, +5.14%] worse | +1.47% [+0.81%, +2.12%] worse | +3.31% [+1.91%, +4.74%] worse | +1.37% [+0.86%, +1.88%] worse | +3.56% [+2.19%, +4.88%] worse | +1.21% [+0.74%, +1.67%] worse | +2.78% [+1.42%, +4.13%] worse | +1.30% [+0.81%, +1.78%] worse | +2.80% [+1.53%, +4.10%] worse | +1.21% [+0.71%, +1.73%] worse | +3.34% [+2.25%, +4.42%] worse | +1.33% [+0.92%, +1.75%] worse | +0.54% [-1.01%, +2.10%] tie | +0.22% [-0.37%, +0.82%] tie | +0.22% [-0.79%, +1.24%] tie | -0.03% [-0.45%, +0.39%] tie |
| no2 | +1.34% [-0.03%, +2.78%] tie | +0.72% [+0.22%, +1.23%] worse | +1.34% [+0.13%, +2.54%] worse | +0.78% [+0.33%, +1.21%] worse | +0.70% [-0.59%, +1.98%] tie | +0.40% [-0.08%, +0.85%] tie | +1.53% [+0.49%, +2.57%] worse | +0.81% [+0.42%, +1.20%] worse | +1.65% [+0.62%, +2.67%] worse | +0.80% [+0.41%, +1.16%] worse | +1.82% [+0.74%, +2.87%] worse | +0.92% [+0.51%, +1.34%] worse | -1.04% [-2.36%, +0.27%] tie | -0.30% [-0.82%, +0.19%] tie | +0.73% [-0.02%, +1.47%] tie | +0.27% [-0.04%, +0.60%] tie |
| pm10 | +2.63% [+1.40%, +3.84%] worse | +0.87% [+0.40%, +1.33%] worse | +2.46% [+1.24%, +3.66%] worse | +1.03% [+0.60%, +1.44%] worse | +2.41% [+1.34%, +3.50%] worse | +1.02% [+0.64%, +1.41%] worse | +1.51% [+0.67%, +2.37%] worse | +0.66% [+0.32%, +0.98%] worse | +2.23% [+1.34%, +3.12%] worse | +0.90% [+0.53%, +1.27%] worse | +2.11% [+1.18%, +3.05%] worse | +1.01% [+0.63%, +1.39%] worse | +0.33% [-0.77%, +1.39%] tie | +0.09% [-0.30%, +0.46%] tie | -0.00% [-0.60%, +0.60%] tie | +0.00% [-0.30%, +0.31%] tie |
| qsar | +0.75% [-0.47%, +1.98%] tie | +0.60% [+0.18%, +1.04%] worse | +1.16% [-0.11%, +2.47%] tie | +0.66% [+0.20%, +1.13%] worse | +1.93% [+0.74%, +3.15%] worse | +0.88% [+0.45%, +1.32%] worse | +1.36% [+0.43%, +2.29%] worse | +0.81% [+0.44%, +1.20%] worse | +1.58% [+0.66%, +2.49%] worse | +0.78% [+0.45%, +1.13%] worse | +1.01% [+0.15%, +1.86%] worse | +0.72% [+0.42%, +1.02%] worse | -0.99% [-2.02%, +0.03%] tie | -0.11% [-0.49%, +0.29%] tie | -0.23% [-0.93%, +0.45%] tie | -0.05% [-0.36%, +0.25%] tie |
| yacht | -6.75% [-9.34%, -4.23%] better | -1.87% [-2.78%, -0.97%] better | -8.02% [-10.74%, -5.38%] better | -2.47% [-3.40%, -1.56%] better | -1.97% [-4.58%, +0.57%] tie | -0.13% [-1.08%, +0.78%] tie | +4.61% [+2.45%, +6.77%] worse | +2.42% [+1.58%, +3.26%] worse | +5.13% [+2.80%, +7.38%] worse | +2.50% [+1.60%, +3.39%] worse | +1.51% [-0.79%, +3.79%] tie | +1.54% [+0.72%, +2.36%] worse | -7.28% [-10.12%, -4.37%] better | -2.29% [-3.25%, -1.32%] better | +0.55% [-0.65%, +1.74%] tie | +0.16% [-0.36%, +0.69%] tie |

## Lock-in

### Most-pulled arm per seed: share of seeds, w=0 / 0.25 / 0.5 / 0.75 / 1

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | ss_true_test (ORACLE) | iw_true (ORACLE) | iw_boot | iw_full | rand_true (ORACLE) | rand_boot | rand_full | ctrl_softmax (ORACLE) | ctrl_eps (ORACLE) |
|---|---|---|---|---|---|---|---|---|---|
| beer | 0.40 / 0.14 / 0.19 / 0.14 / 0.13 | 0.37 / 0.11 / 0.20 / 0.15 / 0.17 | 0.61 / 0.04 / 0.04 / 0.16 / 0.15 | 0.30 / 0.19 / 0.14 / 0.19 / 0.18 | 0.39 / 0.13 / 0.15 / 0.14 / 0.19 | 0.54 / 0.10 / 0.05 / 0.16 / 0.15 | 0.28 / 0.18 / 0.13 / 0.18 / 0.23 | 0.43 / 0.16 / 0.11 / 0.13 / 0.17 | 0.30 / 0.19 / 0.21 / 0.14 / 0.16 |
| bodyfat | 0.17 / 0.21 / 0.14 / 0.23 / 0.25 | 0.25 / 0.10 / 0.16 / 0.12 / 0.37 | 0.13 / 0.06 / 0.09 / 0.23 / 0.49 | 0.16 / 0.15 / 0.15 / 0.18 / 0.36 | 0.24 / 0.15 / 0.14 / 0.21 / 0.26 | 0.14 / 0.12 / 0.20 / 0.21 / 0.33 | 0.21 / 0.15 / 0.20 / 0.21 / 0.23 | 0.29 / 0.16 / 0.20 / 0.13 / 0.22 | 0.16 / 0.13 / 0.27 / 0.17 / 0.27 |
| concrete_cs | 0.28 / 0.15 / 0.14 / 0.15 / 0.28 | 0.30 / 0.16 / 0.13 / 0.17 / 0.24 | 0.15 / 0.27 / 0.24 / 0.10 / 0.24 | 0.29 / 0.12 / 0.19 / 0.15 / 0.25 | 0.33 / 0.27 / 0.11 / 0.11 / 0.18 | 0.29 / 0.23 / 0.10 / 0.11 / 0.27 | 0.22 / 0.20 / 0.16 / 0.18 / 0.24 | 0.36 / 0.19 / 0.16 / 0.15 / 0.14 | 0.29 / 0.15 / 0.16 / 0.13 / 0.27 |
| concrete_flow | 0.26 / 0.12 / 0.27 / 0.15 / 0.20 | 0.17 / 0.13 / 0.12 / 0.20 / 0.38 | 0.19 / 0.16 / 0.19 / 0.14 / 0.32 | 0.29 / 0.12 / 0.20 / 0.17 / 0.22 | 0.19 / 0.14 / 0.18 / 0.17 / 0.32 | 0.32 / 0.17 / 0.18 / 0.16 / 0.17 | 0.28 / 0.23 / 0.16 / 0.16 / 0.17 | 0.26 / 0.10 / 0.23 / 0.18 / 0.23 | 0.24 / 0.16 / 0.21 / 0.16 / 0.23 |
| concrete_slump | 0.26 / 0.20 / 0.22 / 0.12 / 0.20 | 0.07 / 0.06 / 0.22 / 0.20 / 0.45 | 0.19 / 0.16 / 0.17 / 0.19 / 0.29 | 0.34 / 0.12 / 0.16 / 0.16 / 0.22 | 0.17 / 0.19 / 0.17 / 0.20 / 0.27 | 0.28 / 0.18 / 0.16 / 0.12 / 0.26 | 0.37 / 0.20 / 0.19 / 0.09 / 0.15 | 0.22 / 0.11 / 0.19 / 0.18 / 0.30 | 0.21 / 0.21 / 0.20 / 0.15 / 0.23 |
| dgp_three_regime | 0.47 / 0.15 / 0.06 / 0.05 / 0.27 | 0.38 / 0.08 / 0.05 / 0.06 / 0.43 | 0.00 / 0.70 / 0.13 / 0.13 / 0.04 | 0.21 / 0.22 / 0.11 / 0.15 / 0.31 | 0.50 / 0.16 / 0.09 / 0.09 / 0.16 | 0.47 / 0.23 / 0.02 / 0.26 / 0.02 | 0.23 / 0.21 / 0.09 / 0.24 / 0.23 | 0.47 / 0.04 / 0.02 / 0.13 / 0.34 | 0.52 / 0.09 / 0.08 / 0.04 / 0.27 |
| dgp_two_regime | 0.48 / 0.08 / 0.07 / 0.13 / 0.24 | 0.36 / 0.08 / 0.08 / 0.35 / 0.13 | 0.33 / 0.42 / 0.09 / 0.00 / 0.16 | 0.27 / 0.12 / 0.13 / 0.23 / 0.25 | 0.46 / 0.15 / 0.08 / 0.08 / 0.23 | 0.45 / 0.25 / 0.08 / 0.15 / 0.07 | 0.30 / 0.06 / 0.11 / 0.26 / 0.27 | 0.33 / 0.12 / 0.12 / 0.28 / 0.15 | 0.51 / 0.10 / 0.03 / 0.04 / 0.32 |
| housing | 0.26 / 0.14 / 0.22 / 0.18 / 0.20 | 0.37 / 0.09 / 0.10 / 0.22 / 0.22 | 0.26 / 0.15 / 0.18 / 0.29 / 0.12 | 0.26 / 0.14 / 0.19 / 0.23 / 0.18 | 0.25 / 0.11 / 0.18 / 0.17 / 0.29 | 0.30 / 0.15 / 0.15 / 0.22 / 0.18 | 0.25 / 0.09 / 0.26 / 0.24 / 0.16 | 0.43 / 0.18 / 0.10 / 0.10 / 0.19 | 0.25 / 0.09 / 0.24 / 0.20 / 0.22 |
| mpg | 0.21 / 0.11 / 0.11 / 0.29 / 0.28 | 0.29 / 0.10 / 0.08 / 0.12 / 0.41 | 0.03 / 0.23 / 0.23 / 0.30 / 0.21 | 0.07 / 0.09 / 0.18 / 0.28 / 0.38 | 0.37 / 0.08 / 0.10 / 0.17 / 0.28 | 0.08 / 0.25 / 0.21 / 0.23 / 0.23 | 0.18 / 0.19 / 0.20 / 0.21 / 0.22 | 0.30 / 0.19 / 0.08 / 0.09 / 0.34 | 0.23 / 0.12 / 0.16 / 0.20 / 0.29 |
| no2 | 0.22 / 0.16 / 0.24 / 0.13 / 0.25 | 0.32 / 0.07 / 0.17 / 0.17 / 0.27 | 0.07 / 0.08 / 0.14 / 0.28 / 0.43 | 0.16 / 0.20 / 0.17 / 0.22 / 0.25 | 0.25 / 0.16 / 0.15 / 0.19 / 0.25 | 0.30 / 0.15 / 0.17 / 0.21 / 0.17 | 0.18 / 0.20 / 0.22 / 0.19 / 0.21 | 0.34 / 0.18 / 0.11 / 0.14 / 0.23 | 0.22 / 0.11 / 0.22 / 0.16 / 0.29 |
| pm10 | 0.52 / 0.15 / 0.11 / 0.14 / 0.08 | 0.36 / 0.21 / 0.13 / 0.12 / 0.18 | 0.01 / 0.11 / 0.15 / 0.43 / 0.30 | 0.23 / 0.16 / 0.20 / 0.23 / 0.18 | 0.31 / 0.21 / 0.14 / 0.20 / 0.14 | 0.14 / 0.19 / 0.13 / 0.26 / 0.28 | 0.23 / 0.15 / 0.17 / 0.22 / 0.23 | 0.48 / 0.10 / 0.09 / 0.15 / 0.18 | 0.41 / 0.18 / 0.19 / 0.10 / 0.12 |
| qsar | 0.32 / 0.14 / 0.13 / 0.17 / 0.24 | 0.31 / 0.14 / 0.09 / 0.10 / 0.36 | 0.18 / 0.31 / 0.11 / 0.12 / 0.28 | 0.22 / 0.23 / 0.17 / 0.19 / 0.19 | 0.37 / 0.19 / 0.13 / 0.14 / 0.17 | 0.33 / 0.29 / 0.10 / 0.12 / 0.16 | 0.22 / 0.17 / 0.17 / 0.28 / 0.16 | 0.46 / 0.09 / 0.08 / 0.17 / 0.20 | 0.39 / 0.12 / 0.18 / 0.15 / 0.16 |
| yacht | 0.04 / 0.10 / 0.20 / 0.46 / 0.20 | 0.06 / 0.07 / 0.07 / 0.39 / 0.41 | 0.00 / 0.02 / 0.09 / 0.76 / 0.13 | 0.05 / 0.07 / 0.11 / 0.44 / 0.33 | 0.13 / 0.09 / 0.12 / 0.27 / 0.39 | 0.17 / 0.19 / 0.15 / 0.28 / 0.21 | 0.17 / 0.23 / 0.13 / 0.31 / 0.16 | 0.20 / 0.11 / 0.11 / 0.35 / 0.23 | 0.08 / 0.07 / 0.16 / 0.51 / 0.18 |
| Datasets where w=0.75 is the most common most-pulled arm | 2 / 13 | 0 / 13 | 4 / 13 | 1 / 13 | 0 / 13 | 1 / 13 | 3 / 13 | 1 / 13 | 1 / 13 |

### Leader after round 10

Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share of seeds whose most-pulled arm is the leader at round 10 / median over seeds of the last round at which the leader changed.

| Dataset | ss_true_test (ORACLE) | iw_true (ORACLE) | iw_boot | iw_full | rand_true (ORACLE) | rand_boot | rand_full | ctrl_softmax (ORACLE) | ctrl_eps (ORACLE) |
|---|---|---|---|---|---|---|---|---|---|
| beer | 0.35 / 252 | 0.20 / 202.5 | 0.34 / 161 | 0.36 / 180 | 0.22 / 244.5 | 0.37 / 241.5 | 0.48 / 180 | 0.31 / 208.5 | 0.25 / 242.5 |
| bodyfat | 0.19 / 179 | 0.33 / 137.5 | 0.44 / 147 | 0.32 / 140 | 0.28 / 172 | 0.26 / 178 | 0.36 / 120 | 0.29 / 151 | 0.28 / 179.5 |
| concrete_cs | 0.43 / 67.5 | 0.40 / 59 | 0.30 / 63 | 0.54 / 40 | 0.32 / 62.5 | 0.34 / 57.5 | 0.56 / 40 | 0.38 / 49.5 | 0.41 / 59.5 |
| concrete_flow | 0.35 / 66 | 0.44 / 60 | 0.37 / 68.5 | 0.57 / 40 | 0.40 / 70.5 | 0.39 / 63 | 0.65 / 45 | 0.39 / 67 | 0.30 / 64 |
| concrete_slump | 0.39 / 62 | 0.49 / 60 | 0.34 / 72.5 | 0.61 / 50 | 0.41 / 63 | 0.40 / 73.5 | 0.66 / 35 | 0.37 / 63.5 | 0.30 / 58 |
| dgp_three_regime | 0.22 / 656.5 | 0.14 / 860 | 0.43 / 1071.5 | 0.35 / 780 | 0.27 / 981 | 0.20 / 1054.5 | 0.29 / 740 | 0.29 / 680 | 0.24 / 805.5 |
| dgp_two_regime | 0.22 / 598 | 0.17 / 665 | 0.25 / 732 | 0.28 / 425 | 0.27 / 616.5 | 0.22 / 793 | 0.27 / 455 | 0.21 / 569.5 | 0.28 / 560.5 |
| housing | 0.35 / 271 | 0.24 / 307.5 | 0.34 / 337.5 | 0.27 / 240 | 0.32 / 319.5 | 0.28 / 391 | 0.36 / 240 | 0.25 / 315.5 | 0.22 / 319 |
| mpg | 0.27 / 221 | 0.37 / 184 | 0.25 / 274.5 | 0.34 / 180 | 0.29 / 248 | 0.27 / 286 | 0.48 / 180 | 0.25 / 155.5 | 0.27 / 211.5 |
| no2 | 0.29 / 321 | 0.34 / 302.5 | 0.29 / 363 | 0.50 / 230 | 0.28 / 322.5 | 0.30 / 385.5 | 0.40 / 240 | 0.28 / 292.5 | 0.27 / 334.5 |
| pm10 | 0.34 / 257.5 | 0.16 / 291.5 | 0.29 / 341.5 | 0.28 / 250 | 0.17 / 335.5 | 0.31 / 365 | 0.39 / 210 | 0.35 / 277.5 | 0.30 / 315 |
| qsar | 0.29 / 391 | 0.30 / 318 | 0.26 / 397 | 0.38 / 240 | 0.19 / 367 | 0.33 / 426 | 0.40 / 250 | 0.23 / 296 | 0.19 / 344.5 |
| yacht | 0.28 / 168 | 0.34 / 154 | 0.15 / 117.5 | 0.24 / 130 | 0.29 / 132 | 0.29 / 201 | 0.42 / 130 | 0.33 / 147 | 0.24 / 155 |

## Evaluation sets

### Softmax query: importance weights

Cell: median / 90th percentile of the largest normalized weight max w_i / sum w_i, and median ESS (sum w_i)^2 / sum w_i^2 as a fraction of the labelled-set size, over rounds and seeds.

| Dataset | iw_true (ORACLE) | iw_boot | iw_full | ctrl_softmax (ORACLE) |
|---|---|---|---|---|
| beer | 0.052 / 0.193 / 0.34 | 0.053 / 0.201 / 0.33 | 0.066 / 0.203 / 0.27 | 0.053 / 0.194 / 0.33 |
| bodyfat | 0.084 / 0.275 / 0.35 | 0.075 / 0.252 / 0.36 | 0.092 / 0.292 / 0.30 | 0.083 / 0.286 / 0.35 |
| concrete_cs | 0.130 / 0.319 / 0.44 | 0.128 / 0.321 / 0.47 | 0.146 / 0.360 / 0.39 | 0.126 / 0.314 / 0.45 |
| concrete_flow | 0.123 / 0.307 / 0.48 | 0.123 / 0.307 / 0.46 | 0.147 / 0.362 / 0.38 | 0.129 / 0.297 / 0.46 |
| concrete_slump | 0.129 / 0.299 / 0.48 | 0.134 / 0.323 / 0.45 | 0.150 / 0.353 / 0.37 | 0.137 / 0.324 / 0.44 |
| dgp_three_regime | 0.012 / 0.047 / 0.36 | 0.013 / 0.049 / 0.37 | 0.016 / 0.061 / 0.28 | 0.012 / 0.047 / 0.36 |
| dgp_two_regime | 0.020 / 0.074 / 0.35 | 0.020 / 0.070 / 0.35 | 0.028 / 0.086 / 0.27 | 0.021 / 0.072 / 0.36 |
| housing | 0.042 / 0.153 / 0.33 | 0.047 / 0.160 / 0.30 | 0.056 / 0.185 / 0.26 | 0.043 / 0.151 / 0.32 |
| mpg | 0.050 / 0.156 / 0.38 | 0.050 / 0.155 / 0.40 | 0.067 / 0.183 / 0.30 | 0.050 / 0.152 / 0.38 |
| no2 | 0.047 / 0.145 / 0.36 | 0.046 / 0.138 / 0.38 | 0.057 / 0.165 / 0.29 | 0.043 / 0.136 / 0.36 |
| pm10 | 0.045 / 0.136 / 0.38 | 0.045 / 0.142 / 0.39 | 0.057 / 0.163 / 0.30 | 0.044 / 0.138 / 0.36 |
| qsar | 0.041 / 0.144 / 0.34 | 0.043 / 0.149 / 0.33 | 0.057 / 0.182 / 0.27 | 0.042 / 0.149 / 0.32 |
| yacht | 0.050 / 0.174 / 0.37 | 0.052 / 0.180 / 0.38 | 0.067 / 0.203 / 0.30 | 0.050 / 0.172 / 0.37 |

### Eps query: evaluation points

Cell: median over seeds of the evaluation points (initial points plus eps-round queries) at 25% and at 100% of the budget.

| Dataset | Pool | rand_true (ORACLE) | rand_boot | rand_full | ctrl_eps (ORACLE) |
|---|---|---|---|---|---|
| beer | 325 | 11 / 35.5 | 11 / 35.5 | 8 / 25 | 11 / 35.5 |
| bodyfat | 224 | 7 / 25 | 7 / 25 | 6 / 17.5 | 7 / 25 |
| concrete_cs | 90 | 4 / 11 | 4 / 11 | 3 / 8 | 4 / 11 |
| concrete_flow | 90 | 4 / 11 | 4 / 11 | 3 / 8 | 4 / 11 |
| concrete_slump | 90 | 4 / 11 | 4 / 11 | 3 / 8 | 4 / 11 |
| dgp_three_regime | 1337 | 46 / 149 | 46 / 149 | 35 / 104 | 46 / 149 |
| dgp_two_regime | 891 | 31 / 100 | 31 / 100 | 24 / 68 | 31 / 100 |
| housing | 451 | 15 / 49 | 15 / 49 | 11 / 34 | 15 / 49 |
| mpg | 349 | 12 / 38 | 12 / 38 | 9 / 26.5 | 12 / 38 |
| no2 | 446 | 15 / 48.5 | 15 / 48.5 | 11 / 34 | 15 / 48.5 |
| pm10 | 446 | 15 / 48.5 | 15 / 48.5 | 11 / 34 | 15 / 48.5 |
| qsar | 487 | 16 / 52 | 16 / 52 | 12 / 36.5 | 16 / 52 |
| yacht | 275 | 9 / 30 | 9 / 30 | 7 / 21 | 9 / 30 |
