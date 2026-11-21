# Test A_rel: relative variance-collapse reward (label-free)

Datasets: bodyfat, concrete_slump, mpg. Seeds per dataset: bodyfat 20, concrete_slump 20, mpg 20. Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.

## Change in area vs passive, mean over 3 datasets

| Selector | First 25% | Full budget |
|---|---|---|
| var_collapse_rel | -14.02% | -5.82% |
| var_collapse_rel_bc | -14.38% | -5.88% |
| var_collapse_rel_ss | -14.08% | -5.40% |
| RandomArm (v2) | -10.95% | -4.02% |
| Fixed w=0.75 | -15.19% | -6.41% |
| best fixed weight | -16.69% | -6.75% |

## Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)

| Selector | Reference | First 25% | Full budget |
|---|---|---|---|
| var_collapse_rel | RandomArm (v2) | 1 / 0 / 2 | 1 / 0 / 2 |
| var_collapse_rel_bc | RandomArm (v2) | 1 / 0 / 2 | 1 / 0 / 2 |
| var_collapse_rel_ss | RandomArm (v2) | 1 / 0 / 2 | 1 / 0 / 2 |
| var_collapse_rel | Fixed w=0.75 | 0 / 0 / 3 | 0 / 0 / 3 |
| var_collapse_rel_bc | Fixed w=0.75 | 0 / 0 / 3 | 0 / 0 / 3 |
| var_collapse_rel_ss | Fixed w=0.75 | 0 / 0 / 3 | 0 / 1 / 2 |
| var_collapse_rel | best fixed weight | 0 / 0 / 3 | 0 / 0 / 3 |
| var_collapse_rel_bc | best fixed weight | 0 / 0 / 3 | 0 / 0 / 3 |
| var_collapse_rel_ss | best fixed weight | 0 / 1 / 2 | 0 / 1 / 2 |

## Per dataset vs RandomArm (v2) (% of reference area [95% CI])

| Dataset | var_collapse_rel, 25% | var_collapse_rel, full | var_collapse_rel_bc, 25% | var_collapse_rel_bc, full | var_collapse_rel_ss, 25% | var_collapse_rel_ss, full |
|---|---|---|---|---|---|---|
| bodyfat | -1.30% [-5.24%, +3.00%] tie | -0.96% [-2.54%, +0.61%] tie | -2.21% [-6.09%, +1.56%] tie | -0.78% [-2.25%, +0.54%] tie | -2.72% [-6.35%, +1.22%] tie | -1.12% [-2.50%, +0.24%] tie |
| concrete_slump | -8.02% [-14.28%, -1.96%] better | -4.22% [-6.87%, -1.58%] better | -8.22% [-14.85%, -1.72%] better | -4.54% [-6.88%, -2.44%] better | -6.39% [-11.12%, -1.80%] better | -2.58% [-4.91%, -0.30%] better |
| mpg | -0.80% [-2.73%, +1.03%] tie | -0.43% [-1.04%, +0.15%] tie | -0.98% [-3.30%, +1.36%] tie | -0.45% [-1.20%, +0.32%] tie | -1.39% [-3.36%, +0.54%] tie | -0.61% [-1.20%, +0.02%] tie |

## Per dataset vs Fixed w=0.75 (% of reference area [95% CI])

| Dataset | var_collapse_rel, 25% | var_collapse_rel, full | var_collapse_rel_bc, 25% | var_collapse_rel_bc, full | var_collapse_rel_ss, 25% | var_collapse_rel_ss, full |
|---|---|---|---|---|---|---|
| bodyfat | +1.67% [-1.44%, +4.74%] tie | +0.38% [-0.64%, +1.37%] tie | +0.73% [-2.16%, +3.80%] tie | +0.56% [-0.44%, +1.64%] tie | +0.22% [-2.33%, +2.95%] tie | +0.22% [-0.66%, +1.18%] tie |
| concrete_slump | +0.51% [-4.94%, +6.93%] tie | +0.78% [-1.45%, +3.27%] tie | +0.29% [-4.96%, +6.24%] tie | +0.43% [-2.37%, +3.65%] tie | +2.29% [-3.84%, +9.21%] tie | +2.50% [+0.00%, +5.12%] worse |
| mpg | +1.93% [-0.73%, +4.56%] tie | +0.73% [-0.05%, +1.49%] tie | +1.75% [-0.49%, +3.94%] tie | +0.70% [-0.07%, +1.44%] tie | +1.33% [-0.61%, +3.29%] tie | +0.54% [-0.17%, +1.23%] tie |

## Per dataset vs best fixed weight (% of reference area [95% CI])

| Dataset | Best fixed (25%) | Best fixed (full) | var_collapse_rel, 25% | var_collapse_rel, full | var_collapse_rel_bc, 25% | var_collapse_rel_bc, full | var_collapse_rel_ss, 25% | var_collapse_rel_ss, full |
|---|---|---|---|---|---|---|---|---|
| bodyfat | Fixed w=0.75 | Fixed w=1.00 | +1.67% [-1.44%, +4.74%] tie | +0.49% [-0.65%, +1.63%] tie | +0.73% [-2.16%, +3.80%] tie | +0.68% [-0.58%, +1.94%] tie | +0.22% [-2.33%, +2.95%] tie | +0.33% [-0.97%, +1.69%] tie |
| concrete_slump | Fixed w=1.00 | Fixed w=1.00 | +6.17% [-0.81%, +14.26%] tie | +1.79% [-1.34%, +5.04%] tie | +5.94% [-0.33%, +13.10%] tie | +1.44% [-1.72%, +4.78%] tie | +8.05% [+1.31%, +15.84%] worse | +3.53% [+0.90%, +6.24%] worse |
| mpg | Fixed w=0.75 | Fixed w=0.75 | +1.93% [-0.73%, +4.56%] tie | +0.73% [-0.05%, +1.49%] tie | +1.75% [-0.49%, +3.94%] tie | +0.70% [-0.07%, +1.44%] tie | +1.33% [-0.61%, +3.29%] tie | +0.54% [-0.17%, +1.23%] tie |

## Median final pulls, w=0.25 / 0.5 / 0.75 (most-pulled arm)

| Dataset | var_collapse_rel | var_collapse_rel_bc | var_collapse_rel_ss | Best fixed (25%) | Best fixed (full) |
|---|---|---|---|---|---|
| bodyfat | 63.5 / 77.5 / 57.5 (w=0.5) | 60.5 / 59.5 / 86.5 (w=0.75) | 17.5 / 26.5 / 147 (w=0.75) | Fixed w=0.75 | Fixed w=1.00 |
| concrete_slump | 19.5 / 21 / 46.5 (w=0.75) | 26 / 28.5 / 38 (w=0.75) | 35 / 6 / 47.5 (w=0.75) | Fixed w=1.00 | Fixed w=1.00 |
| mpg | 83.5 / 85 / 143 (w=0.75) | 78 / 93 / 160 (w=0.75) | 176 / 19 / 121.5 (w=0.25) | Fixed w=0.75 | Fixed w=0.75 |

## Most-pulled arm per seed: share of seeds, w=0.25 / 0.5 / 0.75

Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common most-pulled arm is w=0.75. Ties go to the lower weight.

| Dataset | var_collapse_rel | var_collapse_rel_bc | var_collapse_rel_ss |
|---|---|---|---|
| bodyfat | 0.30 / 0.35 / 0.35 | 0.15 / 0.35 / 0.50 | 0.10 / 0.05 / 0.85 |
| concrete_slump | 0.10 / 0.35 / 0.55 | 0.20 / 0.25 / 0.55 | 0.30 / 0.05 / 0.65 |
| mpg | 0.20 / 0.25 / 0.55 | 0.20 / 0.20 / 0.60 | 0.70 / 0.05 / 0.25 |
| Datasets where w=0.75 is the most common most-pulled arm | 2 / 3 | 3 / 3 | 2 / 3 |

## Leader after the opening

Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share of seeds whose most-pulled arm is the leader at the first round whose logged means include the credit for every pull of rounds 0-2 / median over seeds of the last round at which the leader changed. That round is 2 when a pull is credited in its own round and 2 + k when the credit arrives k rounds later (multistep_k; k = 1 for drop_rem); the last row gives it. Under delayed credit, arms not yet credited have mean 0.

| Dataset | var_collapse_rel | var_collapse_rel_bc | var_collapse_rel_ss |
|---|---|---|---|
| bodyfat | 0.55 / 9 | 0.45 / 10.5 | 0.45 / 154.5 |
| concrete_slump | 0.70 / 2 | 0.40 / 4 | 0.35 / 62.5 |
| mpg | 0.65 / 4 | 0.45 / 5 | 0.25 / 296 |
| Round the leader is read at | 2 | 2 | 2 |

## Scale check: opening rewards against rounds 10-50

Median |reward| over rounds 0-2 divided by the median |reward| over rounds 10-50, all seeds pooled; rewards are every reward credited in those rounds (one per round under bandit feedback, one per arm under full information). The last two columns give the same ratio for the pulled candidate's relative and absolute variance drop, pooled over the variants.

| Dataset | var_collapse_rel, reward | var_collapse_rel_bc, reward | var_collapse_rel_ss, reward | Relative drop, pulled candidate | Absolute drop, pulled candidate |
|---|---|---|---|---|---|
| bodyfat | 4.34 | 3.25 | 0.000107 | 4.27 | 3.98e+03 |
| concrete_slump | 11.4 | 5.06 | 0.794 | 10.9 | 1.15e+04 |
| mpg | 12.1 | 8.74 | 0.786 | 11.5 | 4.31e+03 |
| Under 20 on every dataset | yes | yes | yes |  |  |
