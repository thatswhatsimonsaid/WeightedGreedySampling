"""
Step 1 of the level-reward test: checks and the results table.

Reads Results/level_reward/raw/ (RunLevelReward.py, oracle source), the v2
random-arm runs, and the September Passive / fixed-weight curves for the same
seeds, scored as in SUMMARY_v2.md. Writes
Results/level_reward/STEP1_ORACLE.md, tables only.

Checks, from each run's selector state:
  * timing confound: for every run and arm, the mean reward credited to the
    arm against the mean round at which it was pulled (3 points per run,
    pooled over seeds); and every credited reward against its pull round.
    Pearson r with its two-sided p-value.
  * bonus / arm-value spread at round 25, per run.
  * the "drop" form must equal the D3 ORACLE runs (same configuration).

Usage (from the Code/ directory):
    python -m utils.GRFPControls.AnalyzeLevelStep1
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd
from scipy.stats import pearsonr

from utils.GRFPControls.AnalyzeControlsV2 import FIXED, areas, load, md_table, paired
from utils.GRFPControls.RunControlsV2 import default_out as v2_out
from utils.GRFPControls.RunLevelReward import FORMS, default_out

RANDOM, PASSIVE = "RandomArm (v2)", "Passive"
ARMS = [0.25, 0.5, 0.75]
ROUND = 25


def load_runs(raw):
    runs = []
    for p in glob.glob(os.path.join(raw, "*", "*.pkl")):
        with open(p, "rb") as fh:
            runs.append(pickle.load(fh))
    return runs


def confound_points(st):
    """(pull round, credited reward, arm) for every rewarded pull."""
    r = np.asarray(st["reward"], dtype=float)
    arm = np.asarray(st["arm_pulled"], dtype=int)
    t = np.arange(1, len(r))
    ok = np.isfinite(r[1:])
    return t[ok] - 1, r[1:][ok], arm[:-1][ok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.getcwd()))
    args = ap.parse_args()
    raw = default_out()
    out_dir = os.path.dirname(raw)
    runs = [r for r in load_runs(raw) if r["source"] == "test_oracle"]
    datasets = sorted({r["dataset"] for r in runs})
    seeds = sorted({r["seed"] for r in runs})

    ### drop form vs D3 ORACLE ###
    same = []
    for r in runs:
        if r["form"] != "drop":
            continue
        p = os.path.join(v2_out("oracle"), r["dataset"], f"MAB_ORACLE_test_reward__seed{r['seed']:03d}.pkl")
        if os.path.exists(p):
            with open(p, "rb") as fh:
                d3 = pickle.load(fh)
            same.append(np.array_equal(r["curves"]["test"], d3["curves"]["test"])
                        and np.array_equal(r["state"]["arm_pulled"], d3["state"]["arm_pulled"]))
    print(f"drop form identical to D3 ORACLE: {sum(same)}/{len(same)}")

    ### Checks ###
    check_rows = []
    for d in datasets:
        for form in FORMS:
            rs = [r for r in runs if r["dataset"] == d and r["form"] == form]
            arm_round, arm_reward, all_t, all_r, ratios = [], [], [], [], []
            for r in rs:
                t, rew, arm = confound_points(r["state"])
                all_t.append(t)
                all_r.append(rew)
                for k in range(len(ARMS)):
                    m = arm == k
                    if m.any():
                        arm_round.append(t[m].mean())
                        arm_reward.append(rew[m].mean())
                st = r["state"]
                spread = np.ptp(st["arm_values"][ROUND])
                ratios.append(np.mean(st["bonus"][ROUND]) / spread if spread > 0 else np.inf)
            ra, pa = pearsonr(arm_round, arm_reward)
            rr, pr = pearsonr(np.concatenate(all_t), np.concatenate(all_r))
            ratios = np.array(ratios)
            check_rows.append([d, form, len(rs), f"{ra:+.3f}", f"{pa:.2g}", f"{rr:+.3f}", f"{pr:.2g}",
                               f"{np.median(ratios):.3g}",
                               f"{int(((ratios >= 0.1) & (ratios <= 10)).sum())} / {len(ratios)}"])

    ### Results ###
    curves, _ = load(args.root, v2_out("v2"))
    keep = {RANDOM, PASSIVE, *FIXED}
    curves = {k: v for k, v in curves.items() if k[0] in datasets and k[2] in seeds and k[1] in keep}
    finals = {}
    for r in runs:
        curves[(r["dataset"], r["form"], r["seed"])] = r["curves"]["test"]
        finals.setdefault((r["dataset"], r["form"]), []).append(r["state"]["arm_counts"][-1])
    A = areas(curves)
    res_rows = []
    for d in datasets:
        g = A[A.dataset == d]
        wides = {b: g.pivot_table(index="seed", columns="selector", values=f"area_{b}") for b in ("25", "100")}
        best = {b: min(FIXED, key=lambda f: wides[b][f].mean()) for b in wides}
        for form in FORMS:
            row = [d, form]
            for b in ("25", "100"):
                row.append(f"{paired(wides[b], form, PASSIVE)['pct']:+.2f}%")
            for b in ("25", "100"):
                x = paired(wides[b], form, RANDOM)
                row.append(f"{x['pct']:+.2f}% [{x['pct_lo']:+.2f}%, {x['pct_hi']:+.2f}%] {x['verdict']}")
            med = np.median(np.array(finals[(d, form)]), axis=0)
            row += [" / ".join(f"{m:g}" for m in med), best["25"], best["100"]]
            res_rows.append(row)
        res_rows.append([d, RANDOM] + [f"{paired(wides[b], RANDOM, PASSIVE)['pct']:+.2f}%" for b in ("25", "100")]
                        + ["—", "—", "—", best["25"], best["100"]])

    md = ("# Level-reward test, Step 1 (ORACLE: reward from held-out test RMSE)\n\n"
          f"Datasets: {', '.join(datasets)}. Seeds {seeds[0]}-{seeds[-1]}, paired with the v2 runs. "
          "level_bc and drop_rem use a baseline built from v2 random-arm runs on the same dataset.\n\n"
          "## Checks\n\n"
          "Arm-level: per run and arm, mean credited reward vs mean pull round (pooled over seeds). "
          "Round-level: every credited reward vs its pull round.\n\n"
          + md_table(["Dataset", "Form", "Runs", "Arm-level r", "p", "Round-level r", "p",
                      f"Median bonus/spread at r{ROUND}", "Runs within x10"], check_rows)
          + "\n\n## Results (negative = lower area)\n\n"
          + md_table(["Dataset", "Form", "vs passive, 25%", "vs passive, full",
                      "vs random arm, 25% [95% CI]", "vs random arm, full [95% CI]",
                      "Median final pulls (w=0.25 / 0.5 / 0.75)", "Best fixed (25%)", "Best fixed (full)"],
                     res_rows) + "\n")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "STEP1_ORACLE.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
