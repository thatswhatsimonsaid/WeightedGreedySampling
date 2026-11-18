"""
Step 2 of the level-reward test: full sweep summary.

Scores the baseline-corrected forms (level_bc, drop_rem) from
Results/level_reward/raw/ against the v2 runs and the reused September Passive
and fixed-weight curves, as in SUMMARY_v2.md. Every source present is scored
(ORACLE = held-out test reward, cv = CV reward); oracle-vs-cv comparisons
appear once both exist. Writes Results/level_reward/SUMMARY_level.md, tables
only.

"Best fixed weight" is chosen per dataset and budget as the lowest mean area
among w in {0, 0.25, 0.5, 0.75, 1}, in hindsight.

Usage (from the Code/ directory):
    python -m utils.GRFPControls.AnalyzeLevelStep2 [--allow-partial]
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd

from utils.GRFPControls.AnalyzeControlsV2 import FIXED, areas, fmt_pct, load, md_table, paired
from utils.GRFPControls.RunControlsV2 import DATASETS, N_SEEDS
from utils.GRFPControls.RunControlsV2 import default_out as v2_out
from utils.GRFPControls.RunLevelReward import default_out

V2_MAB, RANDOM, PASSIVE = "MAB (std)", "RandomArm (v2)", "Passive"
FORMS = ["level_bc", "drop_rem"]
TAG = {"test_oracle": "ORACLE", "cv": "cv"}
ARMS = [0.25, 0.5, 0.75]
BUDGETS = ("25", "100")
BEST = "best fixed weight"


def name(form, source):
    return f"{form} ({TAG[source]})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.getcwd()))
    ap.add_argument("--allow-partial", action="store_true")
    args = ap.parse_args()
    raw = default_out()

    curves, _ = load(args.root, v2_out("v2"))
    finals, counts = {}, {}
    for p in glob.glob(os.path.join(raw, "*", "*.pkl")):
        with open(p, "rb") as fh:
            r = pickle.load(fh)
        if r["form"] not in FORMS:
            continue
        lab = name(r["form"], r["source"])
        curves[(r["dataset"], lab, r["seed"])] = r["curves"]["test"]
        finals.setdefault((r["dataset"], lab), []).append(r["state"]["arm_counts"][-1])
        counts[(r["dataset"], lab)] = counts.get((r["dataset"], lab), 0) + 1

    labels = [name(f, s) for s in ("test_oracle", "cv") for f in FORMS
              if any(k[1] == name(f, s) for k in counts)]
    short = {k: v for k, v in counts.items() if v < N_SEEDS}
    missing = [(d, l) for d in DATASETS for l in labels if (d, l) not in counts]
    if short or missing:
        print("incomplete:", short, missing)
        if not args.allow_partial:
            raise SystemExit("level-reward runs incomplete; pass --allow-partial")
    present = [d for d in DATASETS if all((d, l) in counts for l in labels)]

    A = areas({k: v for k, v in curves.items() if k[0] in present})
    W = {(d, b): A[A.dataset == d].pivot_table(index="seed", columns="selector", values=f"area_{b}")
         for d in present for b in BUDGETS}
    best = {(d, b): min(FIXED, key=lambda f: W[(d, b)][f].mean()) for d in present for b in BUDGETS}

    def ref_name(ref, d, b):
        return best[(d, b)] if ref == BEST else ref

    sections, detail = [], []

    ### 1. Change in area vs passive ###
    rows = []
    for sel in labels + [V2_MAB, RANDOM, BEST]:
        row = [sel]
        for b in BUDGETS:
            row.append(fmt_pct(np.mean([paired(W[(d, b)], ref_name(sel, d, b), PASSIVE)["pct"]
                                        for d in present])))
        rows.append(row)
    sections.append(f"## Change in area vs passive, mean over {len(present)} datasets\n\n"
                    + md_table(["Selector", "First 25%", "Full budget"], rows))

    ### 2. Paired counts ###
    pairs = [(l, RANDOM) for l in labels] + [(l, BEST) for l in labels]
    for s in ("test_oracle", "cv"):
        if all(name(f, s) in labels for f in FORMS):
            pairs.append((name("level_bc", s), name("drop_rem", s)))
    for f in FORMS:
        if name(f, "test_oracle") in labels and name(f, "cv") in labels:
            pairs.append((name(f, "cv"), name(f, "test_oracle")))
    rows = []
    for a, ref in pairs:
        c = {b: {"better": 0, "worse": 0, "tie": 0} for b in BUDGETS}
        for d in present:
            for b in BUDGETS:
                r = paired(W[(d, b)], a, ref_name(ref, d, b))
                c[b][r["verdict"]] += 1
                detail.append({"selector": a, "reference": ref, "reference_used": ref_name(ref, d, b),
                               "dataset": d, "budget": b, **r})
        rows.append([a, ref] + [f"{c[b]['better']} / {c[b]['worse']} / {c[b]['tie']}" for b in BUDGETS])
    sections.append("## Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)\n\n"
                    + md_table(["Selector", "Reference", "First 25%", "Full budget"], rows))
    D = pd.DataFrame(detail)

    ### 3. Per dataset, against the random arm and the best fixed weight ###
    for ref in (RANDOM, BEST):
        rows = []
        for d in present:
            row = [d]
            if ref == BEST:
                row += [best[(d, "25")], best[(d, "100")]]
            for l in labels:
                for b in BUDGETS:
                    x = D[(D.selector == l) & (D.reference == ref) & (D.dataset == d) & (D.budget == b)].iloc[0]
                    row.append(f"{fmt_pct(x.pct)} [{fmt_pct(x.pct_lo)}, {fmt_pct(x.pct_hi)}] {x.verdict}")
            rows.append(row)
        head = ["Dataset"] + (["Best fixed (25%)", "Best fixed (full)"] if ref == BEST else [])
        head += [f"{l}, {'25%' if b == '25' else 'full'}" for l in labels for b in BUDGETS]
        sections.append(f"## Per dataset vs {ref} (% of reference area [95% CI])\n\n" + md_table(head, rows))

    ### 4. Selector state ###
    rows = []
    for d in present:
        row = [d]
        for l in labels:
            med = np.median(np.array(finals[(d, l)]), axis=0)
            row.append(" / ".join(f"{m:g}" for m in med) + f" (w={ARMS[int(np.argmax(med))]})")
        rows.append(row + [best[(d, "25")], best[(d, "100")]])
    sections.append("## Median final pulls, w=0.25 / 0.5 / 0.75 (most-pulled arm)\n\n" + md_table(
        ["Dataset"] + labels + ["Best fixed (25%)", "Best fixed (full)"], rows))

    md = ("# Level-reward test, Step 2\n\n"
          "level_bc and drop_rem use a round-matched baseline built from v2 random-arm runs on the same "
          "dataset. ORACLE rows take the reward from held-out test RMSE.\n\n" + "\n\n".join(sections) + "\n")
    out_dir = os.path.dirname(raw)
    with open(os.path.join(out_dir, "SUMMARY_level.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    D.to_csv(os.path.join(out_dir, "level_paired.csv"), index=False)
    print(md)
    print(f"-> {os.path.join(out_dir, 'SUMMARY_level.md')}")


if __name__ == "__main__":
    main()
