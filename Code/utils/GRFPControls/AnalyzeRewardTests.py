"""
Summary tables for the three reward tests (RunRewardTests.py).

Each test (A: variance collapse, B: same-state ORACLE, C: multi-step ORACLE)
is scored as in SUMMARY_v2.md: trapezoidal area under the held-out test-RMSE
curve at 25% and 100% of the budget, % change vs passive, and paired 95%
bootstrap CIs over seeds against the v2 random arm, the September fixed
w=0.75 and the best fixed weight (lowest mean area among w in {0, 0.25, 0.5,
0.75, 1} per dataset and budget, in hindsight), all on the same seeds. A test
is scored on the datasets that have all its variants, on the seeds they share.
In Test C, k = 1 is Step 2's drop_rem (ORACLE) for every seed without a
multistep_k1 run; the two are identical by construction (checked on the seeds
that have both).

With all 13 datasets at 100 seeds the output is SUMMARY_<test>.md, otherwise
SMOKE_<test>.md, in Results/reward_tests/, with the paired rows in a CSV beside
it. Tables only.

Usage (from the Code/ directory):
    python -m utils.GRFPControls.AnalyzeRewardTests [--tests A B C]
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd

from utils.GRFPControls.Analyze import EARLY_FRAC
from utils.GRFPControls.AnalyzeControlsV2 import FIXED, areas, fmt_pct, load, md_table, paired
from utils.GRFPControls import RunLevelReward as L
from utils.GRFPControls.RunControlsV2 import DATASETS, N_SEEDS
from utils.GRFPControls.RunControlsV2 import default_out as v2_out
from utils.GRFPControls.RunRewardTests import VARIANTS, default_out, label

RANDOM, PASSIVE, F075, BEST = "RandomArm (v2)", "Passive", "Fixed w=0.75", "best fixed weight"
REFS = [RANDOM, F075, BEST]
ARMS = [0.25, 0.5, 0.75]
ARM_FIXED = ["Fixed w=0.25", "Fixed w=0.50", "Fixed w=0.75"]
BUDGETS = ("25", "100")
K1 = label("multistep_k1")
TITLES = {"A": "Test A: variance-collapse reward (label-free)",
          "B": "Test B: same-state comparison (ORACLE: pool labels and held-out test RMSE)",
          "C": "Test C: multi-step credit (ORACLE: held-out test RMSE)"}
NAMES = {"A": "A_var_collapse", "B": "B_same_state", "C": "C_multistep"}


def cell(x):
    return f"{fmt_pct(x['pct'])} [{fmt_pct(x['pct_lo'])}, {fmt_pct(x['pct_hi'])}] {x['verdict']}"


def load_runs(raw):
    runs = []
    for p in glob.glob(os.path.join(raw, "*", "*.pkl")):
        with open(p, "rb") as fh:
            r = pickle.load(fh)
        if r["arms"] is None:
            runs.append(r)
    return runs


def n_early(curve):
    """Rounds in the first 25% of the budget, as areas() counts them."""
    return max(2, int(round(len(curve) * EARLY_FRAC)))


def step2_k1(rs):
    """Step 2's drop_rem as multistep_k1, for the (dataset, seed) pairs without a k1 run."""
    have = {(r["dataset"], r["seed"]) for r in rs if r["variant"] == "multistep_k1"}
    out = []
    for d, s in sorted({(r["dataset"], r["seed"]) for r in rs} - have):
        p = L.out_path(L.default_out(), d, "drop_rem", "test_oracle", s)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                r = pickle.load(fh)
            out.append({"dataset": d, "seed": s, "variant": "multistep_k1", "label": K1, "test": "C",
                        "curves": r["curves"], "state": r["state"], "from_step2": True})
    return out


def score(test, runs, curves):
    rs = [r for r in runs if r["test"] == test]
    if test == "C":
        rs += step2_k1(rs)
    labels = [label(v) for v, (t, _) in VARIANTS.items() if t == test and any(r["variant"] == v for r in rs)]
    if not labels:
        return None
    by = {(r["dataset"], r["label"], r["seed"]): r for r in rs}
    seeds = {}
    for d in DATASETS:
        common = set.intersection(*[{s for (dd, lab, s) in by if dd == d and lab == lb} for lb in labels])
        if common:
            seeds[d] = sorted(common)
    present = list(seeds)
    complete = len(present) == len(DATASETS) and all(len(seeds[d]) == N_SEEDS for d in present)

    cur = {k: v for k, v in curves.items()
           if k[0] in seeds and k[2] in seeds[k[0]] and k[1] in (RANDOM, PASSIVE, *FIXED)}
    for d in present:
        for ref in (RANDOM, PASSIVE, *FIXED):
            missing = [s for s in seeds[d] if (d, ref, s) not in cur]
            if missing:
                raise SystemExit(f"{d}: no {ref} curve for seeds {missing}")
        for lb in labels:
            for s in seeds[d]:
                cur[(d, lb, s)] = by[(d, lb, s)]["curves"]["test"]
    A = areas(cur)
    W = {(d, b): A[A.dataset == d].pivot_table(index="seed", columns="selector", values=f"area_{b}")
         for d in present for b in BUDGETS}
    best = {(d, b): min(FIXED, key=lambda f: W[(d, b)][f].mean()) for d in present for b in BUDGETS}
    runs_of = {(d, lb): [by[(d, lb, s)] for s in seeds[d]] for d in present for lb in labels}

    def ref_name(ref, d, b):
        return best[(d, b)] if ref == BEST else ref

    sections, detail = [], []

    ### 1. Change in area vs passive ###
    rows = [[sel] + [fmt_pct(np.mean([paired(W[(d, b)], ref_name(sel, d, b), PASSIVE)["pct"] for d in present]))
                     for b in BUDGETS] for sel in labels + REFS]
    sections.append(f"## Change in area vs passive, mean over {len(present)} datasets\n\n"
                    + md_table(["Selector", "First 25%", "Full budget"], rows))

    ### 2. Paired counts ###
    refs = REFS + ([K1] if test == "C" else [])
    pairs = [(lb, ref) for ref in refs for lb in labels if lb != ref]
    rows = []
    for a, ref in pairs:
        c = {b: {"better": 0, "worse": 0, "tie": 0} for b in BUDGETS}
        for d in present:
            for b in BUDGETS:
                r = paired(W[(d, b)], a, ref_name(ref, d, b))
                c[b][r["verdict"]] += 1
                detail.append({"test": test, "selector": a, "reference": ref,
                               "reference_used": ref_name(ref, d, b), "dataset": d, "budget": b, **r})
        rows.append([a, ref] + [f"{c[b]['better']} / {c[b]['worse']} / {c[b]['tie']}" for b in BUDGETS])
    sections.append("## Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)\n\n"
                    + md_table(["Selector", "Reference", "First 25%", "Full budget"], rows))
    D = pd.DataFrame(detail)

    ### 3. Per dataset, against each reference ###
    for ref in refs:
        cols = [lb for lb in labels if lb != ref]
        rows = []
        for d in present:
            row = [d] + ([best[(d, "25")], best[(d, "100")]] if ref == BEST else [])
            for lb in cols:
                for b in BUDGETS:
                    row.append(cell(D[(D.selector == lb) & (D.reference == ref) & (D.dataset == d)
                                      & (D.budget == b)].iloc[0]))
            rows.append(row)
        head = ["Dataset"] + (["Best fixed (25%)", "Best fixed (full)"] if ref == BEST else [])
        head += [f"{lb}, {'25%' if b == '25' else 'full'}" for lb in cols for b in BUDGETS]
        sections.append(f"## Per dataset vs {ref} (% of reference area [95% CI])\n\n" + md_table(head, rows))

    ### 4. Final pulls ###
    rows = []
    for d in present:
        row = [d]
        for lb in labels:
            med = np.median([r["state"]["arm_counts"][-1] for r in runs_of[(d, lb)]], axis=0)
            row.append(" / ".join(f"{m:g}" for m in med) + f" (w={ARMS[int(np.argmax(med))]})")
        rows.append(row + [best[(d, "25")], best[(d, "100")]])
    sections.append("## Median final pulls, w=0.25 / 0.5 / 0.75 (most-pulled arm)\n\n"
                    + md_table(["Dataset"] + labels + ["Best fixed (25%)", "Best fixed (full)"], rows))

    sections.append(most_pulled_section(present, labels, runs_of))

    ### 5. Test-specific ###
    if test == "B":
        sections.append(same_state_section(present, labels, runs_of, W, best))
    if test == "C":
        sections.append(reproduction_section(present, runs_of))

    head = (f"# {TITLES[test]}\n\n"
            f"Datasets: {', '.join(present)}. Seeds per dataset: "
            + ", ".join(f"{d} {len(seeds[d])}" for d in present)
            + ". Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.\n\n")
    return ("SUMMARY" if complete else "SMOKE"), head + "\n\n".join(sections) + "\n", D


def most_pulled_section(present, labels, runs_of):
    rows, hits = [], {lb: 0 for lb in labels}
    for d in present:
        row = [d]
        for lb in labels:
            top = np.argmax([r["state"]["arm_counts"][-1] for r in runs_of[(d, lb)]], axis=1)
            share = np.bincount(top, minlength=len(ARMS)) / len(top)
            row.append(" / ".join(f"{x:.2f}" for x in share))
            hits[lb] += int(np.argmax(share)) == ARMS.index(0.75)
        rows.append(row)
    rows.append(["Datasets where w=0.75 is the most common most-pulled arm"]
                + [f"{hits[lb]} / {len(present)}" for lb in labels])
    return ("## Most-pulled arm per seed: share of seeds, w=0.25 / 0.5 / 0.75\n\n"
            "Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common "
            "most-pulled arm is w=0.75. Ties go to the lower weight.\n\n"
            + md_table(["Dataset"] + labels, rows))


def same_state_section(present, labels, runs_of, W, best):
    lines = []
    eq = tot = 0
    for d in present:
        for lb in labels:
            for r in runs_of[(d, lb)]:
                st, c = r["state"], r["curves"]["test"]
                n = len(st["arm_pulled"])
                eq += int((st["same_state_rmse_by_arm"][np.arange(n), st["arm_pulled"]] == c[1:n + 1]).sum())
                tot += n
    lines.append(f"Rounds where the pulled arm's same-state test RMSE equals the next round's test RMSE: {eq} / {tot}.")
    if len(labels) == 2:
        same = sum(np.array_equal(a["state"]["arm_pulled"], b["state"]["arm_pulled"])
                   for d in present for a, b in zip(runs_of[(d, labels[0])], runs_of[(d, labels[1])]))
        lines.append(f"Runs with the same pull sequence in {labels[0]} and {labels[1]}: "
                     f"{same} / {sum(len(runs_of[(d, labels[0])]) for d in present)}.")

    rows1, rows2 = [], []
    for d in present:
        best_arm = {b: min(ARM_FIXED, key=lambda f: W[(d, b)][f].mean()) for b in BUDGETS}
        r1, r2 = [d], [d, best[(d, "25")], best[(d, "100")], best_arm["25"], best_arm["100"]]
        for lb in labels:
            rs = runs_of[(d, lb)]
            Dk = np.stack([r["state"]["same_state_d"] for r in rs])            # seeds x rounds x arms
            ne = n_early(rs[0]["curves"]["test"])
            gap = (Dk.max(axis=2) - Dk.min(axis=2)).mean(axis=0)
            noise = Dk.std(axis=0, ddof=1).mean(axis=1)
            ratio = np.where(noise > 0, gap / np.where(noise > 0, noise, 1.0), np.nan)
            distinct = np.mean([r["state"]["candidates_distinct"].mean() for r in rs])
            r1 += [f"{np.nanmean(ratio):.3g}", f"{np.nanmean(ratio[:ne]):.3g}", f"{distinct:.2f}"]
            ismax = Dk == Dk.max(axis=2, keepdims=True)
            share = ismax / ismax.sum(axis=2, keepdims=True)
            k25, k100 = (ARM_FIXED.index(best_arm[b]) for b in BUDGETS)
            r2 += [f"{share[:, :, k100].mean():.2f}", f"{share[:, :ne, k25].mean():.2f}"]
        rows1.append(r1)
        rows2.append(r2)
    head1 = ["Dataset"] + [f"{lb}, {h}" for lb in labels
                           for h in ("all rounds", "first 25% of rounds", "share of rounds with 3 distinct candidates")]
    head2 = (["Dataset", "Best fixed (25%)", "Best fixed (full)", "Best fixed arm (25%)", "Best fixed arm (full)"]
             + [f"{lb}, {h}" for lb in labels for h in ("all rounds vs best arm (full)",
                                                        "first 25% of rounds vs best arm (25%)")])
    return ("## Same-state diagnostics\n\n" + "\n".join(f"- {x}" for x in lines) + "\n\n"
            "### Diagnostic 1: per-round spread of d_k relative to seed noise\n\n"
            "Per round t: gap = mean over seeds of (max_k d_k - min_k d_k); noise = standard deviation of d_k "
            "across seeds (ddof=1), averaged over the three arms; the table gives the mean of gap / noise "
            "over rounds (rounds with zero noise skipped).\n\n" + md_table(head1, rows1)
            + "\n\n### Diagnostic 2: share of rounds where the largest d_k is the best fixed weight\n\n"
            "Best fixed arm = lowest mean area among the arm weights w in {0.25, 0.5, 0.75}; the best fixed "
            "weight over all five is listed beside it. Tied maxima share the round equally.\n\n"
            + md_table(head2, rows2))


def reproduction_section(present, runs_of):
    same = tot = borrowed = 0
    for d in present:
        for r in runs_of.get((d, K1), []):
            if r.get("from_step2"):
                borrowed += 1
                continue
            p = L.out_path(L.default_out(), d, "drop_rem", "test_oracle", r["seed"])
            if os.path.exists(p):
                with open(p, "rb") as fh:
                    s2 = pickle.load(fh)
                tot += 1
                same += (np.array_equal(r["curves"]["test"], s2["curves"]["test"])
                         and np.array_equal(r["state"]["arm_pulled"], s2["state"]["arm_pulled"]))
    return ("## multistep_k1 and Step 2 drop_rem (ORACLE)\n\n"
            f"- Runs of multistep_k1 with the same test-RMSE curve and pull sequence as Step 2: {same} / {tot}.\n"
            f"- k = 1 runs taken from Step 2 drop_rem (no multistep_k1 run for that seed): {borrowed}.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.getcwd()))
    ap.add_argument("--tests", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    args = ap.parse_args()
    raw = default_out()
    out_dir = os.path.dirname(raw)
    curves, _ = load(args.root, v2_out("v2"))
    runs = load_runs(raw)
    for test in args.tests:
        res = score(test, runs, curves)
        if res is None:
            print(f"test {test}: no runs")
            continue
        prefix, md, D = res
        path = os.path.join(out_dir, f"{prefix}_{NAMES[test]}.md")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(md)
        D.to_csv(os.path.join(out_dir, f"{prefix}_{NAMES[test]}_paired.csv"), index=False)
        print(md)
        print(f"-> {path}")


if __name__ == "__main__":
    main()
