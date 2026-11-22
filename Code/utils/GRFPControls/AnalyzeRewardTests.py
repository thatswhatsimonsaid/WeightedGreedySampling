"""
Summary tables for the reward tests (RunRewardTests.py).

Each test (A: variance collapse, A_rel: relative variance collapse, B and
B_std: same-state ORACLE, C: multi-step ORACLE, five_arm: var_collapse_rel and
same_state_oracle_std with mab_arms = [0, 0.25, 0.5, 0.75, 1]) is scored as in
SUMMARY_v2.md: trapezoidal area under the held-out test-RMSE curve at 25% and
100% of the budget, % change vs passive, and paired 95% bootstrap CIs over
seeds against the v2 random arm, the September fixed w=0.75 and the best fixed
weight (lowest mean area among w in {0, 0.25, 0.5, 0.75, 1} per dataset and
budget, in hindsight), all on the same seeds. A test is scored on the datasets
that have all its variants, on the seeds they share. In Test C, k = 1 is Step
2's drop_rem (ORACLE) for every seed without a multistep_k1 run; the two are
identical by construction (checked on the seeds that have both).

Extra paired comparisons: var_collapse_rel against same_state_oracle_std (in
A_rel), same_state_oracle_std against Step 2's drop_rem (in B_std), and each
five-arm variant against its three-arm run (in five_arm).
var_collapse_rel_bc and var_collapse_rel_ss are labelled as diagnostics.

Output goes to Results/reward_tests/ (or --out-dir), with the paired rows in a
CSV beside each file. With all 13 datasets at 100 seeds: FULL_A_rel.md,
FULL_B_std.md, FULL_five_arm.md, SUMMARY_<test>.md for the other tests, and,
once every part is complete, SUMMARY_reward_tests.md (C, A_rel, B_std, the B
diagnostics and the five-arm pass in one file). Otherwise SMOKE_<test>.md.
Tables only. A_rel adds the reward-scale check; B_std adds the refit check and
the pulls of std against rank; five_arm adds both checks and how often the
most-pulled arm is the best fixed weight; every test adds the most-pulled arm
per seed and the leader after the opening.

The same-state diagnostics (per-round spread of d_k against seed noise, how
often the largest d_k is the best fixed arm, sign agreement of d_0.75 - d_0.25
with the fixed-weight areas, and the best of the three arm weights where the
best fixed weight is w=0 or w=1) go to B_DIAGNOSTICS.md (SMOKE_B_DIAGNOSTICS.md
until the B_std variants are complete), with the best fixed weights checked
against SUMMARY_v2.md.

Usage (from the Code/ directory):
    python -m utils.GRFPControls.AnalyzeRewardTests [--tests A_rel B_std C five_arm] [--out-dir DIR]
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import glob
import os
import pickle
import re

import numpy as np
import pandas as pd

from utils.GRFPControls.Analyze import EARLY_FRAC
from utils.GRFPControls.AnalyzeControlsV2 import FIXED, areas, fmt_pct, load, md_table, paired
from utils.GRFPControls import RunLevelReward as L
from utils.GRFPControls.RunControlsV2 import DATASETS, N_SEEDS
from utils.GRFPControls.RunControlsV2 import default_out as v2_out
from utils.GRFPControls.RunRewardTests import VARIANTS, default_out, label
from utils.Selector.WiGS_MAB import _PREVIOUS_PULL_FORMS

RANDOM, PASSIVE, F075, BEST = "RandomArm (v2)", "Passive", "Fixed w=0.75", "best fixed weight"
REFS = [RANDOM, F075, BEST]
ARMS = [0.25, 0.5, 0.75]
FIVE = [0.0, 0.25, 0.5, 0.75, 1.0]
ARM_FIXED = ["Fixed w=0.25", "Fixed w=0.50", "Fixed w=0.75"]
BUDGETS = ("25", "100")
DIAGNOSTIC = ("var_collapse_rel_bc", "var_collapse_rel_ss")


def display(variant, arms=None):
    """Table label: the ORACLE and diagnostic tags, and the arm count for the five-arm pass."""
    lb = label(variant) + (" (diagnostic)" if variant in DIAGNOSTIC else "")
    return lb if arms is None else f"{lb}, {len(arms)} arms"


K1 = display("multistep_k1")
STEP2 = "drop_rem, Step 2 (ORACLE)"
FIVE_TEST = "five_arm"
TITLES = {"A": "Test A: variance-collapse reward (label-free)",
          "A_rel": "Test A_rel: relative variance-collapse reward (label-free)",
          "B": "Test B: same-state comparison (ORACLE: pool labels and held-out test RMSE)",
          "B_std": "Test B_std: same-state comparison, standardized or ranked across arms, no forced opening "
                   "(ORACLE: pool labels and held-out test RMSE)",
          "C": "Test C: multi-step credit (ORACLE: held-out test RMSE)",
          FIVE_TEST: "Five-arm pass: mab_arms = [0, 0.25, 0.5, 0.75, 1] (var_collapse_rel label-free; "
                     "same_state_oracle_std ORACLE)"}
NAMES = {"A": "A_var_collapse", "A_rel": "A_rel_var_collapse", "B": "B_same_state",
         "B_std": "B_std_same_state", "C": "C_multistep", FIVE_TEST: "five_arm"}
FULL_NAMES = {"A_rel": "FULL_A_rel", "B_std": "FULL_B_std", FIVE_TEST: "FULL_five_arm"}
B_DIAG_VARIANTS = ["same_state_oracle", "same_state_oracle_std", "same_state_oracle_rank"]
SCALE_LIMIT = 20


def cell(x):
    return f"{fmt_pct(x['pct'])} [{fmt_pct(x['pct_lo'])}, {fmt_pct(x['pct_hi'])}] {x['verdict']}"


def load_runs(raw):
    """Every run, labelled for the tables; the five-arm runs form their own test."""
    runs = []
    for p in glob.glob(os.path.join(raw, "*", "*.pkl")):
        with open(p, "rb") as fh:
            r = pickle.load(fh)
        if r["arms"] is None:
            r["label"] = display(r["variant"])
        elif list(r["arms"]) == FIVE:
            r["test"], r["label"] = FIVE_TEST, display(r["variant"], r["arms"])
        else:
            continue
        runs.append(r)
    return runs


def run_arms(r):
    return ARMS if r.get("arms") is None else list(r["arms"])


def arms_head(arms):
    return "w=" + " / ".join(f"{a:g}" for a in arms)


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


def step2_curves(pairs):
    """Test-RMSE curves of Step 2's drop_rem (ORACLE) for the (dataset, seed) pairs that have a run."""
    out = {}
    for d, s in sorted(pairs):
        p = L.out_path(L.default_out(), d, "drop_rem", "test_oracle", s)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                out[(d, s)] = pickle.load(fh)["curves"]["test"]
    return out


def cross_pairs(test, runs, pairs):
    """A test's extra paired comparisons: (selector label, reference label, {(dataset, seed): test curve})."""
    def curves_of(variant):
        return {(r["dataset"], r["seed"]): r["curves"]["test"] for r in runs
                if r["variant"] == variant and r["arms"] is None and (r["dataset"], r["seed"]) in pairs}
    if test == "A_rel":
        return [(display("var_collapse_rel"), display("same_state_oracle_std"), curves_of("same_state_oracle_std"))]
    if test == "B_std":
        return [(display("same_state_oracle_std"), STEP2, step2_curves(pairs))]
    if test == FIVE_TEST:
        return [(display(v, FIVE), display(v), curves_of(v)) for v in ("var_collapse_rel", "same_state_oracle_std")]
    return []


def score(test, runs, curves):
    rs = [r for r in runs if r["test"] == test]
    if test == "C":
        rs += step2_k1(rs)
    labels = [next(r["label"] for r in rs if r["variant"] == v) for v in VARIANTS
              if any(r["variant"] == v for r in rs)]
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
    cross = [(a, ref, c) for a, ref, c in cross_pairs(test, runs, {(d, s) for d in present for s in seeds[d]})
             if a in labels and c]
    for _, ref, c in cross:
        for (d, s), curve in c.items():
            cur[(d, ref, s)] = curve
    A = areas(cur)
    W = {(d, b): A[A.dataset == d].pivot_table(index="seed", columns="selector", values=f"area_{b}")
         for d in present for b in BUDGETS}
    best = {(d, b): min(FIXED, key=lambda f: W[(d, b)][f].mean()) for d in present for b in BUDGETS}
    runs_of = {(d, lb): [by[(d, lb, s)] for s in seeds[d]] for d in present for lb in labels}

    def ref_name(ref, d, b):
        return best[(d, b)] if ref == BEST else ref

    def has(sel, d):
        """Whether a selector (a cross reference may not) has curves on dataset d."""
        return all(ref_name(sel, d, b) in W[(d, b)].columns for b in BUDGETS)

    sections, detail = [], []

    ### 1. Change in area vs passive ###
    rows = [[sel] + [fmt_pct(np.mean([paired(W[(d, b)], ref_name(sel, d, b), PASSIVE)["pct"]
                                      for d in present if has(sel, d)]))
                     for b in BUDGETS] for sel in labels + [ref for _, ref, _ in cross] + REFS]
    sections.append(f"## Change in area vs passive, mean over {len(present)} datasets\n\n"
                    + md_table(["Selector", "First 25%", "Full budget"], rows))

    ### 2. Paired counts ###
    refs = REFS + ([K1] if test == "C" else [])
    pairs = [(lb, ref) for ref in refs for lb in labels if lb != ref] + [(a, ref) for a, ref, _ in cross]
    rows = []
    for a, ref in pairs:
        c = {b: {"better": 0, "worse": 0, "tie": 0} for b in BUDGETS}
        for d in present:
            if not has(ref, d):
                continue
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
    for a, ref, _ in cross:
        rows = []
        for d in present:
            sub = D[(D.selector == a) & (D.reference == ref) & (D.dataset == d)]
            if len(sub):
                rows.append([d, int(sub.iloc[0]["n"])] + [cell(sub[sub.budget == b].iloc[0]) for b in BUDGETS])
        sections.append(f"## Per dataset: {a} vs {ref} (% of reference area [95% CI])\n\n"
                        "Paired on the seeds both have.\n\n"
                        + md_table(["Dataset", "Seeds", "First 25%", "Full budget"], rows))

    ### 4. Final pulls ###
    arms = run_arms(runs_of[(present[0], labels[0])][0])
    rows = []
    for d in present:
        row = [d]
        for lb in labels:
            med = np.median([r["state"]["arm_counts"][-1] for r in runs_of[(d, lb)]], axis=0)
            row.append(" / ".join(f"{m:g}" for m in med) + f" (w={arms[int(np.argmax(med))]:g})")
        rows.append(row + [best[(d, "25")], best[(d, "100")]])
    sections.append(f"## Median final pulls, {arms_head(arms)} (most-pulled arm)\n\n"
                    + md_table(["Dataset"] + labels + ["Best fixed (25%)", "Best fixed (full)"], rows))

    sections.append(most_pulled_section(present, labels, runs_of))
    sections.append(leader_section(present, labels, runs_of))

    ### 5. Test-specific ###
    if test == "A_rel":
        sections.append(scale_section(present, labels, runs_of))
    if test == "B":
        sections.append(same_state_section(present, labels, runs_of, W, best))
    if test == "B_std":
        sections.append(refit_section(present, labels, runs_of))
        if len(labels) == 2:
            sections.append(pulls_agreement_section(present, labels, runs_of))
    if test == "C":
        sections.append(reproduction_section(present, runs_of))
    if test == FIVE_TEST:
        var = [lb for lb in labels if lb.startswith("var_collapse")]
        same = [lb for lb in labels if lb.startswith("same_state")]
        if var:
            sections.append(scale_section(present, var, runs_of))
        if same:
            sections.append(refit_section(present, same, runs_of))
        sections.append(best_fixed_share_section(present, labels, runs_of, best, runs))

    head = (f"# {TITLES[test]}\n\n"
            f"Datasets: {', '.join(present)}. Seeds per dataset: "
            + ", ".join(f"{d} {len(seeds[d])}" for d in present)
            + ". Paired with the v2 random arm and the September passive and fixed-weight runs on the same seeds.\n\n")
    return complete, head + "\n\n".join(sections) + "\n", D


def most_pulled_section(present, labels, runs_of):
    arms = run_arms(runs_of[(present[0], labels[0])][0])
    rows, hits = [], {lb: 0 for lb in labels}
    for d in present:
        row = [d]
        for lb in labels:
            top = np.argmax([r["state"]["arm_counts"][-1] for r in runs_of[(d, lb)]], axis=1)
            share = np.bincount(top, minlength=len(arms)) / len(top)
            row.append(" / ".join(f"{x:.2f}" for x in share))
            hits[lb] += int(np.argmax(share)) == arms.index(0.75)
        rows.append(row)
    rows.append(["Datasets where w=0.75 is the most common most-pulled arm"]
                + [f"{hits[lb]} / {len(present)}" for lb in labels])
    return (f"## Most-pulled arm per seed: share of seeds, {arms_head(arms)}\n\n"
            "Most-pulled arm per seed = argmax of final pulls; the last row counts datasets whose most common "
            "most-pulled arm is w=0.75. Ties go to the lower weight.\n\n"
            + md_table(["Dataset"] + labels, rows))


def pulls_agreement_section(present, labels, runs_of):
    """Round-by-round pulls of two variants on the same seed (B_std: std against rank)."""
    a, b = labels
    rows, n_same, frac_all = [], 0, []
    for d in present:
        same, frac, first = 0, [], []
        for ra, rb in zip(runs_of[(d, a)], runs_of[(d, b)]):
            if ra["seed"] != rb["seed"]:
                raise SystemExit(f"{d}: runs of {a} and {b} out of step")
            eq = ra["state"]["arm_pulled"] == rb["state"]["arm_pulled"]
            same += bool(eq.all())
            frac.append(eq.mean())
            first.append(len(eq) if eq.all() else int(np.argmin(eq)))
        n_same += same
        frac_all += frac
        rows.append([d, f"{same} / {len(frac)}", f"{np.mean(frac):.3f}", f"{np.median(first):g}", len(eq)])
    rows.append(["All datasets", f"{n_same} / {len(frac_all)}", f"{np.mean(frac_all):.3f}", "", ""])
    return (f"## Pulls of {a} and {b}\n\n"
            "Same seed, compared round by round: runs whose whole pull sequence is the same; share of rounds with "
            "the same pulled arm (mean over seeds); median over seeds of the first round where the pulls differ (the "
            "number of rounds when they never do). After the first difference the labelled sets differ.\n\n"
            + md_table(["Dataset", "Same pull sequence", "Share of rounds with the same arm",
                        "Median first round that differs", "Rounds"], rows))


def best_fixed_share_section(present, labels, runs_of, best, runs):
    """Five-arm pass: share of seeds whose most-pulled arm is the best fixed weight, three-arm runs beside."""
    three = {(r["dataset"], r["label"], r["seed"]): r for r in runs if r["arms"] is None}
    rows, head = [], ["Dataset", "Best fixed (25%)", "Best fixed (full)"]
    for lb in labels:
        lb3 = lb.rsplit(", ", 1)[0]
        head += [f"{lb}, 25%", f"{lb}, full", f"{lb3}, 25%", f"{lb3}, full"]
    for d in present:
        row = [d, best[(d, "25")], best[(d, "100")]]
        for lb in labels:
            rs = runs_of[(d, lb)]
            keys = [(d, lb.rsplit(", ", 1)[0], r["seed"]) for r in rs]
            for runs_k, arms in ((rs, FIVE), ([three[k] for k in keys if k in three], ARMS)):
                top = [arms[int(np.argmax(r["state"]["arm_counts"][-1]))] for r in runs_k]
                for b in BUDGETS:
                    w = float(best[(d, b)].split("=")[1])
                    row.append(f"{np.mean([t == w for t in top]):.2f}" if top and w in arms else "—")
        rows.append(row)
    return ("## Most-pulled arm equal to the best fixed weight: share of seeds\n\n"
            "Most-pulled arm per seed = argmax of final pulls (ties to the lower weight); best fixed weight per "
            "budget as in the tables above. The three-arm runs are the same variant and seeds with arms {0.25, 0.5, "
            "0.75}; — where the best fixed weight is not one of their arms. Chance = 1/5 with five arms, 1/3 with "
            "three.\n\n" + md_table(head, rows))


def credit_delay(variant):
    """Rounds from a pull to its credit: k for multistep, 1 for the previous-pull forms, 0 otherwise."""
    kw = VARIANTS[variant][1]
    if kw["reward_form"] == "multistep":
        return kw["credit_horizon"]
    return 1 if kw["reward_form"] in _PREVIOUS_PULL_FORMS else 0


def leader_section(present, labels, runs_of):
    rows, read_at = [], {}
    for d in present:
        row = [d]
        for lb in labels:
            same, last = [], []
            for r in runs_of[(d, lb)]:
                t0 = len(run_arms(r)) - 1 + credit_delay(r["variant"])
                if read_at.setdefault(lb, t0) != t0:
                    raise SystemExit(f"{lb}: runs with different credit delays")
                lead = np.argmax(r["state"]["arm_values"], axis=1)
                same.append(lead[t0] == np.argmax(r["state"]["arm_counts"][-1]))
                changes = np.flatnonzero(lead[1:] != lead[:-1])
                last.append(changes[-1] + 1 if len(changes) else 0)
            row.append(f"{np.mean(same):.2f} / {np.median(last):g}")
        rows.append(row)
    rows.append(["Round the leader is read at"] + [str(read_at[lb]) for lb in labels])
    return ("## Leader after the opening\n\n"
            "Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share "
            "of seeds whose most-pulled arm is the leader at the first round whose logged means include the credit "
            "for every pull of rounds 0 to K - 1 (K arms; rounds 0-2 with three) / median over seeds of the last "
            "round at which the leader changed. That round is K - 1 when a pull is credited in its own round and "
            "K - 1 + k when the credit arrives k rounds later (multistep_k; k = 1 for drop_rem); the last row gives "
            "it. Under delayed credit, arms not yet credited have mean 0.\n\n" + md_table(["Dataset"] + labels, rows))


def scale_section(present, labels, runs_of):
    """Median |reward| over rounds 0-2 divided by the median over rounds 10-50, all seeds pooled."""
    def ratio(x):
        early, mid = np.abs(x[:, 0:3]), np.abs(x[:, 10:51])
        return np.median(early[~np.isnan(early)]) / np.median(mid[~np.isnan(mid)])

    rows, ok = [], {lb: True for lb in labels}
    for d in present:
        row = [d]
        for lb in labels:
            q = ratio(np.stack([r["state"]["rewards_by_arm"] for r in runs_of[(d, lb)]]))
            ok[lb] &= bool(q < SCALE_LIMIT)
            row.append(f"{q:.3g}")
        rs = [r for lb in labels for r in runs_of[(d, lb)]]
        pulled = [(np.arange(len(r["state"]["arm_pulled"])), r["state"]["arm_pulled"]) for r in rs]
        for key in ("var_rel_drop_by_arm", "var_drop_by_arm"):
            row.append(f"{ratio(np.stack([r['state'][key][i, a] for r, (i, a) in zip(rs, pulled)])):.3g}")
        rows.append(row)
    rows.append([f"Under {SCALE_LIMIT} on every dataset"] + ["yes" if ok[lb] else "no" for lb in labels] + ["", ""])
    return ("## Scale check: opening rewards against rounds 10-50\n\n"
            "Median |reward| over rounds 0-2 divided by the median |reward| over rounds 10-50, all seeds pooled; "
            "rewards are every reward credited in those rounds (one per round under bandit feedback, one per arm "
            "under full information). The last two columns give the same ratio for the pulled candidate's "
            "relative and absolute variance drop, pooled over the variants.\n\n"
            + md_table(["Dataset"] + [f"{lb}, reward" for lb in labels]
                       + ["Relative drop, pulled candidate", "Absolute drop, pulled candidate"], rows))


def refit_section(present, labels, runs_of):
    lines = []
    for lb in labels:
        eq = tot = tied = 0
        for d in present:
            for r in runs_of[(d, lb)]:
                st, c = r["state"], r["curves"]["test"]
                n = len(st["arm_pulled"])
                eq += int((st["same_state_rmse_by_arm"][np.arange(n), st["arm_pulled"]] == c[1:n + 1]).sum())
                tot += n
                tied += int(st["ucb_tied"].sum())
        lines.append(f"{lb}: pulled arm's same-state test RMSE equal to the next round's test RMSE on {eq} / {tot} "
                     f"rounds; arm chosen among tied means on {tied} / {tot} rounds (round 0, w=0.5 by "
                     "convention, included).")
    return "## Same-state checks\n\n" + "\n".join(f"- {x}" for x in lines)


def wilson(x, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p, den = x / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / den, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def share_cell(x, n):
    lo, hi = wilson(x, n)
    return f"{x / n:.3f} [{lo:.3f}, {hi:.3f}]" if n else "n/a"


def v2_fixed(root, curves):
    """
    Per dataset and budget, from the September fixed-weight curves at all 100 seeds: the best fixed weight
    (checked against SUMMARY_v2.md), the best among the arm weights, and the mean areas of w=0.25 and w=0.75.
    """
    A = areas({k: v for k, v in curves.items() if k[1] in FIXED})
    out = {}
    for d in DATASETS:
        for b in BUDGETS:
            m = A[A.dataset == d].groupby("selector")[f"area_{b}"].mean()
            out[(d, b)] = {"best": m[FIXED].idxmin(), "best_arm": m[ARM_FIXED].idxmin(),
                           "m25": m["Fixed w=0.25"], "m75": m["Fixed w=0.75"]}
    listed = {}
    with open(os.path.join(root, "Results", "controls_v2", "SUMMARY_v2.md"), encoding="utf-8") as fh:
        for line in fh:
            m = re.match(r"^\| (\w+) \| (Fixed w=[\d.]+) \| .* \| (Fixed w=[\d.]+) \|", line)
            if m:
                listed[(m[1], "25")], listed[(m[1], "100")] = m[2], m[3]
    wrong = {k: (v["best"], listed.get(k)) for k, v in out.items() if listed.get(k) != v["best"]}
    if wrong:
        raise SystemExit(f"best fixed weights differ from SUMMARY_v2.md: {wrong}")
    return out


def b_diagnostics(root, runs, curves):
    fixed = v2_fixed(root, curves)
    by = {}
    for r in runs:
        if r["variant"] in B_DIAG_VARIANTS and r["arms"] is None:
            by.setdefault((r["dataset"], r["variant"]), []).append(r)
    if not by:
        return None
    complete = all(len(by.get((d, v), [])) == N_SEEDS for d in DATASETS for v in B_DIAG_VARIANTS[1:])
    variants = B_DIAG_VARIANTS[1:] if complete else B_DIAG_VARIANTS
    rows1, rows2, rows3, rows4 = [], [], [], []
    for d in DATASETS:
        f25, f100 = fixed[(d, "25")], fixed[(d, "100")]
        arm = {b: (f["best"] if f["best"] in ARM_FIXED else f["best_arm"]) for b, f in (("25", f25), ("100", f100))}
        k = {b: ARM_FIXED.index(arm[b]) for b in BUDGETS}
        is_arm = {b: fixed[(d, b)]["best"] in ARM_FIXED for b in BUDGETS}
        order = {b: "0.75 lower" if f["m75"] < f["m25"] else "0.25 lower" for b, f in (("25", f25), ("100", f100))}
        for v in variants:
            rs = sorted(by.get((d, v), []), key=lambda r: r["seed"])
            if not rs:
                continue
            lb, S = display(v), len(rs)
            Dk = np.stack([r["state"]["same_state_d"] for r in rs])               # seeds x rounds x arms
            distinct = np.stack([r["state"]["candidates_distinct"] for r in rs])  # seeds x rounds
            ne = n_early(rs[0]["curves"]["test"])

            ### 1. Spread across arms relative to seed noise ###
            gap = (Dk.max(axis=2) - Dk.min(axis=2)).mean(axis=0)
            noise = Dk.std(axis=0, ddof=1).mean(axis=1)
            ratio = np.where(noise > 0, gap / np.where(noise > 0, noise, 1.0), np.nan)
            rows1.append([d, lb, S, f"{np.nanmedian(ratio):.3g}", f"{np.nanmedian(ratio[:ne]):.3g}"])

            ### 2 and 4. Largest d_k on the best fixed weight, or the best arm weight where that is 0 or 1 ###
            ismax = Dk == Dk.max(axis=2, keepdims=True)
            share = ismax / ismax.sum(axis=2, keepdims=True)
            cells2, cells4 = [], []
            for mask in (np.ones_like(distinct), distinct):
                for b, rounds in (("100", slice(None)), ("25", slice(0, ne))):
                    m = mask[:, rounds]
                    c = share_cell(share[:, rounds, k[b]][m].sum(), int(m.sum()))
                    cells2.append(c if is_arm[b] else "—")
                    cells4.append("—" if is_arm[b] else c)
            rows2.append([d, lb, S, f"{f25['best']} / {f100['best']}"] + cells2 + ["0.333"])
            if not all(is_arm.values()):
                scored = " / ".join("—" if is_arm[b] else arm[b] for b in ("25", "100"))
                rows4.append([d, lb, S, f"{f25['best']} / {f100['best']}", scored] + cells4 + ["0.333"])

            ### 3. Sign of d_0.75 - d_0.25 against the fixed-weight areas ###
            diff = Dk[:, :, ARMS.index(0.75)] - Dk[:, :, ARMS.index(0.25)]
            cells = []
            for b, rounds in (("100", slice(None)), ("25", slice(0, ne))):
                x = diff[:, rounds]
                used = x != 0
                agree = (x > 0) == (order[b] == "0.75 lower")
                cells.append(f"{share_cell(int((agree & used).sum()), int(used.sum()))} ({int(used.sum())} / {x.size})")
            rows3.append([d, lb, S, f"{order['100']} / {order['25']}"] + cells)

    md = ("# Test B diagnostics: same-state comparison of the arms (ORACLE)\n\n"
          "d_k = test-RMSE drop from adding arm k's candidate, with its pool label, to the labelled set, all three "
          "from the same state. Rounds are pooled over seeds; binomial CIs are Wilson 95% intervals that treat "
          "rounds as independent. First 25% = the rounds areas() counts in the 25% budget.\n\n"
          "## 1. Per-round spread of d_k relative to seed noise\n\n"
          "Per round t: gap = mean over seeds of (max_k d_k - min_k d_k); noise = standard deviation of d_k across "
          "seeds (ddof=1), averaged over the three arms; the table gives the median of gap / noise over rounds "
          "(rounds with zero noise skipped).\n\n"
          + md_table(["Dataset", "Variant", "Seeds", "Median over rounds", "Median over first 25% of rounds"], rows1)
          + "\n\n## 2. Share of rounds where the largest d_k is the best fixed weight\n\n"
          "Best fixed = lowest mean area among w in {0, 0.25, 0.5, 0.75, 1} at 100 seeds, as in SUMMARY_v2.md "
          "(matching budget: full for all rounds, 25% for the first 25% of rounds). Where it is w=0 or w=1, which "
          "no arm has, the cell is blank (—) and the comparison is in table 4. Distinct candidates = the rounds "
          "where the three arms' candidates are all different. Tied maxima share the round equally. "
          "Chance = 1/3.\n\n"
          + md_table(["Dataset", "Variant", "Seeds", "Best fixed (25% / full)",
                      "All rounds", "First 25% of rounds", "Distinct candidates, all rounds",
                      "Distinct candidates, first 25%", "Chance"], rows2)
          + "\n\n## 3. Sign of d_0.75 - d_0.25 against the fixed-weight areas\n\n"
          "Agreement = d_0.75 > d_0.25 when fixed w=0.75 has the lower mean area (100 seeds) and d_0.75 < d_0.25 "
          "when fixed w=0.25 has; rounds with d_0.75 = d_0.25 (same candidate) are left out. All rounds use the "
          "full-budget order, the first 25% the 25%-budget order. Cell: share [95% CI] (rounds used / rounds).\n\n"
          + md_table(["Dataset", "Variant", "Seeds", "Lower area (full / 25%)", "All rounds",
                      "First 25% of rounds"], rows3)
          + "\n\n## 4. Share of rounds where the largest d_k is the best of the three arm weights, where the best "
          "fixed weight is w=0 or w=1\n\n"
          "The cells table 2 leaves blank: datasets and budgets whose best fixed weight is w=0 or w=1. The arm "
          "scored is the weight in {0.25, 0.5, 0.75} with the lowest mean area at 100 seeds (matching budget), so "
          "chance stays 1/3; — where the best fixed weight is an arm (scored in table 2). Columns as in table 2.\n\n"
          + md_table(["Dataset", "Variant", "Seeds", "Best fixed (25% / full)", "Arm scored (25% / full)",
                      "All rounds", "First 25% of rounds", "Distinct candidates, all rounds",
                      "Distinct candidates, first 25%", "Chance"], rows4) + "\n")
    return ("B_DIAGNOSTICS" if complete else "SMOKE_B_DIAGNOSTICS"), md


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


SUMMARY_PARTS = [("C", "SUMMARY_C_multistep.md"), ("A_rel", "FULL_A_rel.md"), ("B_std", "FULL_B_std.md"),
                 ("B_DIAGNOSTICS", "B_DIAGNOSTICS.md"), (FIVE_TEST, "FULL_five_arm.md")]


def write_md(out_dir, name, md):
    path = os.path.join(out_dir, f"{name}.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)
    print(f"-> {path}")


def summary_md(parts):
    """The complete parts in one file, each file's headings one level down."""
    body = []
    for key, fname in SUMMARY_PARTS:
        lines = parts[key].rstrip("\n").split("\n")
        body.append("\n".join("#" + ln if ln.startswith("#") else ln for ln in lines))
    return ("# Reward tests: summary\n\n"
            "Sections, in order: " + "; ".join(f for _, f in SUMMARY_PARTS) + ". Results/reward_tests/.\n\n"
            + "\n\n".join(body) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.getcwd()))
    ap.add_argument("--tests", nargs="+", default=["A_rel", "B_std", "C", FIVE_TEST], choices=list(NAMES))
    ap.add_argument("--out-dir", default=None, help="Where the tables go; default Results/reward_tests/.")
    args = ap.parse_args()
    raw = default_out()
    out_dir = args.out_dir or os.path.dirname(raw)
    os.makedirs(out_dir, exist_ok=True)
    curves, _ = load(args.root, v2_out("v2"))
    runs = load_runs(raw)
    parts = {}
    if {"B", "B_std"} & set(args.tests):
        res = b_diagnostics(args.root, runs, curves)
        if res is not None:
            name, md = res
            write_md(out_dir, name, md)
            if name == "B_DIAGNOSTICS":
                parts["B_DIAGNOSTICS"] = md
    for test in args.tests:
        res = score(test, runs, curves)
        if res is None:
            print(f"test {test}: no runs")
            continue
        complete, md, D = res
        name = FULL_NAMES.get(test, f"SUMMARY_{NAMES[test]}") if complete else f"SMOKE_{NAMES[test]}"
        write_md(out_dir, name, md)
        D.to_csv(os.path.join(out_dir, f"{name}_paired.csv"), index=False)
        if complete:
            parts[test] = md
    if all(key in parts for key, _ in SUMMARY_PARTS):
        write_md(out_dir, "SUMMARY_reward_tests", summary_md(parts))
    else:
        print("SUMMARY_reward_tests.md not written; complete parts: " + ", ".join(sorted(parts)))


if __name__ == "__main__":
    main()
