"""
Tables for the held-out evaluation set (RunHeldout.py).

Each variant scores d_k on n_h held-out points of the v2 pool, labelled at
round 0 and never trained on, so its run has n_h fewer rounds than the v2 run
on the same seed. Two pairings with the v2 comparators on the same seeds, none
rerun: passive, the v2 random arm, fixed w in {0, 0.25, 0.5, 0.75, 1} (the
September runs) and the oracle ss_true_test (same_state_oracle_std, five
arms, from Results/reward_tests/raw/):

  equal labels       the variant's round t (n_0 + n_h + t labels, n_h of them
                     held out) against the comparator's round t + n_h
                     (n_0 + n_h + t labels): its curve from round n_h on;
  same round index   the variant's round t against the comparator's round t,
                     which has n_h fewer labels: the held-out labels not
                     charged.

Each is scored as in SUMMARY_v2.md over the variant's rounds: trapezoidal
area under the held-out test-RMSE curve at 25% and 100% of them, % change vs
passive, paired 95% bootstrap CIs over seeds against passive, the random arm,
fixed w=0.75, the best fixed weight (lowest mean area in hindsight per
dataset, budget, held-out share and pairing) and ss_true_test.

Also: the checks (held-out points in neither the labelled set nor the pool,
checked by the loop every round, and among no arm's candidates; the pulled
arm's oracle refit against the next round's test RMSE; rewards against the
standardized d_k; the logged held-out errors of the ho_true runs against
sklearn refits on random rounds; the median Spearman of the ho_true d_k
against the test d_k), the proxy quality of each variant's d_k against the
oracle d_k logged in the same run, and the lock-in tables.

Output: Results/heldout/SUMMARY_heldout.md with every variant at 13 datasets
x 100 seeds, SMOKE_heldout.md otherwise, the paired rows in a CSV beside it.
Tables only.

Usage (from the Code/ directory):
    python -m utils.GRFPControls.AnalyzeHeldout [--holdout-check 50] [--out-dir DIR]
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import glob
import os
import pickle
import random

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from utils.Auxiliary.DataFrameUtils import get_features_and_target
from utils.GRFPControls import RunHeldout as HO
from utils.GRFPControls import RunRewardTests as RT
from utils.GRFPControls.AnalyzeControlsV2 import FIXED, fmt_pct, load, md_table, paired
from utils.GRFPControls.AnalyzeLabelFree import leader_section, proxy_arrays, proxy_section, spearman
from utils.GRFPControls.AnalyzeRewardTests import FIVE, cell, most_pulled_section, n_early
from utils.GRFPControls.ControlLoop import _load_dataset
from utils.GRFPControls.ControlProtocol import ControlTrainCandidateSplit, LearningCurveArea
from utils.GRFPControls.RunControlsV2 import DATASETS, N_SEEDS
from utils.GRFPControls.RunControlsV2 import default_out as v2_out
from utils.Selector.WiGS_MAB import standardize

ORACLE = "ss_true_test (ORACLE)"
PASSIVE, RANDOM, W75, BEST = "Passive", "RandomArm (v2)", "Fixed w=0.75", "best fixed weight"
COMPARATORS = [PASSIVE, RANDOM, *FIXED, ORACLE]
REFS = [PASSIVE, RANDOM, W75, BEST, ORACLE]
BUDGETS = ("25", "100")
PAIRINGS = {
    "equal": ("Equal label counts",
              "Each comparator's round t + n_h against the variant's round t: both have n_0 + n_h + t labels (n_h of "
              "the variant's held out), so the comparator's v2 curve is taken from round n_h on. 25% and full = the "
              "first 25% and all of the variant's rounds."),
    "index": ("Same round index (held-out labels not charged)",
              "Each comparator's round t against the variant's round t: the comparator has n_h fewer labels at every "
              "round, so this pairing leaves out the cost of the held-out labels. 25% and full = the first 25% and "
              "all of the variant's rounds."),
}
RUN_OF = {HO.label(r): r for r in HO.VARIANTS}


def share_of(lb):
    return HO.VARIANTS[RUN_OF[lb]]["holdout"]


def load_oracle(pairs):
    """The five-arm same_state_oracle_std runs (ss_true_test) on the given (dataset, seed) pairs."""
    out = {}
    for d, s in sorted(pairs):
        p = RT.out_path(RT.default_out(), d, "same_state_oracle_std", s, FIVE)
        if not os.path.exists(p):
            raise SystemExit(f"{d} seed {s}: no ss_true_test run at {p}")
        with open(p, "rb") as fh:
            r = pickle.load(fh)
        r.update(run="ss_true_test", label=ORACLE)
        out[(d, s)] = r
    return out


### Areas under one pairing ###
def wide(rs, comp, pairing):
    """Per budget, seeds x (variant, comparators) areas over the variant's rounds, for one (dataset, variant)."""
    rows = {b: {} for b in BUDGETS}
    for r in rs:
        cv, nh, s = r["curves"]["test"], r["n_holdout"], r["seed"]
        ne = n_early(cv)
        cols = {"variant": cv}
        for name in COMPARATORS:
            c = comp[(r["dataset"], name, s)]
            if len(c) - nh != len(cv):
                raise SystemExit(f"{r['dataset']} seed {s}: {name} curve ({len(c)} rounds) does not line up with "
                                 f"{r['label']} ({len(cv)} rounds + {nh} held out)")
            cols[name] = c[nh:] if pairing == "equal" else c[:len(cv)]
        for b in BUDGETS:
            cut = slice(None) if b == "100" else slice(0, ne)
            rows[b][s] = {k: LearningCurveArea(x[cut]) for k, x in cols.items()}
    return {b: pd.DataFrame.from_dict(rows[b], orient="index").sort_index() for b in BUDGETS}


def score(pairing, present, labels, by, comp):
    """Standard tables for one pairing; `by` maps (dataset, label) to runs sorted by seed."""
    title, note = PAIRINGS[pairing]
    shares = sorted({share_of(lb) for lb in labels})
    first = {h: next(lb for lb in labels if share_of(lb) == h) for h in shares}
    W, best, detail = {}, {}, []
    for lb in labels:
        for d in present:
            w = wide(by[(d, lb)], comp, pairing)
            for b in BUDGETS:
                W[(lb, d, b)] = w[b]
                best[(lb, d, b)] = min(FIXED, key=lambda f: w[b][f].mean())
                for ref in REFS:
                    used = best[(lb, d, b)] if ref == BEST else ref
                    detail.append({"pairing": pairing, "selector": lb, "reference": ref, "reference_used": used,
                                   "dataset": d, "budget": b, **paired(w[b], "variant", used)})
    D = pd.DataFrame(detail)

    def vs_passive(lb, sel, b):
        return fmt_pct(np.mean([paired(W[(lb, d, b)], best[(lb, d, b)] if sel == BEST else sel, PASSIVE)["pct"]
                                for d in present]))

    rows = []
    for name, pick in (("ho_true_* (ORACLE)", "true"), ("ho_impute_*", "impute")):
        row = [name]
        for h in shares:
            lb = next((x for x in labels if share_of(x) == h and HO.VARIANTS[RUN_OF[x]]["proxy_label"] == pick), None)
            row += [vs_passive(lb, "variant", b) if lb else "n/a" for b in BUDGETS]
        rows.append(row)
    for sel in (ORACLE, RANDOM, W75, BEST):
        rows.append([sel] + [vs_passive(first[h], sel, b) for h in shares for b in BUDGETS])
    head = ["Selector"] + [f"h={h:.0%}: {'first 25%' if b == '25' else 'full budget'}" for h in shares for b in BUDGETS]
    sections = [f"### Change in area vs {PASSIVE}, mean over {len(present)} datasets\n\n" + md_table(head, rows)]

    rows = []
    for lb in labels:
        for ref in REFS:
            sub = D[(D.selector == lb) & (D.reference == ref)]
            rows.append([lb, ref] + [" / ".join(str(int((sub[sub.budget == b].verdict == v).sum()))
                                               for v in ("better", "worse", "tie")) for b in BUDGETS])
    sections.append("### Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)\n\n"
                    + md_table(["Selector", "Reference", "First 25%", "Full budget"], rows))

    for ref in REFS:
        rows = []
        for d in present:
            row = [d]
            if ref == BEST:
                row += [f"{best[(first[h], d, '25')].replace('Fixed ', '')} / "
                        f"{best[(first[h], d, '100')].replace('Fixed ', '')}" for h in shares]
            for lb in labels:
                for b in BUDGETS:
                    row.append(cell(D[(D.selector == lb) & (D.reference == ref) & (D.dataset == d)
                                      & (D.budget == b)].iloc[0]))
            rows.append(row)
        head = (["Dataset"] + ([f"Best fixed, h={h:.0%} (25% / full)" for h in shares] if ref == BEST else [])
                + [f"{lb}, {'25%' if b == '25' else 'full'}" for lb in labels for b in BUDGETS])
        sections.append(f"### Per dataset vs {ref} (% of reference area [95% CI])\n\n" + md_table(head, rows))
    return f"## {title}\n\n{note}\n\n" + "\n\n".join(sections), D


### Checks ###
def checks_section(runs, present, labels, by, n_checks, lam):
    lines = []
    for run in HO.VARIANTS:
        rs = [r for r in runs if r["run"] == run]
        if not rs:
            continue
        eq = tot = tied = checked = rounds = leaks = 0
        worst = 0.0
        for r in rs:
            st, c = r["state"], r["curves"]["test"]
            n = len(st["arm_pulled"])
            eq += int((st["oracle_rmse_by_arm"][np.arange(n), st["arm_pulled"]] == c[1:n + 1]).sum())
            tot += n
            tied += int(st["ucb_tied"].sum())
            z = np.stack([standardize(x) for x in st["proxy_d_by_arm"]])
            worst = max(worst, float(np.max(np.abs(z - st["rewards_by_arm"]))))
            checked += int(r["holdout_rounds_checked"])
            rounds += int(r["n_rounds"])
            leaks += len(set(np.asarray(r["holdout_indices"]).tolist())
                         & set(np.asarray(st["candidates_by_arm"]).ravel().tolist()))
        lines.append(f"{HO.label(run)}: held-out points in neither the labelled set nor the pool on {checked} / {rounds} "
                     f"rounds (checked by the loop every round; a violation stops the run); held-out points among "
                     f"any arm's candidates: {leaks}; pulled arm's oracle refit equal to the next round's test RMSE "
                     f"on {eq} / {tot} rounds; rewards equal to the standardized d_k to {worst:.1e}; arm chosen "
                     f"among tied means on {tied} / {tot} rounds (round 0, w=0.5 by convention, included).")
    res = holdout_check(runs, n_checks, lam)
    if res:
        lines.append(res)
    for lb in [x for x in labels if HO.is_oracle(RUN_OF[x])]:
        parts = []
        for d in present:
            rho, dist = [], []
            for r in by[(d, lb)]:
                P, O = proxy_arrays(r)
                rho.append(spearman(P, O))
                dist.append(np.asarray(r["state"]["candidates_distinct"], dtype=bool))
            rho, dist = np.concatenate(rho), np.concatenate(dist)
            parts.append(f"{d} {np.nanmedian(rho):.2f} / {np.nanmedian(rho[dist]):.2f}")
        lines.append(f"{lb}: median Spearman of the held-out d_k against the test d_k, across the five arms per "
                     f"round (all rounds / rounds with five distinct candidates): " + "; ".join(parts) + ".")
    return "## Checks\n\n" + "\n".join(f"- {x}" for x in lines)


def holdout_check(runs, n_checks, lam, seed=17):
    """Logged held-out errors (before, and after each arm's candidate) against sklearn Ridge refits."""
    rs = sorted([r for r in runs if r["oracle"]], key=lambda r: (r["dataset"], r["run"], r["seed"]))
    if not rs or n_checks <= 0:
        return None
    sizes = np.array([len(r["state"]["arm_pulled"]) for r in rs])
    flat = np.sort(np.random.default_rng(seed).choice(sizes.sum(), size=min(n_checks, sizes.sum()), replace=False))
    which = np.searchsorted(np.cumsum(sizes), flat, side="right")
    worst = worst_rel = 0.0
    for j in np.unique(which):
        r = rs[j]
        st = r["state"]
        random.seed(r["seed"])
        np.random.seed(r["seed"])
        df_Train, df_Candidate, _ = ControlTrainCandidateSplit(_load_dataset(r["dataset"]), RT.CANDIDATE_PROPORTION)
        if len(df_Train) != r["n_initial_train"]:
            raise SystemExit(f"{r['dataset']} seed {r['seed']}: rebuilt split does not match the run")
        Xh, yh = (a.values.astype(float) for a in get_features_and_target(df_Candidate.loc[r["holdout_indices"]], "Y"))
        for i in flat[which == j] - np.concatenate([[0], np.cumsum(sizes)])[j]:
            queries = st["candidates_by_arm"][np.arange(i), st["arm_pulled"][:i]]
            X, y = (a.values.astype(float) for a in
                    get_features_and_target(pd.concat([df_Train, df_Candidate.loc[queries]]), "Y"))
            sets = [(X, y)] + [(np.vstack([X, df_Candidate.loc[[q]].drop(columns="Y").values.astype(float)]),
                                np.append(y, df_Candidate.loc[q, "Y"])) for q in st["candidates_by_arm"][i]]
            logged = [st["proxy_before"][i]] + list(st["proxy_after_by_arm"][i])
            for (Xa, ya), lg in zip(sets, logged):
                direct = np.sqrt(np.mean((yh - Ridge(alpha=lam).fit(Xa, ya).predict(Xh)) ** 2))
                worst = max(worst, abs(lg - direct))
                worst_rel = max(worst_rel, abs(lg - direct) / direct)
    return (f"Held-out errors logged by the ho_true runs against sklearn Ridge refits on the rebuilt labelled set, "
            f"scored on the held-out points, on {len(flat)} random rounds (the error before and after each of the five "
            f"candidates, {6 * len(flat)} values): largest difference {worst:.1e} ({worst_rel:.1e} relative), "
            f"{'within' if worst < 1e-8 else 'NOT within'} 1e-8.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.getcwd()))
    ap.add_argument("--holdout-check", type=int, default=50, help="Random ho_true rounds for the sklearn check.")
    ap.add_argument("--out-dir", default=None, help="Where the tables go; default Results/heldout/.")
    args = ap.parse_args()
    raw = HO.default_out()
    out_dir = args.out_dir or os.path.dirname(raw)
    os.makedirs(out_dir, exist_ok=True)
    runs = []
    for p in glob.glob(os.path.join(raw, "*", "*.pkl")):
        with open(p, "rb") as fh:
            runs.append(pickle.load(fh))
    if not runs:
        raise SystemExit("no held-out runs")

    labels = [HO.label(v) for v in HO.VARIANTS if any(r["run"] == v for r in runs)]
    have = {(r["dataset"], r["label"], r["seed"]) for r in runs}
    present = [d for d in DATASETS if all(any(k[0] == d and k[1] == lb for k in have) for lb in labels)]
    seeds = {d: sorted(set.intersection(*[{k[2] for k in have if k[0] == d and k[1] == lb} for lb in labels]))
             for d in present}
    by = {(d, lb): sorted([r for r in runs if r["dataset"] == d and r["label"] == lb and r["seed"] in seeds[d]],
                          key=lambda r: r["seed"]) for d in present for lb in labels}
    oracle = load_oracle({(d, s) for d in present for s in seeds[d]})
    curves, _ = load(args.root, v2_out("v2"))
    comp = {k: v for k, v in curves.items() if k[0] in seeds and k[2] in seeds[k[0]] and k[1] in COMPARATORS}
    comp.update({(d, ORACLE, s): r["curves"]["test"] for (d, s), r in oracle.items()})
    missing = [(d, c, s) for d in present for s in seeds[d] for c in COMPARATORS if (d, c, s) not in comp]
    if missing:
        raise SystemExit(f"missing comparator curves, e.g. {missing[:3]}")
    complete = (len(labels) == len(HO.VARIANTS) and len(present) == len(DATASETS)
                and all(len(v) == N_SEEDS for v in seeds.values()))

    shares = sorted({share_of(lb) for lb in labels})
    nh = {}
    for (d, lb), rs in by.items():
        nh.setdefault((d, share_of(lb)), set()).update(r["n_holdout"] for r in rs)
    nh_txt = ", ".join(f"{d} " + " / ".join("-".join(str(x) for x in sorted(nh[(d, h)])) for h in shares)
                       for d in present)
    head = ("# Held-out validation set as the evaluation set\n\n"
            "Five arms {0, 0.25, 0.5, 0.75, 1}, full information, d_k standardized across arms per round, no forced "
            "opening, as ss_true_test (same_state_oracle_std, five arms); only d_k differs: the RMSE on n_h held-out "
            "points before less after adding arm k's candidate, refit on the labelled set only. The held-out points "
            "are round(h * pool) points of the v2 pool labelled at round 0 (seeded; on a seed the 5% points are among "
            "the 10% points), in neither the labelled set nor the pool at any round; the initial labelled set is "
            "v2's, and a run has n_h fewer rounds than the v2 run on its seed. ORACLE = the candidate's pool label "
            "(ho_true_*) or the held-out test set (ss_true_test) enters the reward. "
            f"Datasets: {', '.join(present)}; seeds per dataset: "
            + ", ".join(f"{d} {len(seeds[d])}" for d in present)
            + f". Held-out points n_h ({' / '.join(f'h={h:.0%}' for h in shares)}): {nh_txt}. Comparators, not "
            "rerun, on the same seeds: the v2 random arm, the September passive and fixed-weight runs, and "
            "ss_true_test.\n\n")

    runs_of = dict(by)
    runs_of.update({(d, ORACLE): [oracle[(d, s)] for s in seeds[d]] for d in present})
    lock_labels = [ORACLE] + labels
    parts, details = [], []
    for pairing in PAIRINGS:
        sec, D = score(pairing, present, labels, by, comp)
        parts.append(sec)
        details.append(D)
    lock = ("## Lock-in\n\n" + most_pulled_section(present, lock_labels, runs_of).replace("## ", "### ", 1)
            + "\n\n" + leader_section(present, lock_labels, runs_of))
    md = (head + checks_section(runs, present, labels, by, args.holdout_check, RT.LAMBDA) + "\n\n"
          + proxy_section([(present, lock_labels, runs_of)]) + "\n\n" + "\n\n".join(parts) + "\n\n" + lock + "\n")
    name = "SUMMARY_heldout" if complete else "SMOKE_heldout"
    path = os.path.join(out_dir, f"{name}.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(md)
    pd.concat(details).to_csv(os.path.join(out_dir, f"{name}_paired.csv"), index=False)
    print(md)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
