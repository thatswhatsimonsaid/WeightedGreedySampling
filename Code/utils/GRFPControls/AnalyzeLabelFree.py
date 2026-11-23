"""
Summary tables for the label-free same-state bandit (RunLabelFree.py).

Two starts, each scored as in SUMMARY_v2.md: trapezoidal area under the
held-out test-RMSE curve at 25% and 100% of the budget, % change vs passive,
paired 95% bootstrap CIs over seeds against the random arm, fixed w=0.75 and
the best fixed weight (lowest mean area among w in {0, 0.25, 0.5, 0.75, 1},
per dataset and budget, in hindsight), all on the same seeds.

  v2 start     ss_true_loo (ORACLE), ss_impute_loo, ss_plugin_loo and the
               oracle ss_true_test (same_state_oracle_std, five arms, from
               Results/reward_tests/raw/), against the v2 random arm and the
               September passive and fixed-weight runs; each variant is also
               paired with ss_true_test.
  valid start  ss_true_valid (ORACLE) and ss_impute_valid, which start with a
               seeded 10% of the pool labelled, against the random arm,
               passive and fixed weights rerun from the same start, over the
               remaining budget. Their pairing with ss_true_test (v2 start) is
               at equal label counts: the oracle's curve from round n_valid on
               (n_valid = validation points) against the variant's whole
               curve, same seeds and test set; the 25% budget is the first 25%
               of the valid start's rounds on both. The cost of the validation
               set is the same comparison for each comparator, valid start
               against its v2 run.

Also: the lock-in tables (most-pulled arm per seed, leader after the opening),
the proxy quality of each variant's d_k against the oracle d_k logged in the
same run (Spearman correlation across the five arms per round, median over
rounds and seeds; share of rounds whose argmax arm is the oracle's, chance
1/5; all rounds, first 25%, and rounds with five distinct candidates), and the
checks: the pulled arm's oracle refit against the next round's test RMSE, the
rewards against the standardized d_k, and the leave-one-out closed form
against a direct loop of sklearn refits on random rounds of ss_true_loo.

Output: Results/label_free/SUMMARY_label_free.md with every variant at 13
datasets x 100 seeds, SMOKE_label_free.md otherwise, the paired rows in a CSV
beside it. Tables only.

Usage (from the Code/ directory):
    python -m utils.GRFPControls.AnalyzeLabelFree [--loo-check 50] [--out-dir DIR]
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import glob
import os
import pickle
import random

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.linear_model import Ridge

from utils.Auxiliary.DataFrameUtils import get_features_and_target
from utils.GRFPControls import RunLabelFree as LF
from utils.GRFPControls import RunRewardTests as RT
from utils.GRFPControls.AnalyzeControlsV2 import FIXED, areas, fmt_pct, load, md_table, paired
from utils.GRFPControls.AnalyzeRewardTests import FIVE, arms_head, cell, most_pulled_section, n_early, share_cell
from utils.GRFPControls.ControlLoop import _load_dataset
from utils.GRFPControls.ControlProtocol import ControlTrainCandidateSplit, LearningCurveArea
from utils.GRFPControls.RunControlsV2 import DATASETS, N_SEEDS
from utils.GRFPControls.RunControlsV2 import default_out as v2_out
from utils.Selector.WiGS_MAB import ridge_hat, standardize

ORACLE = "ss_true_test (ORACLE)"
ORACLE_MATCHED = "ss_true_test (ORACLE), same label count"
BUDGETS = ("25", "100")
BEST = "best fixed weight"
LOO_LABELS = [ORACLE] + [LF.label(v) for v in ("ss_true_loo", "ss_impute_loo", "ss_plugin_loo")]
VALID_LABELS = [LF.label(v) for v in ("ss_true_valid", "ss_impute_valid")]
START = {"v2": {"random": "RandomArm (v2)", "passive": "Passive", "fixed": FIXED},
         "valid": {"random": "RandomArm (valid)", "passive": "Passive (valid)",
                   "fixed": [f + " (valid)" for f in FIXED]}}
COST_ROWS = [("Passive", "Passive", "Passive (valid)"), ("RandomArm", "RandomArm (v2)", "RandomArm (valid)")] + \
            [(f, f, f + " (valid)") for f in FIXED]


def load_runs(lf_raw):
    """The label-free runs, and the five-arm oracle runs on the same datasets and seeds."""
    runs = []
    for p in glob.glob(os.path.join(lf_raw, "*", "*.pkl")):
        with open(p, "rb") as fh:
            runs.append(pickle.load(fh))
    for d, s in sorted({(r["dataset"], r["seed"]) for r in runs}):
        p = RT.out_path(RT.default_out(), d, "same_state_oracle_std", s, FIVE)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                r = pickle.load(fh)
            r.update(run="ss_true_test", label=ORACLE, config="v2", validation_indices=[])
            runs.append(r)
    return runs


def common_seeds(by, labels):
    seeds = {}
    for d in DATASETS:
        sets = [{s for (dd, lb, s) in by if dd == d and lb == l} for l in labels]
        if sets and set.intersection(*sets):
            seeds[d] = sorted(set.intersection(*sets))
    return seeds


def proxy_arrays(r):
    """(variant's d_k, oracle d_k), rounds x arms; the oracle is its own proxy."""
    st = r["state"]
    if r["run"] == "ss_true_test":
        return st["same_state_d"], st["same_state_d"]
    return st["proxy_d_by_arm"], st["oracle_d"]


def spearman(P, O):
    """Spearman correlation across arms per round (average ranks for ties); NaN where either is constant."""
    rp, ro = rankdata(P, axis=1), rankdata(O, axis=1)
    rp, ro = rp - rp.mean(axis=1, keepdims=True), ro - ro.mean(axis=1, keepdims=True)
    den = np.sqrt((rp ** 2).sum(axis=1) * (ro ** 2).sum(axis=1))
    return np.where(den > 0, (rp * ro).sum(axis=1) / np.where(den > 0, den, 1.0), np.nan)


def same_argmax(P, O):
    """Share of the variant's tied maxima that are also oracle maxima (1 or 0 without ties)."""
    pm, om = P == P.max(axis=1, keepdims=True), O == O.max(axis=1, keepdims=True)
    return (pm & om).sum(axis=1) / pm.sum(axis=1)


### Standard tables for one start ###
def score_start(start, labels, by, comp_curves, matched=None):
    """
    Tables for one start. `by` maps (dataset, label, seed) to a run; `comp_curves` maps (dataset, comparator,
    seed) to a test curve. `matched` (valid start) maps (dataset, seed) to the oracle's curve and n_valid.
    """
    comp = START[start]
    seeds = common_seeds(by, labels)
    present = list(seeds)
    cur = {k: v for k, v in comp_curves.items() if k[0] in seeds and k[2] in seeds[k[0]]
           and k[1] in (comp["random"], comp["passive"], *comp["fixed"])}
    for d in present:
        for ref in (comp["random"], comp["passive"], *comp["fixed"]):
            missing = [s for s in seeds[d] if (d, ref, s) not in cur]
            if missing:
                raise SystemExit(f"{d}: no {ref} curve for seeds {missing}")
        for lb in labels:
            for s in seeds[d]:
                cur[(d, lb, s)] = by[(d, lb, s)]["curves"]["test"]
    A = areas(cur)
    W = {(d, b): A[A.dataset == d].pivot_table(index="seed", columns="selector", values=f"area_{b}")
         for d in present for b in BUDGETS}
    if matched is not None:
        for d in present:
            ne = n_early(cur[(d, labels[0], seeds[d][0])])
            for b in BUDGETS:
                W[(d, b)][ORACLE_MATCHED] = [
                    LearningCurveArea(matched[(d, s)][0][matched[(d, s)][1]:][:None if b == "100" else ne])
                    for s in W[(d, b)].index]
    best = {(d, b): min(comp["fixed"], key=lambda f: W[(d, b)][f].mean()) for d in present for b in BUDGETS}
    oracle_ref = ORACLE_MATCHED if matched is not None else ORACLE
    refs = [comp["random"], comp["fixed"][3], BEST, oracle_ref]

    def ref_name(ref, d, b):
        return best[(d, b)] if ref == BEST else ref

    sections, detail = [], []
    rows = [[sel] + [fmt_pct(np.mean([paired(W[(d, b)], ref_name(sel, d, b), comp["passive"])["pct"]
                                      for d in present])) for b in BUDGETS]
            for sel in labels + refs[:3]]
    sections.append(f"### Change in area vs {comp['passive']}, mean over {len(present)} datasets\n\n"
                    + md_table(["Selector", "First 25%", "Full budget"], rows))

    rows = []
    for ref in refs:
        for lb in labels:
            if lb == ref or (ref == ORACLE and lb == ORACLE):
                continue
            c = {b: {"better": 0, "worse": 0, "tie": 0} for b in BUDGETS}
            for d in present:
                for b in BUDGETS:
                    r = paired(W[(d, b)], lb, ref_name(ref, d, b))
                    c[b][r["verdict"]] += 1
                    detail.append({"start": start, "selector": lb, "reference": ref,
                                   "reference_used": ref_name(ref, d, b), "dataset": d, "budget": b, **r})
            rows.append([lb, ref] + [f"{c[b]['better']} / {c[b]['worse']} / {c[b]['tie']}" for b in BUDGETS])
    sections.append("### Paired counts per dataset, 95% CI over seeds: better / worse / tie (better = lower area)\n\n"
                    + md_table(["Selector", "Reference", "First 25%", "Full budget"], rows))
    D = pd.DataFrame(detail)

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
        note = ("Equal label counts: the oracle's curve from round n_valid on against the variant's whole curve "
                "(see the top of the file).\n\n" if ref == ORACLE_MATCHED else "")
        sections.append(f"### Per dataset vs {ref} (% of reference area [95% CI])\n\n{note}" + md_table(head, rows))

    runs_of = {(d, lb): [by[(d, lb, s)] for s in seeds[d]] for d in present for lb in labels}
    sections.append(pulls_section(present, labels, runs_of, best))
    sections.append(most_pulled_section(present, labels, runs_of).replace("## ", "### ", 1))
    sections.append(leader_section(present, labels, runs_of))
    return seeds, sections, D, W, best


def pulls_section(present, labels, runs_of, best):
    rows = []
    for d in present:
        row = [d]
        for lb in labels:
            med = np.median([r["state"]["arm_counts"][-1] for r in runs_of[(d, lb)]], axis=0)
            row.append(" / ".join(f"{m:g}" for m in med) + f" (w={FIVE[int(np.argmax(med))]:g})")
        rows.append(row + [best[(d, "25")], best[(d, "100")]])
    return (f"### Median final pulls, {arms_head(FIVE)} (most-pulled arm)\n\n"
            + md_table(["Dataset"] + labels + ["Best fixed (25%)", "Best fixed (full)"], rows))


def leader_section(present, labels, runs_of):
    t0 = len(FIVE) - 1
    rows = []
    for d in present:
        row = [d]
        for lb in labels:
            same, last = [], []
            for r in runs_of[(d, lb)]:
                lead = np.argmax(r["state"]["arm_values"], axis=1)
                same.append(lead[t0] == np.argmax(r["state"]["arm_counts"][-1]))
                changes = np.flatnonzero(lead[1:] != lead[:-1])
                last.append(changes[-1] + 1 if len(changes) else 0)
            row.append(f"{np.mean(same):.2f} / {np.median(last):g}")
        rows.append(row)
    return ("### Leader after the opening\n\n"
            f"Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share "
            f"of seeds whose most-pulled arm is the leader at round {t0} (K - 1 with K = 5 arms, as in "
            "FULL_five_arm.md; every arm is credited from round 0) / median over seeds of the last round at which "
            "the leader changed.\n\n" + md_table(["Dataset"] + labels, rows))


### Proxy quality ###
def proxy_section(groups):
    """groups: [(present, labels, runs_of)] per start."""
    rows = []
    for present, labels, runs_of in groups:
        for d in present:
            for lb in labels:
                rs = runs_of[(d, lb)]
                rho, hit, early, dist = [], [], [], []
                for r in rs:
                    P, O = proxy_arrays(r)
                    rho.append(spearman(P, O))
                    hit.append(same_argmax(P, O))
                    early.append(np.arange(len(P)) < n_early(r["curves"]["test"]))
                    dist.append(np.asarray(r["state"]["candidates_distinct"], dtype=bool))
                rho, hit, early, dist = (np.concatenate(x) for x in (rho, hit, early, dist))
                cells = []
                for mask in (np.ones_like(dist), dist):
                    for sub in (mask, mask & early):
                        x = rho[sub]
                        cells.append(f"{np.nanmedian(x):.2f}" if np.isfinite(x).any() else "n/a")
                    for sub in (mask, mask & early):
                        cells.append(share_cell(hit[sub].sum(), int(sub.sum())))
                rows.append([d, lb, len(rs)] + cells + [f"{dist.mean():.2f}"])
    head = ["Dataset", "Variant", "Seeds", "Spearman, all rounds", "Spearman, first 25%", "Same argmax, all rounds",
            "Same argmax, first 25%", "Distinct: Spearman, all rounds", "Distinct: Spearman, first 25%",
            "Distinct: same argmax, all rounds", "Distinct: same argmax, first 25%", "Rounds with 5 distinct candidates"]
    return ("## Proxy quality: each variant's d_k against the oracle d_k of the same round\n\n"
            "Oracle d_k = held-out test-RMSE drop from adding arm k's candidate with its pool label, logged in every "
            "run after the choice (for ss_true_test it is the variant's own d_k). Spearman = correlation of the "
            "ranks across the five arms in one round (average ranks for ties; rounds where either is constant are "
            "skipped), median over rounds and seeds. Same argmax = share of rounds whose largest variant d_k is an "
            "oracle maximum (tied maxima share the round), Wilson 95% CI treating rounds as independent; chance "
            "1/5. Distinct = rounds where the five arms' candidates are all different. First 25% = the rounds "
            "areas() counts in the 25% budget.\n\n" + md_table(head, rows))


### Checks ###
def checks_section(runs, loo_n, lam):
    lines = []
    for v in LF.VARIANTS:
        rs = [r for r in runs if r["run"] == v]
        if not rs:
            continue
        eq = tot = tied = 0
        worst = 0.0
        for r in rs:
            st, c = r["state"], r["curves"]["test"]
            n = len(st["arm_pulled"])
            eq += int((st["oracle_rmse_by_arm"][np.arange(n), st["arm_pulled"]] == c[1:n + 1]).sum())
            tot += n
            tied += int(st["ucb_tied"].sum())
            z = np.stack([standardize(x) for x in st["proxy_d_by_arm"]])
            worst = max(worst, float(np.max(np.abs(z - st["rewards_by_arm"]))))
        lines.append(f"{LF.label(v)}: pulled arm's oracle refit equal to the next round's test RMSE on {eq} / {tot} "
                     f"rounds; rewards equal to the standardized d_k to {worst:.1e}; arm chosen among tied means on "
                     f"{tied} / {tot} rounds (round 0, w=0.5 by convention, included).")
    res = loo_check(runs, loo_n, lam)
    if res:
        lines.append(res)
    return "## Checks\n\n" + "\n".join(f"- {x}" for x in lines)


def loo_check(runs, n_checks, lam, seed=17):
    """Closed-form LOO RMSE (before, and after each arm's candidate) against a direct loop of sklearn refits."""
    rs = sorted([r for r in runs if r["run"] == "ss_true_loo"], key=lambda r: (r["dataset"], r["seed"]))
    if not rs or n_checks <= 0:
        return None
    sizes = np.array([len(r["state"]["arm_pulled"]) for r in rs])
    flat = np.sort(np.random.default_rng(seed).choice(sizes.sum(), size=min(n_checks, sizes.sum()), replace=False))
    which = np.searchsorted(np.cumsum(sizes), flat, side="right")
    worst_abs = worst_rel = worst_log = 0.0
    for j in np.unique(which):
        r = rs[j]
        st = r["state"]
        random.seed(r["seed"])
        np.random.seed(r["seed"])
        df_Train, df_Candidate, _ = ControlTrainCandidateSplit(_load_dataset(r["dataset"]), RT.CANDIDATE_PROPORTION)
        if len(df_Train) != r["n_initial_train"]:
            raise SystemExit(f"{r['dataset']} seed {r['seed']}: rebuilt split does not match the run")
        for i in flat[which == j] - np.concatenate([[0], np.cumsum(sizes)])[j]:
            queries = st["candidates_by_arm"][np.arange(i), st["arm_pulled"][:i]]
            X, y = (a.values.astype(float) for a in
                    get_features_and_target(pd.concat([df_Train, df_Candidate.loc[queries]]), "Y"))
            n = len(X)
            sets = [(X, y)] + [(np.vstack([X, df_Candidate.loc[q].drop("Y").values.astype(float)]),
                                np.append(y, df_Candidate.loc[q, "Y"])) for q in st["candidates_by_arm"][i]]
            logged = [st["proxy_before"][i]] + list(st["proxy_after_by_arm"][i])
            for (Xa, ya), lg in zip(sets, logged):
                f, omh, _ = ridge_hat(Xa, ya, lam)
                closed = np.sqrt(np.mean(((ya[:n] - f[:n]) / omh[:n]) ** 2))
                resid = [ya[k] - Ridge(alpha=lam).fit(np.delete(Xa, k, 0), np.delete(ya, k)).predict(Xa[k:k + 1])[0]
                         for k in range(n)]
                direct = np.sqrt(np.mean(np.square(resid)))
                worst_abs = max(worst_abs, abs(closed - direct))
                worst_rel = max(worst_rel, abs(closed - direct) / direct)
                worst_log = max(worst_log, abs(closed - lg))
    return (f"Leave-one-out closed form against a direct loop of sklearn Ridge refits on {len(flat)} random rounds of "
            f"ss_true_loo (the error before and after each of the five candidates, {6 * len(flat)} values): largest "
            f"difference {worst_abs:.1e} ({worst_rel:.1e} relative), {'within' if worst_abs < 1e-8 else 'NOT within'} "
            f"1e-8; logged values against the closed form recomputed from the rebuilt labelled set: {worst_log:.1e}.")


### Cost of the validation set ###
def cost_section(seeds, v2_curves, valid_curves, n_valid):
    cur_v2 = {k: v for k, v in v2_curves.items() if k[0] in seeds and k[2] in seeds[k[0]]
              and k[1] in [c[1] for c in COST_ROWS]}
    cur_va = {k: v for k, v in valid_curves.items() if k[0] in seeds and k[2] in seeds[k[0]]}
    A2, Av = areas(cur_v2), areas(cur_va)
    detail, rows = [], []
    for name, v2_name, va_name in COST_ROWS:
        pct = {}
        for tag, A, sel, pas in (("v2", A2, v2_name, "Passive"), ("valid", Av, va_name, "Passive (valid)")):
            for b in BUDGETS:
                pct[(tag, b)] = ("—" if name == "Passive" else fmt_pct(np.mean([
                    paired(A[A.dataset == d].pivot_table(index="seed", columns="selector", values=f"area_{b}"),
                           sel, pas)["pct"] for d in seeds])))
        c = {b: {"better": 0, "worse": 0, "tie": 0} for b in BUDGETS}
        m = {b: [] for b in BUDGETS}
        for d in seeds:
            ne = n_early(cur_va[(d, va_name, seeds[d][0])])
            for b in BUDGETS:
                cut = slice(None) if b == "100" else slice(0, ne)
                wide = pd.DataFrame({
                    va_name: [LearningCurveArea(cur_va[(d, va_name, s)][cut]) for s in seeds[d]],
                    v2_name + ", v2 start": [LearningCurveArea(v2_curves[(d, v2_name, s)][n_valid[(d, s)]:][cut])
                                             for s in seeds[d]]}, index=seeds[d])
                r = paired(wide, va_name, v2_name + ", v2 start")
                c[b][r["verdict"]] += 1
                m[b].append(r["pct"])
                detail.append({"start": "valid vs v2", "selector": va_name, "reference": v2_name + ", v2 start",
                               "reference_used": v2_name, "dataset": d, "budget": b, **r})
        rows.append([name] + [pct[("v2", b)] for b in BUDGETS] + [pct[("valid", b)] for b in BUDGETS]
                    + [fmt_pct(np.mean(m[b])) for b in BUDGETS]
                    + [f"{c[b]['better']} / {c[b]['worse']} / {c[b]['tie']}" for b in BUDGETS])
    head = ["Comparator", "v2 start: vs passive, 25%", "v2 start: vs passive, full", "Valid start: vs passive, 25%",
            "Valid start: vs passive, full", "Valid vs v2 start, same label count: mean %, 25%",
            "Same label count: mean %, full", "Same label count: better / worse / tie, 25%",
            "Same label count: better / worse / tie, full"]
    return ("### Comparators from the v2 start and from the valid start\n\n"
            "Each comparator's % change in area vs passive from its own start (v2: the v2 random arm and the "
            "September runs; valid: the reruns), mean over datasets, on the seeds scored below; then the valid-start "
            "run against the same selector's v2 run at equal label counts (the v2 curve from round n_valid on, "
            "first 25% = the valid start's 25% budget), mean over datasets of the paired % and the per-dataset "
            "verdicts (better = lower area with the validation set).\n\n" + md_table(head, rows)), pd.DataFrame(detail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.getcwd()))
    ap.add_argument("--loo-check", type=int, default=50, help="Random ss_true_loo rounds for the LOO check.")
    ap.add_argument("--out-dir", default=None, help="Where the tables go; default Results/label_free/.")
    args = ap.parse_args()
    raw = LF.default_out()
    out_dir = args.out_dir or os.path.dirname(raw)
    os.makedirs(out_dir, exist_ok=True)
    curves, _ = load(args.root, v2_out("v2"))
    runs = load_runs(raw)
    by = {(r["dataset"], r["label"], r["seed"]): r for r in runs}
    valid_curves = {(r["dataset"], r["label"], r["seed"]): r["curves"]["test"] for r in runs if r["run"] in LF.COMPARATORS}

    parts, details, groups, heads = [], [], [], []
    loo_labels = [lb for lb in LOO_LABELS if any(k[1] == lb for k in by)]
    valid_labels = [lb for lb in VALID_LABELS if any(k[1] == lb for k in by)]
    complete = True
    if len(loo_labels) > 1:
        seeds, secs, D, _, _ = score_start("v2", loo_labels, by, curves)
        complete &= len(loo_labels) == len(LOO_LABELS) and len(seeds) == len(DATASETS) and all(
            len(v) == N_SEEDS for v in seeds.values())
        heads.append(("v2 start", seeds))
        parts.append("## v2 start: leave-one-out variants and the oracle\n\n" + "\n\n".join(secs))
        details.append(D)
        groups.append((list(seeds), loo_labels, {(d, lb): [by[(d, lb, s)] for s in seeds[d]]
                                                 for d in seeds for lb in loo_labels}))
    if valid_labels:
        vseeds = common_seeds(by, valid_labels)
        matched = {}
        for d in vseeds:
            for s in vseeds[d]:
                o = by.get((d, ORACLE, s))
                if o is None:
                    raise SystemExit(f"{d} seed {s}: no ss_true_test run for the equal-label-count pairing")
                nv = {len(by[(d, lb, s)]["validation_indices"]) for lb in valid_labels}
                if len(nv) != 1 or len(o["curves"]["test"]) - nv.pop() != len(by[(d, valid_labels[0], s)]["curves"]["test"]):
                    raise SystemExit(f"{d} seed {s}: validation sets or curve lengths do not line up")
                matched[(d, s)] = (o["curves"]["test"], len(by[(d, valid_labels[0], s)]["validation_indices"]))
        seeds, secs, D, _, _ = score_start("valid", valid_labels, by, valid_curves, matched)
        complete &= len(valid_labels) == len(VALID_LABELS) and len(seeds) == len(DATASETS) and all(
            len(v) == N_SEEDS for v in seeds.values())
        cost, Dc = cost_section(seeds, curves, valid_curves, {k: v[1] for k, v in matched.items()})
        heads.append(("valid start", seeds))
        parts.append("## Valid start: 10% of the pool labelled at round 0\n\n" + cost + "\n\n" + "\n\n".join(secs))
        details += [D, Dc]
        groups.append((list(seeds), valid_labels, {(d, lb): [by[(d, lb, s)] for s in seeds[d]]
                                                   for d in seeds for lb in valid_labels}))
    if not parts:
        raise SystemExit("no label-free runs")

    name = "SUMMARY_label_free" if complete else "SMOKE_label_free"
    head = ("# Same-state bandit without the oracle: label-free and budgeted estimates of the per-arm error drop\n\n"
            "Five arms {0, 0.25, 0.5, 0.75, 1}, full information, d_k standardized across arms per round, no forced "
            "opening (as same_state_oracle_std, five arms = ss_true_test); only d_k differs. ORACLE = the candidate's "
            "pool label or the held-out test set enters the reward. "
            + " ".join(f"{t}: datasets {', '.join(s)}; seeds per dataset "
                       + ", ".join(f"{d} {len(v)}" for d, v in s.items()) + "." for t, s in heads)
            + " The v2 start is paired with the v2 random arm and the September passive and fixed-weight runs; the "
            "valid start with the same comparators rerun from it (random arm over the v2 arms {0.25, 0.5, 0.75}).\n\n")
    md = (head + checks_section(runs, args.loo_check, RT.LAMBDA) + "\n\n" + proxy_section(groups) + "\n\n"
          + "\n\n".join(parts) + "\n")
    path = os.path.join(out_dir, f"{name}.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(md)
    pd.concat(details).to_csv(os.path.join(out_dir, f"{name}_paired.csv"), index=False)
    print(md)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
