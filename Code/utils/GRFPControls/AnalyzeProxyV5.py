"""
Tables for the proxy tests v5 (RunProxyV5.py).

Every curve is put on the label axis (total labels, n_0 to n_0 + pool): a
"full" run adds several labels in a full-label round, and its test RMSE is
carried forward through them (the labels are charged before they help); the
other variants add one label per round. The comparators are the existing v2
and five-arm curves on the same seeds, not rerun: passive, the v2 random arm,
fixed w in {0, 0.25, 0.5, 0.75, 1} (the September runs) and ss_true_test
(same_state_oracle_std, five arms, Results/reward_tests/raw/). Scored as in
SUMMARY_v2.md: trapezoidal area under the test-RMSE curve at 25% and 100% of
the budget, % change vs passive, paired 95% bootstrap CIs over seeds against
passive, the random arm, fixed w=0.75, the best fixed weight (in hindsight per
dataset and budget) and ss_true_test.

Also: the checks (selector-path test-set reads; the pulled arm's oracle refit
against the next round's test RMSE on the rounds whose query is that
candidate alone; rewards against the standardized d_k; labels charged per
full-label round and in total; importance weights rebuilt from the logged
draw probabilities; evaluation points of "rand" rebuilt from the eps rounds),
the proxy quality of each variant's d_k against the oracle d_k logged in the
same run, the lock-in tables, and the evaluation-set diagnostics (largest
normalized weight and ESS for the softmax query, evaluation points for the
eps query).

Output: Results/proxy_v5/SUMMARY_proxy_v5.md with every variant at 13 datasets
x 100 seeds, SMOKE_proxy_v5.md otherwise, the paired rows in a CSV beside it.
Tables only.

Usage (from the Code/ directory):
    python -m utils.GRFPControls.AnalyzeProxyV5 [--out-dir DIR]
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import glob
import os
import pickle

import numpy as np
import pandas as pd

from utils.GRFPControls import RunProxyV5 as P5
from utils.GRFPControls import RunRewardTests as RT
from utils.GRFPControls.AnalyzeControlsV2 import FIXED, fmt_pct, load, md_table, paired
from utils.GRFPControls.AnalyzeLabelFree import same_argmax, spearman
from utils.GRFPControls.AnalyzeRewardTests import FIVE, cell, most_pulled_section, n_early, share_cell
from utils.GRFPControls.ControlProtocol import LearningCurveArea
from utils.GRFPControls.RunControlsV2 import DATASETS, N_SEEDS
from utils.GRFPControls.RunControlsV2 import default_out as v2_out
from utils.Selector.WiGS_MAB import standardize

ORACLE = "ss_true_test (ORACLE)"
PASSIVE, RANDOM, W75, BEST = "Passive", "RandomArm (v2)", "Fixed w=0.75", "best fixed weight"
COMPARATORS = [PASSIVE, RANDOM, *FIXED, ORACLE]
REFS = [RANDOM, W75, BEST, ORACLE]
BUDGETS = ("25", "100")
LEADER_ROUND = 10


### Curves and logs ###
def label_curve(r):
    """Test RMSE at each total label count n_0 .. n_0 + pool; carried forward through multi-label rounds."""
    c, k = r["curves"]["test"], r["labels_per_round"]
    out = np.repeat(c[:len(k)], k)
    return np.append(out, c[len(k)])


def labels_before(r):
    """Labels in the labelled set at each round, before its queries."""
    return r["n_initial_train"] + np.concatenate([[0], np.cumsum(r["labels_per_round"])[:-1]])


def proxy_pair(r):
    st = r["state"]
    return (st["same_state_d"] if r["run"].startswith("ctrl_") else st["proxy_d_by_arm"]), st["oracle_d"]


def rebuild_weights(st, n0):
    """Largest normalized weight and ESS per round rebuilt from the logged q; (max difference, min q)."""
    w = [1.0] * n0
    worst, qmin = 0.0, np.inf
    for t in range(len(st["iteration"])):
        a = np.asarray(w)
        worst = max(worst, abs(a.max() / a.sum() - st["iw_max_w"][t]), abs(a.sum() ** 2 / (a ** 2).sum() - st["iw_ess"][t]))
        q = st["queried_q"][t][:int(st["n_queried"][t])]
        qmin = min(qmin, float(np.min(q)))
        w += list(1.0 / (st["pool_size"][t] * q))
    return worst, qmin


def rebuild_flags(st, n0):
    """Rounds whose logged evaluation-point count is not n_0 + the eps rounds before it."""
    eps = np.asarray(st["eps_round"], dtype=bool)
    expect = n0 + np.concatenate([[0], np.cumsum(eps)[:-1]])
    one = np.all(np.asarray(st["n_queried"])[eps] == 1)
    return int((np.asarray(st["n_eval"]) != expect).sum()), bool(one), int(n0 + eps.sum())


### Checks ###
def checks_section(by, present, labels, pool):
    lines = []
    for run in P5.VARIANTS:
        lb = P5.label(run)
        if lb not in labels:
            continue
        rs = [r for d in present for r in by[(d, lb)]]
        sel_reads = sum(r["test_reads"]["selector"] for r in rs)
        log_reads = sum(r["test_reads"]["oracle_log"] for r in rs)
        eq = tot = 0
        worst_rw = 0.0
        full_bad = full_n = total_bad = 0
        for r in rs:
            st, c = r["state"], r["curves"]["test"]
            n = len(st["arm_pulled"])
            pulled = st["candidates_by_arm"][np.arange(n), st["arm_pulled"]].astype(float)
            alone = (st["n_queried"] == 1) & (st["queried"][:, 0] == pulled)
            eq += int((st["oracle_rmse_by_arm"][np.arange(n), st["arm_pulled"]] == c[1:n + 1])[alone].sum())
            tot += int(alone.sum())
            d = proxy_pair(r)[0]
            scored = np.isfinite(d).all(axis=1)
            if scored.any():
                z = np.stack([standardize(x) for x in d[scored]])
                worst_rw = max(worst_rw, float(np.max(np.abs(z - st["rewards_by_arm"][scored]))))
            if run.endswith("_full"):
                fr = np.asarray(st["full_round"], dtype=bool)
                distinct = np.array([len(set(x)) for x in st["candidates_by_arm"]])
                full_n += int(fr.sum())
                full_bad += int((r["labels_per_round"][fr] != distinct[fr]).sum()
                                + (r["labels_per_round"][~fr] != 1).sum())
            total_bad += int(r["labels_per_round"].sum() != pool[r["dataset"]])
        line = (f"{lb}: selector-path test-set reads {sel_reads}"
                + ("" if P5.is_oracle(run) else " (run with AssertNoTestAccess, which stops a run at the first read)")
                + f", oracle-logging reads {log_reads}; pulled arm's oracle refit equal to the next round's test RMSE "
                  f"on {eq} / {tot} rounds whose query is that candidate alone; rewards equal to the standardized "
                  f"d_k on the scored rounds to {worst_rw:.1e}; runs whose labels do not total the budget: {total_bad}")
        if run.endswith("_full"):
            line += (f"; {full_n} full-label rounds, rounds whose labels charged differ from the distinct candidates "
                     f"(full-label rounds) or from 1 (other rounds): {full_bad}")
        if P5.VARIANTS[run]["query_mode"] == "softmax":
            res = [rebuild_weights(r["state"], r["n_initial_train"]) for r in rs]
            line += (f"; weights rebuilt from the logged q: largest difference in the largest normalized weight or "
                     f"the ESS {max(x[0] for x in res):.1e}, smallest q {min(x[1] for x in res):.2e} (all > 0: "
                     f"{min(x[1] for x in res) > 0})")
        else:
            res = [rebuild_flags(r["state"], r["n_initial_train"]) for r in rs]
            line += (f"; evaluation points rebuilt as the initial points plus the eps-round queries: rounds that "
                     f"differ {sum(x[0] for x in res)}, eps rounds with one query each: {all(x[1] for x in res)}")
        lines.append(line + ".")
    for lb in [P5.label("iw_true"), P5.label("rand_true")]:
        if lb in labels:
            med = {d: np.nanmedian(np.concatenate([spearman(*proxy_pair(r)) for r in by[(d, lb)]])) for d in present}
            low = [d for d in present if med[d] <= 0.1]
            lines.append(f"Early-stop check, {lb}: median Spearman against the oracle d_k, all rounds: "
                         + "; ".join(f"{d} {med[d]:.2f}" for d in present)
                         + f"; datasets at or below 0.1: {len(low)} / {len(present)}.")
    return "## Checks\n\n" + "\n".join(f"- {x}" for x in lines)


### Proxy quality ###
def proxy_section(by, present, labels):
    rows = []
    for d in present:
        for lb in labels:
            rho, hit, early, dist, scored = [], [], [], [], []
            for r in by[(d, lb)]:
                Pd, Od = proxy_pair(r)
                ok = np.isfinite(Pd).all(axis=1)
                rho.append(np.where(ok, spearman(np.nan_to_num(Pd), Od), np.nan))
                hit.append(np.where(ok, same_argmax(np.nan_to_num(Pd), Od), np.nan))
                early.append(labels_before(r) - r["n_initial_train"] < n_early(label_curve(r)) - 1)
                dist.append(np.asarray(r["state"]["candidates_distinct"], dtype=bool))
                scored.append(ok)
            rho, hit, early, dist, scored = (np.concatenate(x) for x in (rho, hit, early, dist, scored))
            cells = []
            for sub in (scored, scored & early, scored & dist):
                cells.append(f"{np.nanmedian(rho[sub]):.2f}" if np.isfinite(rho[sub]).any() else "n/a")
                cells.append(share_cell(np.nansum(hit[sub]), int(sub.sum())))
            which = "full-label rounds" if lb.split(" ")[0].endswith("_full") else "all rounds"
            rows.append([d, lb, len(by[(d, lb)]), which] + cells)
    head = ["Dataset", "Variant", "Seeds", "Scored rounds", "Spearman", "Best-arm agreement",
            "Spearman, first 25%", "Best-arm agreement, first 25%", "Spearman, 5 distinct candidates",
            "Best-arm agreement, 5 distinct candidates"]
    return ("## Proxy quality: each variant's d_k against the oracle d_k of the same round\n\n"
            "Oracle d_k = test-RMSE drop from adding arm k's candidate with its pool label, logged every round after "
            "the choice (for ctrl_* it is the variant's own d_k). Scored rounds = the rounds with a d_k (for *_full, "
            "the full-label rounds only). Spearman = correlation of the ranks across the five arms in one round "
            "(average ranks for ties; rounds where either is constant are skipped), median over rounds and seeds. "
            "Best-arm agreement = share of rounds whose largest variant d_k is an oracle maximum (tied maxima share "
            "the round), Wilson 95% CI treating rounds as independent; chance 1/5. First 25% = rounds that start "
            "within the first 25% of the label budget.\n\n" + md_table(head, rows))


### Scoring at equal labels ###
def score(present, labels, by, comp):
    W, best, detail = {}, {}, []
    for d in present:
        seeds = [r["seed"] for r in by[(d, labels[0])]]
        cols = {}
        for lb in labels:
            for r in by[(d, lb)]:
                cols.setdefault(lb, {})[r["seed"]] = label_curve(r)
        for name in COMPARATORS:
            cols[name] = {s: comp[(d, name, s)] for s in seeds}
        T = {len(c) for v in cols.values() for c in v.values()}
        if len(T) != 1:
            raise SystemExit(f"{d}: curves on the label axis differ in length: {sorted(T)}")
        ne = n_early(next(iter(cols[PASSIVE].values())))
        for b in BUDGETS:
            cut = slice(None) if b == "100" else slice(0, ne)
            W[(d, b)] = pd.DataFrame({k: {s: LearningCurveArea(c[cut]) for s, c in v.items()} for k, v in cols.items()})
            best[(d, b)] = min(FIXED, key=lambda f: W[(d, b)][f].mean())
            for lb in labels:
                for ref in [PASSIVE] + REFS:
                    used = best[(d, b)] if ref == BEST else ref
                    detail.append({"selector": lb, "reference": ref, "reference_used": used, "dataset": d,
                                   "budget": b, **paired(W[(d, b)], lb, used)})
    D = pd.DataFrame(detail)

    def vs_passive(sel, b):
        return fmt_pct(np.mean([paired(W[(d, b)], best[(d, b)] if sel == BEST else sel, PASSIVE)["pct"]
                                for d in present]))
    sections = [f"### Change in area vs {PASSIVE}, mean over {len(present)} datasets\n\n"
                + md_table(["Selector", "First 25%", "Full budget"],
                           [[s] + [vs_passive(s, b) for b in BUDGETS] for s in labels + [ORACLE, RANDOM, W75, BEST]])]
    rows = []
    for lb in labels:
        for ref in REFS:
            sub = D[(D.selector == lb) & (D.reference == ref)]
            rows.append([lb, ref] + [" / ".join(str(int((sub[sub.budget == b].verdict == v).sum()))
                                               for v in ("better", "tie", "worse")) for b in BUDGETS])
    sections.append("### Paired counts per dataset, 95% CI over seeds: better / tie / worse (better = lower area)\n\n"
                    + md_table(["Selector", "Reference", "First 25%", "Full budget"], rows))
    for ref in [PASSIVE] + REFS:
        rows = []
        for d in present:
            row = [d] + ([best[(d, "25")].replace("Fixed ", ""), best[(d, "100")].replace("Fixed ", "")]
                         if ref == BEST else [])
            for lb in labels:
                for b in BUDGETS:
                    row.append(cell(D[(D.selector == lb) & (D.reference == ref) & (D.dataset == d)
                                      & (D.budget == b)].iloc[0]))
            rows.append(row)
        head = (["Dataset"] + (["Best fixed (25%)", "Best fixed (full)"] if ref == BEST else [])
                + [f"{lb}, {'25%' if b == '25' else 'full'}" for lb in labels for b in BUDGETS])
        sections.append(f"### Per dataset vs {ref} (% of reference area [95% CI])\n\n" + md_table(head, rows))
    return ("## Equal labels: area under the test-RMSE curve\n\n"
            "Every curve on the total-label axis (n_0 to n_0 + pool); 25% and full = the first 25% and all of the "
            "budget, the same label counts for every selector.\n\n" + "\n\n".join(sections)), D


### Lock-in and evaluation-set diagnostics ###
def leader_section(present, labels, runs_of):
    rows = []
    for d in present:
        row = [d]
        for lb in labels:
            same, last = [], []
            for r in runs_of[(d, lb)]:
                lead = np.argmax(r["state"]["arm_values"], axis=1)
                same.append(lead[LEADER_ROUND] == np.argmax(r["state"]["arm_counts"][-1]))
                changes = np.flatnonzero(lead[1:] != lead[:-1])
                last.append(changes[-1] + 1 if len(changes) else 0)
            row.append(f"{np.mean(same):.2f} / {np.median(last):g}")
        rows.append(row)
    return ("### Leader after round 10\n\n"
            f"Leader at round t = argmax of the arm means logged at round t (ties to the lower weight). Cell: share of "
            f"seeds whose most-pulled arm is the leader at round {LEADER_ROUND} / median over seeds of the last round "
            "at which the leader changed.\n\n" + md_table(["Dataset"] + labels, rows))


def diagnostics_section(by, present, labels, pool):
    soft = [lb for lb in labels if P5.VARIANTS[lb.split(" ")[0]]["query_mode"] == "softmax"]
    eps = [lb for lb in labels if P5.VARIANTS[lb.split(" ")[0]]["query_mode"] == "eps"]
    rows = []
    for d in present:
        row = [d]
        for lb in soft:
            mw = np.concatenate([r["state"]["iw_max_w"] for r in by[(d, lb)]])
            ess = np.concatenate([r["state"]["iw_ess"] / r["state"]["n_labelled"] for r in by[(d, lb)]])
            row.append(f"{np.median(mw):.3f} / {np.percentile(mw, 90):.3f} / {np.median(ess):.2f}")
        rows.append(row)
    out = ("### Softmax query: importance weights\n\n"
           "Cell: median / 90th percentile of the largest normalized weight max w_i / sum w_i, and median ESS "
           "(sum w_i)^2 / sum w_i^2 as a fraction of the labelled-set size, over rounds and seeds.\n\n"
           + md_table(["Dataset"] + soft, rows))
    rows = []
    for d in present:
        row = [d, pool[d]]
        for lb in eps:
            at25, at100 = [], []
            for r in by[(d, lb)]:
                st = r["state"]
                used = labels_before(r) - r["n_initial_train"]
                t25 = int(np.searchsorted(used, n_early(label_curve(r)) - 1, side="right")) - 1
                at25.append(st["n_eval"][max(t25, 0)])
                at100.append(r["n_initial_train"] + int(np.sum(st["eps_round"])))
            row.append(f"{np.median(at25):g} / {np.median(at100):g}")
        rows.append(row)
    out += ("\n\n### Eps query: evaluation points\n\n"
            "Cell: median over seeds of the evaluation points (initial points plus eps-round queries) at 25% and at "
            "100% of the budget.\n\n" + md_table(["Dataset", "Pool"] + eps, rows))
    return out


# Logged fields no table here reads; dropped on load so a full sweep (~2.6 GB of
# pickles) fits in memory. The pickles on disk are not changed.
UNUSED_STATE = ("boot_mean_by_arm", "boot_sd_by_arm", "bonus", "credit_counts", "proxy_after_by_arm", "w_x",
                "sigma_hat", "reward", "proxy_before", "current_rmse", "cv_was_nan", "ucb_tied")


def load_slim(path):
    with open(path, "rb") as fh:
        r = pickle.load(fh)
    for k in UNUSED_STATE:
        r["state"].pop(k, None)
    for k in ("selected", "run_kwargs"):
        r.pop(k, None)
    r["curves"] = {"test": r["curves"]["test"]}
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.dirname(os.getcwd()))
    ap.add_argument("--out-dir", default=None, help="Where the tables go; default Results/proxy_v5/.")
    args = ap.parse_args()
    raw = P5.default_out()
    out_dir = args.out_dir or os.path.dirname(raw)
    os.makedirs(out_dir, exist_ok=True)
    runs = []
    for p in glob.glob(os.path.join(raw, "*", "*.pkl")):
        runs.append(load_slim(p))
    if not runs:
        raise SystemExit("no v5 runs")
    labels = [P5.label(v) for v in P5.VARIANTS if any(r["run"] == v for r in runs)]
    have = {(r["dataset"], r["label"], r["seed"]) for r in runs}
    present = [d for d in DATASETS if all(any(k[0] == d and k[1] == lb for k in have) for lb in labels)]
    seeds = {d: sorted(set.intersection(*[{k[2] for k in have if k[0] == d and k[1] == lb} for lb in labels]))
             for d in present}
    by = {(d, lb): sorted([r for r in runs if r["dataset"] == d and r["label"] == lb and r["seed"] in seeds[d]],
                          key=lambda r: r["seed"]) for d in present for lb in labels}
    oracle = {}
    for d in present:
        for s in seeds[d]:
            p = RT.out_path(RT.default_out(), d, "same_state_oracle_std", s, FIVE)
            if not os.path.exists(p):
                raise SystemExit(f"{d} seed {s}: no ss_true_test run at {p}")
            oracle[(d, s)] = load_slim(p)
    curves, _ = load(args.root, v2_out("v2"))
    comp = {k: v for k, v in curves.items() if k[0] in seeds and k[2] in seeds[k[0]] and k[1] in COMPARATORS}
    comp.update({(d, ORACLE, s): r["curves"]["test"] for (d, s), r in oracle.items()})
    missing = [(d, c, s) for d in present for s in seeds[d] for c in COMPARATORS if (d, c, s) not in comp]
    if missing:
        raise SystemExit(f"missing comparator curves, e.g. {missing[:3]}")
    pool = {d: len(comp[(d, PASSIVE, seeds[d][0])]) - 1 for d in present}
    complete = (len(labels) == len(P5.VARIANTS) and len(present) == len(DATASETS)
                and all(len(v) == N_SEEDS for v in seeds.values()))

    runs_of = dict(by)
    for (d, s), r in oracle.items():
        runs_of.setdefault((d, ORACLE), []).append(r)
    sec, D = score(present, labels, by, comp)
    head = ("# Proxy tests v5: unbiased evaluation sets and non-model labels\n\n"
            "Five arms {0, 0.25, 0.5, 0.75, 1}, full information, d_k standardized across arms per round, no forced "
            "opening, as ss_true_test; d_k = LOO error before less after adding arm k's candidate, on the evaluation "
            f"set of the variant: iw = importance-weighted LOO over the labelled set with the softmax query (tau = "
            f"{P5.TAU:g}); rand = LOO over the initial points and the eps = {P5.EPS:g} random queries. Labels: true = "
            f"the pool label; boot = {P5.BOOT_DRAWS} bootstrap predictions; full = pool labels of every distinct "
            f"candidate bought on rounds 0, {P5.FULL_EVERY}, {2 * P5.FULL_EVERY}, ... (all charged). ctrl_softmax and "
            "ctrl_eps = ss_true_test with the softmax and eps queries. ORACLE = the pool label of an unlabelled "
            "candidate or the test set enters the reward. "
            f"Datasets: {', '.join(present)}; seeds per dataset: " + ", ".join(f"{d} {len(seeds[d])}" for d in present)
            + ". Comparators, not rerun, on the same seeds: the v2 random arm, the September passive and fixed-weight "
              "runs, and ss_true_test.\n\n")
    lock = ("## Lock-in\n\n"
            + most_pulled_section(present, [ORACLE] + labels, runs_of).replace("## ", "### ", 1) + "\n\n"
            + leader_section(present, [ORACLE] + labels, runs_of))
    md = (head + checks_section(by, present, labels, pool) + "\n\n" + proxy_section(by, present, labels) + "\n\n"
          + sec + "\n\n" + lock + "\n\n## Evaluation sets\n\n" + diagnostics_section(by, present, labels, pool) + "\n")
    name = "SUMMARY_proxy_v5" if complete else "SMOKE_proxy_v5"
    path = os.path.join(out_dir, f"{name}.md")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(md)
    D.to_csv(os.path.join(out_dir, f"{name}_paired.csv"), index=False)
    print(md)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
