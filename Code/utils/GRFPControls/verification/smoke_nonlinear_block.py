"""
Checks for the nonlinear-learner and block-reward test (RunNonlinearBlock.py), before the smoke runs.

  1. defaults unchanged: the v2 MAB and random arm, same_state_oracle_std (five arms), the proxy v5 iw_true,
     rand_boot and ctrl_eps, the label-free ss_impute_valid and the held-out ho_true_05 rerun bit-for-bit
     against their stored pickles;
  2. ForestPredictor: out-of-bag predictions equal the mean of the trees that leave a point out (NaN where none
     does); n_jobs and oob_score do not change the fitted forest's predictions;
  3. rf_boot_test: the logged errors after each arm's candidate equal direct refits (labelled set rebuilt from
     the run, the logged trees' predictions as labels, test RMSE);
  4. rf_boot_rand and rf_boot_iw: the logged error before equals the out-of-bag error over the rebuilt
     evaluation points, recomputed from the trees; pool labels set to NaN change nothing (bootstrap labels never
     read them);
  5. AssertNoTestAccess: short runs of every non-ORACLE variant pass with it on; block_test with it on stops;
  6. blocks: every credited block has exactly 10 arm-chosen queries, blocks are contiguous, and E_start / E_end
     of block_rand equal direct sklearn leave-one-out refits on the rebuilt labelled set; the block_test
     baseline equals the mean v2 random-arm test curve; the block_rand baseline equals direct refits.

Writes its lines to Results/nonlinear_block/verification.txt (the SMOKE tables quote the count). Exits non-zero
on any failure.

Usage (from the Code/ directory):
    python -m utils.GRFPControls.verification.smoke_nonlinear_block --data bodyfat --seeds 2
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import glob
import os
import pickle
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from utils.Auxiliary.DataFrameUtils import get_features_and_target
from utils.GRFPControls import RunControlsV2 as V2
from utils.GRFPControls import RunHeldout as HO
from utils.GRFPControls import RunLabelFree as LF
from utils.GRFPControls import RunNonlinearBlock as NB
from utils.GRFPControls import RunProxyV5 as P5
from utils.GRFPControls import RunRewardTests as RT
from utils.GRFPControls.ControlLoop import RunControlIteration
from utils.GRFPControls.ControlProtocol import ControlTestSetError
from utils.GRFPControls.ForestPredictor import ForestPredictor, oob, oob_counts
from utils.GRFPControls.verification.smoke_label_free import FAILS, check, same_record, split

LINES = []


def note(ok, msg):
    check(ok, msg)
    LINES.append(("PASS" if ok else "FAIL") + "  " + msg)


def short(run, d, s, it, **over):
    params = NB.selector_params(run, d, NB.default_out()) if run.startswith("block") else dict(NB.RUNS[run][2])
    kw = dict(NB.run_kwargs(run), **over)
    return RunControlIteration(DataFileInput=d, Seed=s, SelectorType=NB.RUNS[run][1], selector_params=params,
                               MaxIterations=it, **kw)


def labelled_at(df_Train, df_Candidate, selected, k):
    """Labelled set after the first k queries."""
    return pd.concat([df_Train, df_Candidate.loc[list(selected[:k])]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="bodyfat")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--v5-ref", default=None,
                    help="Proxy v5 runs of the same dataset and seeds made with the code before this change; the "
                         "stored v5 pickles came from the cluster, which matches the laptop to ~1e-11 only.")
    args = ap.parse_args()
    d, seeds = args.data, list(range(args.seeds))

    ### 1. Defaults unchanged ###
    with tempfile.TemporaryDirectory() as tmp:
        for s in seeds:
            for lab, stem in (("MAB (std)", "MAB_std"), ("RandomArm (v2)", "RandomArm_v2")):
                with open(os.path.join(V2.default_out(), d, f"{stem}__seed{s:03d}.pkl"), "rb") as fh:
                    old = pickle.load(fh)
                p, _ = V2.run_one(d, lab, s, tmp)
                with open(p, "rb") as fh:
                    note(same_record(old, pickle.load(fh)), f"1. {lab} seed {s} reruns bit-for-bit")
            v = "same_state_oracle_std"
            with open(RT.out_path(RT.default_out(), d, v, s, LF.FIVE), "rb") as fh:
                old = pickle.load(fh)
            p, _ = RT.run_one(d, v, s, tmp, RT.baselines(d, [v]), LF.FIVE)
            with open(p, "rb") as fh:
                note(same_record(old, pickle.load(fh)), f"1. {v} (five arms) seed {s} reruns bit-for-bit")
            for mod, run in ((P5, "iw_true"), (P5, "rand_boot"), (P5, "ctrl_eps"), (LF, "ss_impute_valid"),
                             (HO, "ho_true_05")):
                ref = args.v5_ref if (mod is P5 and args.v5_ref) else mod.default_out()
                with open(mod.out_path(ref, d, run, s), "rb") as fh:
                    old = pickle.load(fh)
                p, _ = mod.run_one(d, run, s, tmp)
                with open(p, "rb") as fh:
                    what = ("against a rerun with the code before this change" if ref is args.v5_ref
                            else "against the stored pickle")
                    note(same_record(old, pickle.load(fh)), f"1. {run} seed {s} reruns bit-for-bit {what}")

    ### 2. Forest learner ###
    rng = np.random.default_rng(0)
    worst, nan_ok = 0.0, True
    for n in (2, 3, 5, 40):
        X, y = rng.normal(size=(n, 4)), rng.normal(size=n)
        f = ForestPredictor(7).new_fit(X, y)
        cnt = oob_counts(f, n)
        P = np.array([t.predict(X.astype(np.float32)) for t in f.estimators_])
        from sklearn.ensemble._forest import _generate_unsampled_indices, _get_n_samples_bootstrap
        mask = np.zeros((len(f.estimators_), n), dtype=bool)
        for i, t in enumerate(f.estimators_):
            mask[i, _generate_unsampled_indices(t.random_state, n, _get_n_samples_bootstrap(n, None))] = True
        manual = np.where(cnt > 0, (P * mask).sum(axis=0) / np.maximum(cnt, 1), np.nan)
        got = oob(f, n)
        nan_ok &= bool(np.array_equal(np.isnan(got), cnt == 0))
        ok = cnt > 0
        worst = max(worst, float(np.max(np.abs(got[ok] - manual[ok]))) if ok.any() else 0.0)
    note(worst < 1e-12 and nan_ok, f"2. out-of-bag predictions equal the mean over the trees that leave the point out "
                                   f"(max difference {worst:.1e}), NaN exactly where no tree does")
    X, y = rng.normal(size=(60, 5)), rng.normal(size=60)
    Xt = rng.normal(size=(30, 5))
    a = ForestPredictor(3).new_fit(X, y).predict(Xt)
    b = RandomForestRegressor(n_estimators=100, random_state=3, n_jobs=1).fit(X, y).predict(Xt)
    c = RandomForestRegressor(n_estimators=100, random_state=3, n_jobs=-1).fit(X, y).predict(Xt)
    note(np.array_equal(a, b) and np.max(np.abs(a - c)) < 1e-12,
         f"2. the forest's predictions equal RandomForestRegressor(random_state=seed, oob_score=False)'s exactly with "
         f"n_jobs=1, and with n_jobs=-1 to {np.max(np.abs(a - c)):.1e} (threads change the summation order)")

    s = seeds[0]
    df_Train, df_Candidate, df_Test = split(d, s)

    ### 3. rf_boot_test against direct refits ###
    out = short("rf_boot_test", d, s, 8)
    st = out["SelectorStateHistory"]
    sel = out["SelectedObservationHistory"]
    worst = 0.0
    for t in (0, 3, 7):
        L = labelled_at(df_Train, df_Candidate, sel, t)
        Xl, yl = get_features_and_target(L, "Y")
        cur = ForestPredictor(s)
        cur.fit(Xl, yl)
        trees = st[t]["boot_trees"].astype(int)
        for k, q in enumerate(st[t]["candidates_by_arm"]):
            xq = df_Candidate.loc[[q]].drop(columns="Y").values.astype(float)
            labs = [cur.model.estimators_[b].predict(xq)[0] for b in trees]
            errs = []
            for lab in labs:
                m = ForestPredictor(s)
                m.fit(np.vstack([Xl.values, xq]), np.append(yl.values, lab))
                errs.append(ControlTestSetError(InputModel=m, df_Test=df_Test)["RMSE"])
            worst = max(worst, abs(np.mean(errs) - st[t]["proxy_after_by_arm"][k]))
    note(worst < 1e-12, f"3. rf_boot_test seed {s}: logged errors after each arm's candidate equal direct refits "
                        f"(max difference {worst:.1e})")

    ### 4. rf_boot_rand / rf_boot_iw: error before, and no pool labels ###
    for run in ("rf_boot_rand", "rf_boot_iw"):
        out = short(run, d, s, 12)
        st = out["SelectorStateHistory"]
        sel = out["SelectedObservationHistory"]
        n0 = len(df_Train)
        evalp, w = list(df_Train.index), {i: 1.0 for i in df_Train.index}
        worst = 0.0
        for t in range(len(st)):
            L = labelled_at(df_Train, df_Candidate, sel, t)
            Xl, yl = get_features_and_target(L, "Y")
            cur = ForestPredictor(s)
            cur.fit(Xl, yl)
            p = cur.oob_prediction()
            if run == "rf_boot_rand":
                rows = L.index.get_indexer(evalp)
                wt = np.ones(len(rows))
            else:
                rows = np.arange(len(L))
                wt = np.array([w[i] for i in L.index])
            ok = np.isfinite(p[rows])
            e = (yl.values[rows] - p[rows]) ** 2
            before = np.sqrt(np.sum(wt[ok] * e[ok]) / np.sum(wt[ok]))
            worst = max(worst, abs(before - st[t]["proxy_before"]))
            q = sel[t]
            if run == "rf_boot_rand" and st[t]["eps_round"]:
                evalp.append(q)
            if run == "rf_boot_iw":
                w[q] = 1.0 / (st[t]["pool_size"] * st[t]["queried_q"][0])
        note(worst < 1e-12, f"4. {run} seed {s}: logged error before equals the out-of-bag error over the rebuilt "
                            f"evaluation points (max difference {worst:.1e}, {len(st)} rounds)")
        from utils.Selector.WiGS_MAB import WiGS_MAB_Selector
        m = ForestPredictor(s)
        m.fit(*get_features_and_target(df_Train, "Y"))
        res = []
        for blind in (False, True):
            sel_ = WiGS_MAB_Selector(Seed=s, **NB.RUNS[run][2])
            cand = df_Candidate.copy()
            if blind:
                cand["Y"] = np.nan
            r_ = [sel_.select(df_Candidate=cand, Model=m, df_Train=df_Train, current_rmse=np.nan) for _ in range(2)]
            res.append((r_, [x["proxy_d_by_arm"] for x in sel_.state_history]))
        same = res[0][0] == res[1][0] and all(np.array_equal(a_, b_) for a_, b_ in zip(res[0][1], res[1][1]))
        note(same and all(np.isfinite(x).all() for x in res[1][1]),
             f"4. {run}: pool labels set to NaN change nothing (d_k finite)")

    ### 5. Test-set access ###
    for run in [r for r in NB.RUNS if not NB.is_oracle(r) and r != "randarm_eps"]:
        try:
            o = short(run, d, s, 15)
            ok = o["TestReads"]["selector"] == 0
        except RuntimeError:
            ok = False
        note(ok, f"5. {run}: 15 rounds with AssertNoTestAccess, selector-path test reads 0")
    try:
        short("block_test", d, s, 5, AssertNoTestAccess=True)
        fired = False
    except RuntimeError:
        fired = True
    note(fired, "5. AssertNoTestAccess stops block_test (whose reward reads the test set)")

    ### 6. Blocks ###
    for run in ("block_test", "block_rand"):
        out = short(run, d, s, 120)
        blocks, st = out["SelectorFinalCredits"], out["SelectorStateHistory"]
        closed = [b for b in blocks if b["complete"]]
        sizes = all(b["n_arm"] == NB.BLOCK for b in closed)
        contig = all(blocks[i + 1]["t_start"] == blocks[i]["t_end"] for i in range(len(closed)))
        per_round = pd.Series([x["block"] for x in st if not x["eps_round"]]).value_counts()
        rounds_ok = all(per_round[b["block"]] == NB.BLOCK for b in closed)
        note(sizes and contig and rounds_ok, f"6. {run} seed {s}, 120 rounds: {len(closed)} closed blocks of "
                                             f"{NB.BLOCK} arm-chosen queries each, contiguous")
        if run == "block_rand":
            sel = out["SelectedObservationHistory"]
            worst = 0.0
            for b in closed[:4]:
                pts = list(df_Train.index) + [sel[t] for t in range(b["t_start"]) if st[t]["eps_round"]]
                for t, key in ((b["t_start"], "E_start"), (b["t_end"], "E_end")):
                    L = labelled_at(df_Train, df_Candidate, sel, t)
                    Xl, yl = (a.values.astype(float) for a in get_features_and_target(L, "Y"))
                    rows = L.index.get_indexer(pts)
                    e = [yl[i] - Ridge(alpha=RT.LAMBDA).fit(np.delete(Xl, i, 0), np.delete(yl, i)).predict(Xl[i:i + 1])[0]
                         for i in rows]
                    worst = max(worst, abs(np.sqrt(np.mean(np.square(e))) - b[key]))
            note(worst < 1e-8, f"6. block_rand seed {s}: E_start / E_end of the first blocks equal sklearn LOO refits "
                               f"over the block's evaluation points (max difference {worst:.1e})")
    tb = NB.TestBlockBaseline(d)
    curves = []
    for p in glob.glob(os.path.join(V2.default_out(), d, "RandomArm_v2__seed*.pkl")):
        with open(p, "rb") as fh:
            curves.append(pickle.load(fh)["curves"]["test"])
    mean = np.mean(curves, axis=0)
    note(len(curves) == 100 and abs(tb(10, 30) - (mean[10] - mean[30])) < 1e-12,
         f"6. block_test baseline (10, 30) equals the mean v2 random-arm test drop over {len(curves)} runs")
    rb = NB.RandBlockBaseline(d, NB.default_out())
    direct, worst = [], 0.0
    for i, (Xr, yr, n0, eps) in enumerate(rb.runs[:3]):
        rows = list(range(n0)) + [n0 + r for r in np.flatnonzero(eps[:20])]
        E = []
        for t in (20, 40):
            Xs, ys = Xr[:n0 + t], yr[:n0 + t]
            e = [ys[j] - Ridge(alpha=RT.LAMBDA).fit(np.delete(Xs, j, 0), np.delete(ys, j)).predict(Xs[j:j + 1])[0]
                 for j in rows]
            E.append(np.sqrt(np.mean(np.square(e))))
        direct.append(E[0] - E[1])
        worst = max(worst, abs(direct[-1] - (rb._E(i, 20, 20) - rb._E(i, 40, 20))))
    note(worst < 1e-8, f"6. block_rand baseline: per-run drops (20, 40) equal sklearn LOO refits (3 runs, max "
                       f"difference {worst:.1e}), {len(rb.runs)} runs in the baseline")

    print(f"\n{len(FAILS)} failure(s)")
    out_dir = os.path.dirname(NB.default_out())
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "verification.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"smoke_nonlinear_block --data {d} --seeds {args.seeds}: {len(LINES) - len(FAILS)} / {len(LINES)} "
                 f"checks pass\n" + "\n".join(LINES) + "\n")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
