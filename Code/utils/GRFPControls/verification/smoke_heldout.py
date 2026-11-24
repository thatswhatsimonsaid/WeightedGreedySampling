"""
Checks for the held-out evaluation set (RunHeldout.py), before any sweep.

  1. defaults unchanged: the v2 MAB and random arm, same_state_oracle_std
     (five arms) and the label-free ss_true_loo, ss_impute_valid and RandomArm
     (valid) rerun bit-for-bit against their stored pickles;
  2. the held-out draw: round(h * pool) points of the v2 pool, the same for
     both labels at a share, the 5% points among the 10% points, the initial
     labelled set v2's; a full run has pool - n_h queries, every round
     checked, and no held-out point among any arm's candidates;
  3. "impute" with proxy_eval="holdout" never reads pool labels: the same
     state with the pool labels set to NaN gives the same d_k, rewards and
     choice;
  4. the selector refuses proxy_eval="holdout" without held-out points, and a
     held-out set that overlaps the labelled set;
  5. short runs of every variant: rewards are the logged d_k standardized
     across arms, d_k = error before - error after, the pulled arm's oracle
     refit equals the next round's test RMSE, round 0 pulls w=0.5 and every
     later pull is an argmax of the previous round's arm means; for
     proxy_label="true" the logged errors equal sklearn Ridge refits on the
     rebuilt labelled set scored on the held-out points.

Exits non-zero on any failure.

Usage (from the Code/ directory):
    python -m utils.GRFPControls.verification.smoke_heldout --data concrete_slump --seeds 2
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import os
import pickle
import sys
import tempfile

import numpy as np
from sklearn.linear_model import Ridge

from utils.Auxiliary.DataFrameUtils import get_features_and_target
from utils.GRFPControls import RunControlsV2 as V2
from utils.GRFPControls import RunHeldout as HO
from utils.GRFPControls import RunLabelFree as LF
from utils.GRFPControls import RunRewardTests as RT
from utils.GRFPControls.ControlLoop import RunControlIteration
from utils.GRFPControls.verification.smoke_label_free import FAILS, check, same_record, split
from utils.Prediction.RidgeRegressionPredictor import RidgeRegressionPredictor
from utils.Selector.WiGS_MAB import WiGS_MAB_Selector, standardize


def rows_of(df):
    return df.drop(columns="Y").values.astype(float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="concrete_slump")
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    d, seeds = args.data, list(range(args.seeds))
    lam = RT.LAMBDA

    ### 1. Defaults unchanged ###
    with tempfile.TemporaryDirectory() as tmp:
        for s in seeds:
            for lab, stem in (("MAB (std)", "MAB_std"), ("RandomArm (v2)", "RandomArm_v2")):
                with open(os.path.join(V2.default_out(), d, f"{stem}__seed{s:03d}.pkl"), "rb") as fh:
                    old = pickle.load(fh)
                p, _ = V2.run_one(d, lab, s, tmp)
                with open(p, "rb") as fh:
                    check(same_record(old, pickle.load(fh)), f"1. {lab} seed {s} reruns bit-for-bit")
            v = "same_state_oracle_std"
            with open(RT.out_path(RT.default_out(), d, v, s, LF.FIVE), "rb") as fh:
                old = pickle.load(fh)
            p, _ = RT.run_one(d, v, s, tmp, RT.baselines(d, [v]), LF.FIVE)
            with open(p, "rb") as fh:
                check(same_record(old, pickle.load(fh)), f"1. {v} (five arms) seed {s} reruns bit-for-bit")
            for run in ("ss_true_loo", "ss_impute_valid", "RandomArm (valid)"):
                with open(LF.out_path(LF.default_out(), d, run, s), "rb") as fh:
                    old = pickle.load(fh)
                p, _ = LF.run_one(d, run, s, tmp)
                with open(p, "rb") as fh:
                    check(same_record(old, pickle.load(fh)), f"1. label-free {run} seed {s} reruns bit-for-bit")

    ### 2. The held-out draw ###
    for s in seeds:
        base = RunControlIteration(DataFileInput=d, Seed=s, SelectorType="PassiveLearningSelector",
                                   MaxIterations=0, **V2.RUN_KWARGS)
        df_Train, df_Candidate, _ = split(d, s)
        pool = len(df_Candidate)
        held = {}
        for run, v in HO.VARIANTS.items():
            out = RunControlIteration(DataFileInput=d, Seed=s, SelectorType="WiGS_MAB_Selector",
                                      selector_params=HO.selector_params(run), MaxIterations=0,
                                      **HO.run_kwargs(run))
            n_h = int(round(v["holdout"] * pool))
            ok = (out["InitialTrainIndices"] == base["InitialTrainIndices"] and len(out["HoldoutIndices"]) == n_h
                  and set(out["HoldoutIndices"]) <= set(df_Candidate.index) and out["HoldoutRoundsChecked"] == 1)
            check(ok, f"2. {run} seed {s}: {n_h} held-out points from the v2 pool of {pool}; v2's initial "
                      f"labelled set ({len(base['InitialTrainIndices'])} points)")
            held.setdefault(v["holdout"], []).append(list(out["HoldoutIndices"]))
        same = all(x == xs[0] for xs in held.values() for x in xs)
        nested = set(held[0.05][0]) <= set(held[0.10][0])
        check(same and nested, f"2. seed {s}: the same held-out points for both labels at a share; the 5% points "
                               f"among the 10% points")
    s, run = seeds[0], "ho_impute_05"
    out = RunControlIteration(DataFileInput=d, Seed=s, SelectorType="WiGS_MAB_Selector",
                              selector_params=HO.selector_params(run), **HO.run_kwargs(run))
    pool, n_h = len(split(d, s)[1]), len(out["HoldoutIndices"])
    cands = {q for x in out["SelectorStateHistory"] for q in x["candidates_by_arm"]}
    ok = (len(out["SelectedObservationHistory"]) == pool - n_h and out["n_rounds"] == pool - n_h + 1
          and out["HoldoutRoundsChecked"] == out["n_rounds"] and not cands & set(out["HoldoutIndices"]))
    check(ok, f"2. {run} seed {s}, full run: {len(out['SelectedObservationHistory'])} queries (pool {pool} less "
              f"{n_h} held out), {out['HoldoutRoundsChecked']} / {out['n_rounds']} rounds checked, no held-out "
              f"point among any arm's candidates")

    ### 3. Imputation never reads pool labels ###
    df_Train, df_Candidate, _ = split(d, 0)
    df_H = df_Candidate.iloc[:6]
    df_Candidate = df_Candidate.drop(df_H.index)
    m = RidgeRegressionPredictor(regularization=lam)
    m.fit(*get_features_and_target(df_Train, "Y"))
    outs = []
    for blind in (False, True):
        sel = WiGS_MAB_Selector(Seed=0, holdout_data=df_H, **dict(HO.BASE_PARAMS, proxy_label="impute"))
        cand = df_Candidate.copy()
        if blind:
            cand["Y"] = np.nan
        res = [sel.select(df_Candidate=cand, Model=m, df_Train=df_Train, current_rmse=np.nan) for _ in range(3)]
        outs.append((res, sel.state_history))
    (ra, sa), (rb, sb) = outs
    same = ra == rb and all(np.array_equal(x["proxy_d_by_arm"], y["proxy_d_by_arm"])
                            and np.array_equal(x["rewards_by_arm"], y["rewards_by_arm"]) for x, y in zip(sa, sb))
    finite = all(np.isfinite(x["proxy_d_by_arm"]).all() for x in sb)
    check(same and finite, "3. impute/holdout: pool labels set to NaN change nothing (d_k finite)")

    ### 4. Refusals ###
    try:
        WiGS_MAB_Selector(Seed=0, **dict(HO.BASE_PARAMS, proxy_label="true"))
        refused_none = False
    except ValueError:
        refused_none = True
    sel = WiGS_MAB_Selector(Seed=0, holdout_data=df_Train.iloc[:3], **dict(HO.BASE_PARAMS, proxy_label="true"))
    try:
        sel.select(df_Candidate=df_Candidate, Model=m, df_Train=df_Train, current_rmse=np.nan)
        refused_overlap = False
    except ValueError:
        refused_overlap = True
    check(refused_none and refused_overlap, f"4. refused: no held-out points {refused_none}, held-out points in the "
                                            f"labelled set {refused_overlap}")

    ### 5. Short runs of every variant ###
    for run, v in HO.VARIANTS.items():
        for s in seeds:
            out = RunControlIteration(DataFileInput=d, Seed=s, SelectorType="WiGS_MAB_Selector",
                                      selector_params=HO.selector_params(run), MaxIterations=12,
                                      **HO.run_kwargs(run))
            st = V2.columnar(out["SelectorStateHistory"])
            n, test = len(st["arm_pulled"]), np.asarray(out["Curves"]["test"]["RMSE"])
            rewards = np.allclose(st["rewards_by_arm"], np.stack([standardize(x) for x in st["proxy_d_by_arm"]]),
                                  rtol=0, atol=1e-12)
            drops = np.allclose(st["proxy_d_by_arm"], st["proxy_before"][:, None] - st["proxy_after_by_arm"],
                                rtol=0, atol=1e-12)
            refit = np.array_equal(st["oracle_rmse_by_arm"][np.arange(n), st["arm_pulled"]], test[1:n + 1])
            oracle_d = np.array_equal(st["oracle_d"], test[:n, None] - st["oracle_rmse_by_arm"])
            pulls = st["arm_pulled"][0] == 2 and all(
                st["arm_values"][t - 1][st["arm_pulled"][t]] == st["arm_values"][t - 1].max() or st["ucb_tied"][t]
                for t in range(1, n))
            worst = 0.0
            if v["proxy_label"] == "true":
                df_Train, df_Candidate, _ = split(d, s)
                Xh, yh = (a.values.astype(float) for a in
                          get_features_and_target(df_Candidate.loc[out["HoldoutIndices"]], "Y"))
                X, y = (a.values.astype(float) for a in get_features_and_target(df_Train, "Y"))

                def err(Xa, ya):
                    return np.sqrt(np.mean((yh - Ridge(alpha=lam).fit(Xa, ya).predict(Xh)) ** 2))
                for t in range(n):
                    after = [err(np.vstack([X, rows_of(df_Candidate.loc[[q]])]), np.append(y, df_Candidate.loc[q, "Y"]))
                             for q in st["candidates_by_arm"][t]]
                    worst = max(worst, abs(err(X, y) - st["proxy_before"][t]),
                                float(np.max(np.abs(np.asarray(after) - st["proxy_after_by_arm"][t]))))
                    q = st["candidates_by_arm"][t][st["arm_pulled"][t]]
                    X = np.vstack([X, rows_of(df_Candidate.loc[[q]])])
                    y = np.append(y, df_Candidate.loc[q, "Y"])
            direct = worst < 1e-8
            refits = (f"sklearn refits on the held-out points {direct} (max difference {worst:.1e})"
                      if v["proxy_label"] == "true" else "sklearn refits n/a (imputed labels)")
            check(rewards and drops and refit and oracle_d and pulls and direct,
                  f"5. {run} seed {s}: rewards {rewards}, d = before - after {drops}, oracle refit {refit}, "
                  f"oracle d {oracle_d}, pulls {pulls}, {refits}")

    print(f"\n{len(FAILS)} failure(s)")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
