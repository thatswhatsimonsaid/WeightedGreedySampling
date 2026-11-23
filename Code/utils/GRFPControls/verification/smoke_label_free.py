"""
Checks for the label-free same-state bandit (RunLabelFree.py), before any sweep.

  1. defaults unchanged: the v2 MAB and random arm, var_collapse_rel and
     same_state_oracle_std (five arms) rerun bit-for-bit against their stored
     pickles;
  2. `ridge_hat` equals sklearn's Ridge(alpha=lam) (fitted values and
     predictions), including designs with fewer points than features;
  3. `loo_rmse` equals a direct leave-one-out loop of sklearn refits;
  4. "impute" and "plugin" never read pool labels: the same state with the
     pool labels set to NaN gives the same d_k, rewards and choice;
  5. the valid start: the same validation points for every selector on a
     seed, drawn from the v2 pool (the initial training set unchanged), in
     the labelled set every round, and the pool shorter by them;
  6. short runs of every variant: rewards are the logged d_k standardized
     across arms, d_k = error before - error after, the pulled arm's oracle
     refit equals the next round's test RMSE, round 0 pulls w=0.5 and every
     later pull is an argmax of the previous round's arm means; for
     proxy_label="true" the logged errors equal the closed form recomputed
     from the rebuilt labelled set.

Exits non-zero on any failure.

Usage (from the Code/ directory):
    python -m utils.GRFPControls.verification.smoke_label_free --data concrete_slump --seeds 2
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import os
import pickle
import random
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from utils.Auxiliary.DataFrameUtils import get_features_and_target
from utils.GRFPControls import RunControlsV2 as V2
from utils.GRFPControls import RunLabelFree as LF
from utils.GRFPControls import RunRewardTests as RT
from utils.GRFPControls.ControlLoop import RunControlIteration, _load_dataset
from utils.GRFPControls.ControlProtocol import ControlTrainCandidateSplit
from utils.Prediction.RidgeRegressionPredictor import RidgeRegressionPredictor
from utils.Selector.WiGS_MAB import WiGS_MAB_Selector, loo_rmse, ridge_hat, standardize

FAILS = []


def check(ok, msg):
    print(("ok   " if ok else "FAIL ") + msg, flush=True)
    if not ok:
        FAILS.append(msg)


def same_record(a, b):
    """Curves and every state array equal, NaN equal to NaN."""
    try:
        for m in a["curves"]:
            np.testing.assert_array_equal(a["curves"][m], b["curves"][m])
        if set(a["state"]) != set(b["state"]):
            return False
        for k in a["state"]:
            np.testing.assert_array_equal(a["state"][k], b["state"][k])
        return True
    except AssertionError:
        return False


def split(dataset, seed):
    random.seed(seed)
    np.random.seed(seed)
    return ControlTrainCandidateSplit(_load_dataset(dataset), RT.CANDIDATE_PROPORTION)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="concrete_slump")
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    d, seeds = args.data, range(args.seeds)
    lam = RT.LAMBDA
    root = os.path.dirname(os.getcwd())

    ### 1. Defaults unchanged ###
    with tempfile.TemporaryDirectory() as tmp:
        for s in seeds:
            for lab, stem in (("MAB (std)", "MAB_std"), ("RandomArm (v2)", "RandomArm_v2")):
                with open(os.path.join(V2.default_out(), d, f"{stem}__seed{s:03d}.pkl"), "rb") as fh:
                    old = pickle.load(fh)
                p, _ = V2.run_one(d, lab, s, tmp)
                with open(p, "rb") as fh:
                    check(same_record(old, pickle.load(fh)), f"1. {lab} seed {s} reruns bit-for-bit")
            for v, arms in (("var_collapse_rel", None), ("same_state_oracle_std", LF.FIVE)):
                with open(RT.out_path(RT.default_out(), d, v, s, arms), "rb") as fh:
                    old = pickle.load(fh)
                p, _ = RT.run_one(d, v, s, tmp, RT.baselines(d, [v]), arms)
                with open(p, "rb") as fh:
                    check(same_record(old, pickle.load(fh)),
                          f"1. {v}{'' if arms is None else ' (five arms)'} seed {s} reruns bit-for-bit")

    ### 2-3. Closed forms against sklearn ###
    rng = np.random.default_rng(0)
    worst_fit = worst_loo = 0.0
    df = _load_dataset(d)
    X_all, y_all = (a.values.astype(float) for a in get_features_and_target(df, "Y"))
    cases = [(rng.normal(size=(n, p)) * rng.uniform(0.1, 10, size=p), None) for n, p in
             ((3, 5), (6, 5), (20, 5), (200, 8))]
    cases += [(X_all[idx], y_all[idx]) for idx in (rng.choice(len(X_all), k, replace=False) for k in (2, 5, 12, 60))]
    for X, y in cases:
        if y is None:
            y = X @ rng.normal(size=X.shape[1]) + rng.normal(size=len(X))
        sk = Ridge(alpha=lam).fit(X, y)
        fitted, _, predict = ridge_hat(X, y, lam)
        Xn = X_all[:5, :X.shape[1]] if X.shape[1] <= X_all.shape[1] else rng.normal(size=(5, X.shape[1]))
        worst_fit = max(worst_fit, np.max(np.abs(fitted - sk.predict(X))), np.max(np.abs(predict(Xn) - sk.predict(Xn))))
        direct = np.sqrt(np.mean([(y[i] - Ridge(alpha=lam).fit(np.delete(X, i, 0), np.delete(y, i)).predict(X[i:i + 1])[0]) ** 2
                                  for i in range(len(X))]))
        worst_loo = max(worst_loo, abs(loo_rmse(X, y, lam) - direct) / max(direct, 1e-300))
    check(worst_fit < 1e-8, f"2. ridge_hat equals sklearn Ridge (max abs difference {worst_fit:.2e})")
    check(worst_loo < 1e-8, f"3. loo_rmse equals the direct loop (max relative difference {worst_loo:.2e})")

    ### 4. Label-free forms never read pool labels ###
    for lab in ("impute", "plugin"):
        for ev in ("loo", "valid"):
            df_Train, df_Candidate, _ = split(d, 0)
            vidx = list(df_Candidate.index[:5]) if ev == "valid" else None
            if vidx:
                df_Train = pd.concat([df_Train, df_Candidate.loc[vidx]])
                df_Candidate = df_Candidate.drop(vidx)
            m = RidgeRegressionPredictor(regularization=lam)
            m.fit(*get_features_and_target(df_Train, "Y"))
            outs = []
            for blind in (False, True):
                sel = WiGS_MAB_Selector(Seed=0, **dict(LF.BASE_PARAMS, proxy_label=lab, proxy_eval=ev,
                                                       validation_index=vidx))
                cand = df_Candidate.copy()
                if blind:
                    cand["Y"] = np.nan
                res = [sel.select(df_Candidate=cand, Model=m, df_Train=df_Train, current_rmse=np.nan)
                       for _ in range(3)]
                outs.append((res, sel.state_history))
            (ra, sa), (rb, sb) = outs
            same = ra == rb and all(np.array_equal(x["proxy_d_by_arm"], y["proxy_d_by_arm"])
                                    and np.array_equal(x["rewards_by_arm"], y["rewards_by_arm"]) for x, y in zip(sa, sb))
            finite = all(np.isfinite(x["proxy_d_by_arm"]).all() for x in sb)
            check(same and finite, f"4. {lab}/{ev}: pool labels set to NaN change nothing (d_k finite)")

    ### 5. The valid start ###
    for s in seeds:
        base = RunControlIteration(DataFileInput=d, Seed=s, SelectorType="PassiveLearningSelector",
                                   MaxIterations=0, **V2.RUN_KWARGS)
        df_Train, df_Candidate, _ = split(d, s)
        starts = []
        for sel, params in (("PassiveLearningSelector", {}),
                            ("WeightedGreedySamplingSelector", {"weight_strategy": "static", "w_x": 0.75}),
                            ("RandomArmSelector", {}),
                            ("WiGS_MAB_Selector", dict(LF.BASE_PARAMS, **LF.VARIANTS["ss_true_valid"]))):
            out = RunControlIteration(DataFileInput=d, Seed=s, SelectorType=sel, selector_params=params,
                                      ValidationProportion=LF.VALID_PROPORTION, ComputeCV=False,
                                      LogSameStateOracle=sel == "WiGS_MAB_Selector", **V2.RUN_KWARGS)
            starts.append((out["InitialTrainIndices"], out["ValidationIndices"], out["n_rounds"]))
            if sel == "WiGS_MAB_Selector":
                st = out["SelectorStateHistory"]
                check(all(x["proxy_before"] >= 0 for x in st), f"5. seed {s}: ss_true_valid runs to the end")
        pool = len(df_Candidate)
        n_valid = int(round(LF.VALID_PROPORTION * pool))
        ok = (all(x == starts[0] for x in starts) and starts[0][0] == base["InitialTrainIndices"]
              and len(starts[0][1]) == n_valid and set(starts[0][1]) <= set(df_Candidate.index)
              and starts[0][2] == pool - n_valid + 1)
        check(ok, f"5. seed {s}: same start for every selector ({n_valid} validation points from the v2 pool of "
                  f"{pool}; {pool - n_valid} rounds)")

    ### 6. Short runs of every variant ###
    for v, params in LF.VARIANTS.items():
        for s in seeds:
            out = RunControlIteration(DataFileInput=d, Seed=s, SelectorType="WiGS_MAB_Selector",
                                      selector_params=dict(LF.BASE_PARAMS, **params), ComputeCV=False,
                                      LogSameStateOracle=True, MaxIterations=12,
                                      ValidationProportion=LF.VALID_PROPORTION if params["proxy_eval"] == "valid"
                                      else None, **V2.RUN_KWARGS)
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
            recompute = True
            if params["proxy_label"] == "true":
                df_Train, df_Candidate, _ = split(d, s)
                if params["proxy_eval"] == "valid":
                    df_Train = pd.concat([df_Train, df_Candidate.loc[out["ValidationIndices"]]])
                X, y = (a.values.astype(float) for a in get_features_and_target(df_Train, "Y"))
                valid_rows = np.flatnonzero(np.isin(df_Train.index, out["ValidationIndices"]))
                for t in range(n):
                    rows = np.arange(len(X)) if params["proxy_eval"] == "loo" else valid_rows

                    def err(Xa, ya):
                        f, omh, _ = ridge_hat(Xa, ya, lam)
                        r = (ya[rows] - f[rows]) / (omh[rows] if params["proxy_eval"] == "loo" else 1.0)
                        return np.sqrt(np.mean(r ** 2))
                    after = [err(np.vstack([X, df_Candidate.loc[q].drop("Y").values.astype(float)]),
                                 np.append(y, df_Candidate.loc[q, "Y"])) for q in st["candidates_by_arm"][t]]
                    recompute &= (abs(err(X, y) - st["proxy_before"][t]) < 1e-12
                                  and np.allclose(after, st["proxy_after_by_arm"][t], rtol=0, atol=1e-12))
                    q = st["candidates_by_arm"][t][st["arm_pulled"][t]]
                    X = np.vstack([X, df_Candidate.loc[q].drop("Y").values.astype(float)])
                    y = np.append(y, df_Candidate.loc[q, "Y"])
            check(rewards and drops and refit and oracle_d and pulls and recompute,
                  f"6. {v} seed {s}: rewards {rewards}, d = before - after {drops}, oracle refit {refit}, "
                  f"oracle d {oracle_d}, pulls {pulls}, closed form recomputed {recompute}")

    print(f"\n{len(FAILS)} failure(s)")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
