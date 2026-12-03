"""
Checks for the proxy tests v5 (RunProxyV5.py), before any sweep.

  1. defaults unchanged: the v2 MAB and random arm, same_state_oracle_std (five
     arms), the label-free ss_true_loo, ss_impute_valid and RandomArm (valid)
     and the held-out ho_true_05 and ho_impute_10 rerun bit-for-bit against
     their stored pickles;
  2. "boot" never reads pool labels: the same state with the pool labels set
     to NaN gives the same d_k, rewards and query;
  3. the logged errors of iw_true and rand_true (before, and after each arm's
     candidate) equal a direct loop of sklearn leave-one-out refits on the
     rebuilt labelled set, weighted by the rebuilt weights (iw) or over the
     rebuilt evaluation points (rand);
  4. AssertNoTestAccess stops a run whose selector reads the test set;
  5. short runs of every variant: no selector-path test reads for the
     non-ORACLE variants, rewards are the standardized d_k, the pulled arm's
     oracle refit equals the next round's test RMSE when the query is that
     candidate alone, the labels charged per round (distinct candidates on a
     full-label round, else 1), weights rebuilt from q (all q > 0), evaluation
     points rebuilt from the eps rounds;
  6. full runs of iw_full and rand_full: the labels charged total the budget.

Exits non-zero on any failure.

Usage (from the Code/ directory):
    python -m utils.GRFPControls.verification.smoke_proxy_v5 --data concrete_slump --seeds 2
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import os
import pickle
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from utils.Auxiliary.DataFrameUtils import get_features_and_target
from utils.GRFPControls import RunControlsV2 as V2
from utils.GRFPControls import RunHeldout as HO
from utils.GRFPControls import RunLabelFree as LF
from utils.GRFPControls import RunProxyV5 as P5
from utils.GRFPControls import RunRewardTests as RT
from utils.GRFPControls.AnalyzeProxyV5 import proxy_pair, rebuild_flags, rebuild_weights
from utils.GRFPControls.ControlLoop import RunControlIteration
from utils.GRFPControls.verification.smoke_label_free import FAILS, check, same_record, split
from utils.Prediction.RidgeRegressionPredictor import RidgeRegressionPredictor
from utils.Selector.WiGS_MAB import WiGS_MAB_Selector, standardize


def record(out, run):
    return {"run": run, "state": V2.columnar(out["SelectorStateHistory"]), "curves": {"test": np.asarray(
        out["Curves"]["test"]["RMSE"])}, "labels_per_round": np.asarray(out["LabelsPerRound"]),
            "n_initial_train": out["n_initial_train"], "selected": out["SelectedObservationHistory"]}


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
            for mod, run in ((LF, "ss_true_loo"), (LF, "ss_impute_valid"), (LF, "RandomArm (valid)"),
                             (HO, "ho_true_05"), (HO, "ho_impute_10")):
                with open(mod.out_path(mod.default_out(), d, run, s), "rb") as fh:
                    old = pickle.load(fh)
                p, _ = mod.run_one(d, run, s, tmp)
                with open(p, "rb") as fh:
                    check(same_record(old, pickle.load(fh)), f"1. {run} seed {s} reruns bit-for-bit")

    ### 2. Bootstrap labels never read pool labels ###
    df_Train, df_Candidate, _ = split(d, 0)
    m = RidgeRegressionPredictor(regularization=lam)
    m.fit(*get_features_and_target(df_Train, "Y"))
    for run in ("iw_boot", "rand_boot"):
        outs = []
        for blind in (False, True):
            sel = WiGS_MAB_Selector(Seed=0, **P5.selector_params(run))
            cand = df_Candidate.copy()
            if blind:
                cand["Y"] = np.nan
            res = [sel.select(df_Candidate=cand, Model=m, df_Train=df_Train, current_rmse=np.nan) for _ in range(3)]
            outs.append((res, sel.state_history))
        (ra, sa), (rb, sb) = outs
        same = ra == rb and all(np.array_equal(x["proxy_d_by_arm"], y["proxy_d_by_arm"])
                                and np.array_equal(x["rewards_by_arm"], y["rewards_by_arm"]) for x, y in zip(sa, sb))
        check(same and all(np.isfinite(x["proxy_d_by_arm"]).all() for x in sb),
              f"2. {run}: pool labels set to NaN change nothing (d_k finite)")

    ### 3. Logged errors against direct sklearn leave-one-out refits ###
    for run in ("iw_true", "rand_true"):
        for s in seeds:
            out = RunControlIteration(DataFileInput=d, Seed=s, SelectorType="WiGS_MAB_Selector",
                                      selector_params=P5.selector_params(run), MaxIterations=15, **P5.run_kwargs(run))
            r = record(out, run)
            st = r["state"]
            df_Train, df_Candidate, _ = split(d, s)
            labelled = list(df_Train.index)
            w = {i: 1.0 for i in labelled}
            evalp = set(labelled)
            worst = 0.0
            for t in range(len(st["arm_pulled"])):
                L = pd.concat([df_Train, df_Candidate.loc[labelled[len(df_Train):]]])
                X, y = (a.values.astype(float) for a in get_features_and_target(L, "Y"))
                wt = np.array([w[i] for i in L.index]) if run == "iw_true" else np.isin(L.index, list(evalp)) * 1.0

                def err(Xa, ya):
                    e = np.array([ya[i] - Ridge(alpha=lam).fit(np.delete(Xa, i, 0), np.delete(ya, i)).predict(Xa[i:i + 1])[0]
                                  for i in range(len(X))])
                    return np.sqrt(np.sum(wt * e ** 2) / wt.sum())
                after = [err(np.vstack([X, df_Candidate.loc[[q]].drop(columns="Y").values.astype(float)]),
                             np.append(y, df_Candidate.loc[q, "Y"])) for q in st["candidates_by_arm"][t]]
                worst = max(worst, abs(err(X, y) - st["proxy_before"][t]),
                            float(np.max(np.abs(np.asarray(after) - st["proxy_after_by_arm"][t]))))
                for k in range(int(st["n_queried"][t])):
                    q = int(st["queried"][t][k])
                    labelled.append(q)
                    if run == "iw_true":
                        w[q] = 1.0 / (st["pool_size"][t] * st["queried_q"][t][k])
                    elif st["eps_round"][t]:
                        evalp.add(q)
            check(worst < 1e-8, f"3. {run} seed {s}: logged errors equal sklearn LOO refits on the rebuilt "
                                f"labelled set (max difference {worst:.1e})")

    ### 4. The test-access assertion fires ###
    try:
        RunControlIteration(DataFileInput=d, Seed=0, SelectorType="WiGS_MAB_Selector",
                            selector_params=P5.selector_params("ctrl_eps"), MaxIterations=3,
                            **dict(P5.run_kwargs("ctrl_eps"), AssertNoTestAccess=True))
        fired = False
    except RuntimeError:
        fired = True
    check(fired, "4. AssertNoTestAccess stops a run whose selector reads the test set")

    ### 5. Short runs of every variant ###
    for run in P5.VARIANTS:
        for s in seeds:
            out = RunControlIteration(DataFileInput=d, Seed=s, SelectorType="WiGS_MAB_Selector",
                                      selector_params=P5.selector_params(run), MaxIterations=25, **P5.run_kwargs(run))
            r = record(out, run)
            st, test = r["state"], r["curves"]["test"]
            n = len(st["arm_pulled"])
            reads = out["TestReads"]["selector"] == 0 or P5.is_oracle(run)
            dk = proxy_pair(r)[0]
            sc = np.isfinite(dk).all(axis=1)
            rewards = np.allclose(st["rewards_by_arm"][sc], np.stack([standardize(x) for x in dk[sc]]), rtol=0, atol=1e-12)
            pulled = st["candidates_by_arm"][np.arange(n), st["arm_pulled"]].astype(float)
            alone = (st["n_queried"] == 1) & (st["queried"][:, 0] == pulled)
            refit = np.array_equal(st["oracle_rmse_by_arm"][np.arange(n), st["arm_pulled"]][alone], test[1:n + 1][alone])
            distinct = np.array([len(set(x)) for x in st["candidates_by_arm"]])
            fr = np.asarray(st["full_round"], dtype=bool)
            labels_ok = (np.array_equal(r["labels_per_round"][fr], distinct[fr])
                         and np.all(r["labels_per_round"][~fr] == 1) and (fr.any() == run.endswith("_full")))
            if P5.VARIANTS[run]["query_mode"] == "softmax":
                worst, qmin = rebuild_weights(st, r["n_initial_train"])
                evals = worst < 1e-12 and qmin > 0
            else:
                bad, one, _ = rebuild_flags(st, r["n_initial_train"])
                evals = bad == 0 and one and st["eps_round"].any()
            check(reads and rewards and refit and labels_ok and evals,
                  f"5. {run} seed {s}: no selector test reads {reads}, rewards {rewards}, oracle refit on "
                  f"{int(alone.sum())} / {n} rounds {refit}, labels charged {labels_ok}, weights / evaluation points "
                  f"rebuilt {evals}")

    ### 6. Full runs: the labels total the budget ###
    pool = len(split(d, seeds[0])[1])
    for run in ("iw_full", "rand_full"):
        out = RunControlIteration(DataFileInput=d, Seed=seeds[0], SelectorType="WiGS_MAB_Selector",
                                  selector_params=P5.selector_params(run), **P5.run_kwargs(run))
        total = int(np.sum(out["LabelsPerRound"]))
        check(total == pool and len(set(out["SelectedObservationHistory"])) == pool,
              f"6. {run} seed {seeds[0]}, full run: {total} labels charged over {len(out['LabelsPerRound'])} rounds "
              f"(pool {pool})")

    print(f"\n{len(FAILS)} failure(s)")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
