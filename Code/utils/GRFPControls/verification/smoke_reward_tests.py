"""
Checks for the three reward tests (RunRewardTests.py), before any sweep.

On one small dataset and a few seeds:

  1. defaults unchanged: the v2 MAB and Step 2's drop_rem and level_bc rerun
     bit-for-bit against their stored pickles;
  2. `variance_drops` (Sherman-Morrison) equals the direct difference of the
     summed variances, both sums over the pool less the queried point;
  3. Test A: the credited rewards are the logged drops (less b(t) for _bc,
     less the mean over arms for _ss);
  4. Test B: the pulled arm's same-state test RMSE equals the next round's
     test RMSE exactly, and the rewards follow from the logged d_k;
  5. Test C: multistep_k1 equals Step 2's drop_rem exactly; for every k the
     reward at round i is the formula on the logged curve for the pull at
     i - k, and `finalize` credits the last k pulls;
  6. pull and credit counts add up;
  7. the relative drop equals the direct (V_{t-1} - V_t) / V_{t-1};
  8. Test A_rel: the credited rewards are the logged relative drops (less
     b(t) for _bc, standardized across arms for _ss);
  9. Test B_std: the rewards are the logged d_k standardized (or ranked)
     across arms, the pulled arm's refit equals the next test RMSE, and with
     no forced opening round 0 pulls w=0.5 and every later pull is an argmax
     of the previous round's arm means.

Exits non-zero on any failure.

Usage (from the Code/ directory):
    python -m utils.GRFPControls.verification.smoke_reward_tests --data concrete_slump --seeds 3
"""

import argparse
import os
import pickle
import random
import sys
import tempfile

import numpy as np

from utils.GRFPControls import _bootstrap  # noqa: F401
from utils.Auxiliary.DataFrameUtils import get_features_and_target
from utils.GRFPControls import RunControlsV2 as V2
from utils.GRFPControls import RunLevelReward as L
from utils.GRFPControls import RunRewardTests as R
from utils.GRFPControls.ControlLoop import _load_dataset
from utils.GRFPControls.ControlProtocol import ControlTrainCandidateSplit
from utils.Selector.WiGS_MAB import centered_ranks, relative_variance_drops, standardize, variance_drops


def load(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def same_run(a, b):
    return (np.array_equal(a["curves"]["test"], b["curves"]["test"])
            and np.array_equal(a["state"]["arm_pulled"], b["state"]["arm_pulled"]))


def direct_drop(X_lab, X_pool, j, lam):
    """sum over the pool less X_pool[j] of v_before(x) - v_after(x), by explicit inverses."""
    rest = np.delete(X_pool, j, axis=0)
    eye = lam * np.eye(X_lab.shape[1])
    before = np.linalg.inv(X_lab.T @ X_lab + eye)
    X_new = np.vstack([X_lab, X_pool[j]])
    after = np.linalg.inv(X_new.T @ X_new + eye)
    return np.einsum("ij,jk,ik->", rest, before, rest) - np.einsum("ij,jk,ik->", rest, after, rest)


def direct_rel(X_lab, X_pool, j, lam):
    """The same drop over the summed variance before the query, over the pool less X_pool[j]."""
    rest = np.delete(X_pool, j, axis=0)
    if len(rest) == 0:
        return 0.0
    before = np.linalg.inv(X_lab.T @ X_lab + lam * np.eye(X_lab.shape[1]))
    return direct_drop(X_lab, X_pool, j, lam) / np.einsum("ij,jk,ik->", rest, before, rest)


def replay_states(d, seed, st):
    """(labelled design, pool, candidate positions) at every logged round of a run."""
    random.seed(seed)
    np.random.seed(seed)
    df_Train, df_Candidate, _ = ControlTrainCandidateSplit(_load_dataset(d), R.CANDIDATE_PROPORTION)
    X_lab = get_features_and_target(df_Train, "Y")[0].values
    X_c = get_features_and_target(df_Candidate, "Y")[0]
    pool = list(X_c.index)
    for i, pulled in enumerate(st["arm_pulled"]):
        yield i, X_lab, X_c.loc[pool].values, [pool.index(c) for c in st["candidates_by_arm"][i]]
        q = st["candidates_by_arm"][i][pulled]
        X_lab = np.vstack([X_lab, X_c.loc[q].values])
        pool.remove(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="concrete_slump")
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    d = args.data
    fail = []
    tmp = os.path.join(tempfile.mkdtemp(), "raw")
    base = R.baselines(d, R.TEST_VARIANTS + R.FIX_VARIANTS)
    b, bv, bvr = base["error"], base["var"], base["var_rel"]
    T = len(b)

    for seed in range(args.seeds):
        ### 1. Defaults unchanged ###
        v2_path, _ = V2.run_one(d, "MAB (std)", seed, tmp, suite="v2")
        defaults_ok = same_run(load(v2_path), load(V2.out_path(V2.default_out("v2"), d, "MAB (std)", seed)))
        for form in ("drop_rem", "level_bc"):
            p, _ = L.run_one(d, form, "test_oracle", seed, tmp, b, T)
            defaults_ok &= same_run(load(p), load(L.out_path(L.default_out(), d, form, "test_oracle", seed)))
        if not defaults_ok:
            fail.append(f"seed {seed}: a default form no longer reproduces")

        runs = {v: load(R.run_one(d, v, seed, tmp, base)[0]) for v in R.TEST_VARIANTS + R.FIX_VARIANTS}

        ### 2. Closed form vs direct, on the logged states of var_collapse ###
        st = runs["var_collapse"]["state"]
        random.seed(seed)
        np.random.seed(seed)
        df_Train, df_Candidate, _ = ControlTrainCandidateSplit(_load_dataset(d), R.CANDIDATE_PROPORTION)
        X_lab = get_features_and_target(df_Train, "Y")[0].values
        X_c = get_features_and_target(df_Candidate, "Y")[0]
        pool = list(X_c.index)
        worst = 0.0
        for i, pulled in enumerate(st["arm_pulled"]):
            X_pool = X_c.loc[pool].values
            ilocs = [pool.index(c) for c in st["candidates_by_arm"][i]]
            fast = variance_drops(X_lab, X_pool, ilocs, R.LAMBDA)
            if not np.allclose(fast, st["var_drop_by_arm"][i], rtol=0, atol=0):
                fail.append(f"seed {seed} round {i}: logged variance drops differ from a recomputation")
                break
            if i % 10 == 0 or i == len(st["arm_pulled"]) - 1:
                slow = np.array([direct_drop(X_lab, X_pool, j, R.LAMBDA) for j in ilocs])
                worst = max(worst, float(np.max(np.abs(fast - slow) / np.maximum(np.abs(slow), 1e-12))))
            q = st["candidates_by_arm"][i][pulled]
            X_lab = np.vstack([X_lab, X_c.loc[q].values])
            pool.remove(q)
        if worst > 1e-6:
            fail.append(f"seed {seed}: closed-form variance drop off by {worst:.2g} (relative)")

        ### 3. Test A rewards ###
        for v in ("var_collapse", "var_collapse_bc", "var_collapse_ss"):
            st = runs[v]["state"]
            drops, n = st["var_drop_by_arm"], len(st["arm_pulled"])
            if v == "var_collapse_ss":
                expect = drops - drops.mean(axis=1, keepdims=True)
                got = st["rewards_by_arm"]
            else:
                expect = drops[np.arange(n), st["arm_pulled"]] - (bv[:n] if v == "var_collapse_bc" else 0)
                got = st["reward"]
            if not np.allclose(got, expect, rtol=1e-12, atol=0):
                fail.append(f"seed {seed}: {v} rewards are not the logged variance drops")

        ### 4. Test B ###
        for v in ("same_state_oracle", "same_state_oracle_raw"):
            r = runs[v]
            st, c = r["state"], r["curves"]["test"]
            n = len(st["arm_pulled"])
            e = st["same_state_rmse_by_arm"]
            if not np.array_equal(e[np.arange(n), st["arm_pulled"]], c[1:n + 1]):
                fail.append(f"seed {seed}: {v} pulled same-state RMSE != next test RMSE")
            dk = c[:n, None] - e
            rem = (T - np.arange(1, n + 1))[:, None]
            expect = rem * (dk - dk.mean(axis=1, keepdims=True)) if v == "same_state_oracle" \
                else rem * (dk - (b[:n] - b[1:n + 1])[:, None])
            if not (np.array_equal(st["same_state_d"], dk) and np.allclose(st["rewards_by_arm"], expect, rtol=1e-12, atol=1e-15)):
                fail.append(f"seed {seed}: {v} rewards do not follow from the logged d_k")
            if not (st["credit_counts"][-1] == n).all():
                fail.append(f"seed {seed}: {v} credit counts {st['credit_counts'][-1]} != {n}")

        ### 5. Test C ###
        step2 = load(L.out_path(L.default_out(), d, "drop_rem", "test_oracle", seed))
        k1 = runs["multistep_k1"]
        if not (same_run(k1, step2) and np.array_equal(k1["state"]["arm_values"], step2["state"]["arm_values"])):
            fail.append(f"seed {seed}: multistep_k1 does not reproduce Step 2 drop_rem")
        for k in (1, 5, 10, 25):
            r = runs[f"multistep_k{k}"]
            st, c = r["state"], r["curves"]["test"]
            n = len(st["arm_pulled"])
            i = np.arange(k, n)
            p = i - k
            expect = (T - (p + 1)) * ((c[p] - c[i]) - (b[p] - b[i]))
            ok = (np.array_equal(st["reward"][k:], expect) and np.isnan(st["reward"][:k]).all()
                  and np.array_equal(st["credited_round"], np.arange(n) - k))
            fc = r["final_credits"]
            pend = np.arange(max(0, n - k), n)
            fexp = (T - (pend + 1)) * ((c[pend] - c[n]) - (b[pend] - b[n]))
            ok &= ([f["pull_round"] for f in fc] == list(pend)
                   and np.array_equal([f["reward"] for f in fc], fexp)
                   and [f["arm"] for f in fc] == list(st["arm_pulled"][pend]))
            if not ok:
                fail.append(f"seed {seed}: multistep_k{k} credits do not match the formula on the curve")

        ### 6. Counts ###
        for v, r in runs.items():
            if r["state"]["arm_counts"][-1].sum() != len(r["state"]["arm_pulled"]):
                fail.append(f"seed {seed}: {v} pull counts do not add up")

        ### 7. Relative drop vs direct, on the logged states of var_collapse_rel ###
        st = runs["var_collapse_rel"]["state"]
        worst_rel = 0.0
        for i, X_lab, X_pool, ilocs in replay_states(d, seed, st):
            fast = relative_variance_drops(X_lab, X_pool, ilocs, R.LAMBDA)[1]
            if not np.array_equal(fast, st["var_rel_drop_by_arm"][i]):
                fail.append(f"seed {seed} round {i}: logged relative drops differ from a recomputation")
                break
            if i % 10 == 0 or i == len(st["arm_pulled"]) - 1:
                slow = np.array([direct_rel(X_lab, X_pool, j, R.LAMBDA) for j in ilocs])
                worst_rel = max(worst_rel, float(np.max(np.abs(fast - slow) / np.maximum(np.abs(slow), 1e-12))))
        if worst_rel > 1e-6:
            fail.append(f"seed {seed}: relative variance drop off by {worst_rel:.2g} (relative)")

        ### 8. Test A_rel rewards ###
        for v in ("var_collapse_rel", "var_collapse_rel_bc", "var_collapse_rel_ss"):
            st = runs[v]["state"]
            rel, n = st["var_rel_drop_by_arm"], len(st["arm_pulled"])
            if v == "var_collapse_rel_ss":
                ok = np.allclose(st["rewards_by_arm"], np.array([standardize(x) for x in rel]), rtol=1e-12, atol=1e-12)
            else:
                expect = rel[np.arange(n), st["arm_pulled"]] - (bvr[:n] if v == "var_collapse_rel_bc" else 0)
                ok = np.allclose(st["reward"], expect, rtol=1e-12, atol=0)
            if not ok:
                fail.append(f"seed {seed}: {v} rewards are not the logged relative drops")

        ### 9. Test B_std, and no forced opening ###
        for v in ("same_state_oracle_std", "same_state_oracle_rank"):
            st, c = runs[v]["state"], runs[v]["curves"]["test"]
            n = len(st["arm_pulled"])
            if not np.array_equal(st["same_state_rmse_by_arm"][np.arange(n), st["arm_pulled"]], c[1:n + 1]):
                fail.append(f"seed {seed}: {v} pulled same-state RMSE != next test RMSE")
            f = standardize if v == "same_state_oracle_std" else centered_ranks
            expect = np.array([f(x) for x in c[:n, None] - st["same_state_rmse_by_arm"]])
            if not np.allclose(st["rewards_by_arm"], expect, rtol=1e-12, atol=1e-12):
                fail.append(f"seed {seed}: {v} rewards do not follow from the logged d_k")
        for v in ("var_collapse_rel_ss", "same_state_oracle_std", "same_state_oracle_rank"):
            st = runs[v]["state"]
            vals, pulled = st["arm_values"], st["arm_pulled"]
            greedy = all(np.isclose(vals[i - 1][pulled[i]], vals[i - 1].max(), rtol=1e-9, atol=1e-12)
                         for i in range(1, len(pulled)))
            if not (pulled[0] == 1 and st["ucb_tied"][0] and greedy
                    and (st["credit_counts"][-1] == len(pulled)).all()):
                fail.append(f"seed {seed}: {v} does not start at w=0.5 and follow the argmax of the means")

        print(f"seed {seed}: defaults reproduce {defaults_ok} | "
              f"variance closed form worst rel. error {worst:.2g} (relative drop {worst_rel:.2g}) | "
              f"final pulls " + "; ".join(f"{v} {r['state']['arm_counts'][-1].astype(int).tolist()}"
                                          for v, r in runs.items()), flush=True)

    if fail:
        print("\nFAIL")
        for f in fail:
            print("  " + f)
        sys.exit(1)
    print("\nOK: all checks pass")


if __name__ == "__main__":
    main()
