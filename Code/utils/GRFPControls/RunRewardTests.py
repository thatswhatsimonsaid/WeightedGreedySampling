"""
Three reward tests for the WiGS bandit, under the v2 protocol (ridge, repo
split, raw features, held-out test RMSE, cv_fallback_to_test=False, c=2.0,
reward_scaling="std", arms {0.25, 0.5, 0.75}). Reward forms are in
WiGS_MAB_Selector.reward_form.

    Test A (label-free)      var_collapse, var_collapse_bc, var_collapse_ss
    Test A_rel (label-free)  var_collapse_rel, var_collapse_rel_bc, var_collapse_rel_ss
    Test B (ORACLE)          same_state_oracle, same_state_oracle_raw
    Test B_std (ORACLE)      same_state_oracle_std, same_state_oracle_rank
    Test C (ORACLE)          multistep_k1, multistep_k5, multistep_k10, multistep_k25

A_rel and B_std are the addendum's fixes: the relative variance drop, and
per-round standardization (or ranks) across arms with no forced opening pulls
for the full-information variants.

ORACLE variants take the reward from the held-out test set (and, in Test B,
the pool labels); they are diagnostics, never methods, and carry ORACLE in the
file name and `oracle: True` in the pickle. `drop_rem` is Step 2's form, kept
here for the arm-count pass only.

Round-matched baselines come from the 100 v2 random-arm runs on the same
dataset: their mean test-RMSE curve (RunLevelReward.baseline) and, for
var_collapse_bc / var_collapse_rel_bc, their mean per-round absolute /
relative variance drop, rebuilt from the logged selection histories and each
seed's split (no reruns). Each is written once to
Results/reward_tests/round_baselines/ (tracked), so runs without the v2
pickles, e.g. on the cluster, use the same arrays.

`--arms` sets `mab_arms` (the arm-count pass, after Tests A to C are reviewed).

One pickle per (dataset, variant, seed) under Results/reward_tests/raw/.

Usage (from the Code/ directory):
    # smoke test
    python -m utils.GRFPControls.RunRewardTests --local --workers 7 \\
        --datasets concrete_slump bodyfat mpg --seeds 20
    # smoke test of the fixes
    python -m utils.GRFPControls.RunRewardTests --local --workers 7 \\
        --datasets concrete_slump bodyfat mpg --seeds 20 --variants \\
        var_collapse_rel var_collapse_rel_bc var_collapse_rel_ss \\
        same_state_oracle_std same_state_oracle_rank
    # one SLURM array task (Cluster/10_RunRewardTestsC.sbatch)
    python -m utils.GRFPControls.RunRewardTests --TaskID $SLURM_ARRAY_TASK_ID --variants ...
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import glob
import inspect
import os
import pickle
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from utils.Auxiliary.DataFrameUtils import get_features_and_target
from utils.GRFPControls.ControlLoop import RunControlIteration, _load_dataset
from utils.GRFPControls.ControlProtocol import ControlTrainCandidateSplit
from utils.GRFPControls.RunControlsV2 import DATASETS, N_SEEDS, RUN_KWARGS, columnar
from utils.GRFPControls.RunControlsV2 import default_out as v2_out
from utils.GRFPControls.RunLevelReward import baseline as error_baseline
from utils.Selector.WiGS_MAB import relative_variance_drops, variance_drops

BASE_PARAMS = {"mab_c": 2.0, "reward_scaling": "std"}
ORACLE_SRC = {"reward_source": "test_oracle"}
NO_OPENING = {"forced_opening": False}
VARIANTS = {
    "var_collapse":          ("A", {"reward_form": "var_collapse"}),
    "var_collapse_bc":       ("A", {"reward_form": "var_collapse_bc"}),
    "var_collapse_ss":       ("A", {"reward_form": "var_collapse_ss"}),
    "multistep_k1":          ("C", {"reward_form": "multistep", "credit_horizon": 1, **ORACLE_SRC}),
    "multistep_k5":          ("C", {"reward_form": "multistep", "credit_horizon": 5, **ORACLE_SRC}),
    "multistep_k10":         ("C", {"reward_form": "multistep", "credit_horizon": 10, **ORACLE_SRC}),
    "multistep_k25":         ("C", {"reward_form": "multistep", "credit_horizon": 25, **ORACLE_SRC}),
    "same_state_oracle":     ("B", {"reward_form": "same_state_oracle", **ORACLE_SRC}),
    "same_state_oracle_raw": ("B", {"reward_form": "same_state_oracle_raw", **ORACLE_SRC}),
    "drop_rem":              ("arms", {"reward_form": "drop_rem", **ORACLE_SRC}),
    "var_collapse_rel":      ("A_rel", {"reward_form": "var_collapse_rel"}),
    "var_collapse_rel_bc":   ("A_rel", {"reward_form": "var_collapse_rel_bc"}),
    "var_collapse_rel_ss":   ("A_rel", {"reward_form": "var_collapse_rel_ss", **NO_OPENING}),
    "same_state_oracle_std": ("B_std", {"reward_form": "same_state_oracle_std", **NO_OPENING, **ORACLE_SRC}),
    "same_state_oracle_rank": ("B_std", {"reward_form": "same_state_oracle_rank", **NO_OPENING, **ORACLE_SRC}),
}
TEST_VARIANTS = [v for v, (t, _) in VARIANTS.items() if t in ("A", "B", "C")]   # order A, C, B
FIX_VARIANTS = [v for v, (t, _) in VARIANTS.items() if t in ("A_rel", "B_std")]
ERROR_BASELINE_FORMS = ("drop_rem", "same_state_oracle", "same_state_oracle_raw", "multistep")
SEEDS_PER_TASK = 20

# The learner's penalty and split, as RunControlIteration uses them under RUN_KWARGS.
_DEFAULTS = inspect.signature(RunControlIteration).parameters
LAMBDA = _DEFAULTS["regularization"].default
CANDIDATE_PROPORTION = _DEFAULTS["CandidateProportion"].default
assert RUN_KWARGS["Protocol"] == "repo" and not RUN_KWARGS["Standardize"]


def default_out():
    return os.path.join(os.path.dirname(os.getcwd()), "Results", "reward_tests", "raw")


def baseline_dir():
    return os.path.join(os.path.dirname(os.getcwd()), "Results", "reward_tests", "round_baselines")


def is_oracle(variant):
    return VARIANTS[variant][1].get("reward_source") == "test_oracle"


def label(variant):
    return variant + (" (ORACLE)" if is_oracle(variant) else "")


def out_path(out_root, dataset, variant, seed, arms=None):
    tag = ("_ORACLE" if is_oracle(variant) else "") + ("" if arms is None else f"_{len(arms)}arms")
    return os.path.join(out_root, dataset, f"{variant}{tag}__seed{seed:03d}.pkl")


def stored_baseline(kind, dataset, compute):
    """`compute()` -> (b, n_runs), read from the tracked store when it is there."""
    path = os.path.join(baseline_dir(), f"{kind}_{dataset}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["b"], int(z["n_runs"])
    b, n = compute()
    os.makedirs(baseline_dir(), exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez(tmp, b=b, n_runs=n)
    os.replace(tmp, path)
    return b, n


def variance_baseline(dataset, relative=False):
    """
    Mean variance drop per round over the v2 random-arm runs on this dataset,
    absolute or relative (`relative_variance_drops`).

    Each run's labelled set and pool are rebuilt from its seed's split (same
    order as RunControlIteration: seed, load, split) and its logged queries
    (candidates_by_arm at the pulled arm). The rebuild must account for every
    candidate exactly once and give the logged initial-set size.
    """
    rows = []
    for p in sorted(glob.glob(os.path.join(v2_out("v2"), dataset, "RandomArm_v2__seed*.pkl"))):
        with open(p, "rb") as fh:
            r = pickle.load(fh)
        random.seed(r["seed"])
        np.random.seed(r["seed"])
        df_Train, df_Candidate, _ = ControlTrainCandidateSplit(_load_dataset(dataset), CANDIDATE_PROPORTION)
        st = r["state"]
        queries = st["candidates_by_arm"][np.arange(len(st["arm_pulled"])), st["arm_pulled"]]
        if (len(df_Train) != r["n_initial_train"] or len(queries) != len(df_Candidate)
                or set(queries) != set(df_Candidate.index)):
            raise SystemExit(f"{p}: split rebuilt for seed {r['seed']} does not match the logged run")
        X_lab = get_features_and_target(df_Train, "Y")[0].values
        X_cand = get_features_and_target(df_Candidate, "Y")[0]
        pos = {lab: j for j, lab in enumerate(X_cand.index)}
        X_cand = X_cand.values
        in_pool = np.ones(len(X_cand), dtype=bool)
        drops = []
        for q in queries:
            j = pos[q]
            iloc = [int(in_pool[:j].sum())]
            if relative:
                drops.append(relative_variance_drops(X_lab, X_cand[in_pool], iloc, LAMBDA)[1][0])
            else:
                drops.append(variance_drops(X_lab, X_cand[in_pool], iloc, LAMBDA)[0])
            X_lab = np.vstack([X_lab, X_cand[j]])
            in_pool[j] = False
        rows.append(drops)
    if not rows:
        raise SystemExit(f"no v2 random-arm runs for {dataset}")
    return np.mean(np.asarray(rows, dtype=float), axis=0), len(rows)


def baselines(dataset, variants):
    forms = {VARIANTS[v][1]["reward_form"] for v in variants}
    base = {}
    if forms & set(ERROR_BASELINE_FORMS):
        base["error"], n = stored_baseline("error", dataset, lambda: error_baseline(dataset, "test_oracle"))
        print(f"{dataset}: error baseline from {n} random-arm runs, T={len(base['error'])}", flush=True)
    if "var_collapse_bc" in forms:
        base["var"], n = stored_baseline("var_drop", dataset, lambda: variance_baseline(dataset))
        print(f"{dataset}: variance baseline from {n} random-arm runs, {len(base['var'])} rounds", flush=True)
    if "var_collapse_rel_bc" in forms:
        base["var_rel"], n = stored_baseline("var_rel_drop", dataset, lambda: variance_baseline(dataset, True))
        print(f"{dataset}: relative variance baseline from {n} random-arm runs, {len(base['var_rel'])} rounds",
              flush=True)
    return base


def run_one(dataset, variant, seed, out_root, base, arms=None):
    path = out_path(out_root, dataset, variant, seed, arms)
    if os.path.exists(path):
        return path, None
    test, extra = VARIANTS[variant]
    params = dict(BASE_PARAMS, **extra)
    if arms is not None:
        params["mab_arms"] = list(arms)
    if params["reward_form"] in ERROR_BASELINE_FORMS:
        params.update(reward_baseline=base["error"], total_rounds=len(base["error"]))
    if params["reward_form"] == "var_collapse_bc":
        params["reward_baseline"] = base["var"]
    if params["reward_form"] == "var_collapse_rel_bc":
        params["reward_baseline"] = base["var_rel"]
    t0 = time.time()
    out = RunControlIteration(DataFileInput=dataset, Seed=seed, SelectorType="WiGS_MAB_Selector",
                              selector_params=params, **RUN_KWARGS)
    rec = {
        "dataset": dataset, "variant": variant, "test": test, "label": label(variant),
        "seed": seed, "oracle": is_oracle(variant), "arms": None if arms is None else list(arms),
        "curves": {m: np.asarray(v["RMSE"], dtype=float) for m, v in out["Curves"].items()},
        "state": columnar(out["SelectorStateHistory"]),
        "final_credits": out["SelectorFinalCredits"],
        "total_rounds": params.get("total_rounds"),
        "n_initial_train": out["n_initial_train"],
        "n_rounds": out["n_rounds"],
        "elapsed": time.time() - t0,
        "run_kwargs": dict(RUN_KWARGS, selector_params={k: v for k, v in params.items()
                                                         if k != "reward_baseline"}),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rec, fh, protocol=4)
    os.replace(tmp, path)
    return path, rec["elapsed"]


def tasks(variants, datasets, n_seeds):
    """(dataset, variant, seeds) per array task, in a fixed order."""
    chunks = [list(range(s, min(s + SEEDS_PER_TASK, n_seeds))) for s in range(0, n_seeds, SEEDS_PER_TASK)]
    return [(d, v, c) for v in variants for d in datasets for c in chunks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--TaskID", type=int, help="1-based SLURM array index.")
    ap.add_argument("--local", action="store_true", help="Run every task here.")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--variants", nargs="+", default=TEST_VARIANTS, choices=list(VARIANTS))
    ap.add_argument("--arms", nargs="+", type=float, default=None,
                    help="mab_arms; default is the selector's own [0.25, 0.5, 0.75].")
    ap.add_argument("--n-tasks", action="store_true", help="Print the array size and exit.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_root = args.out or default_out()
    T = tasks(args.variants, args.datasets, args.seeds)

    if args.n_tasks:
        print(len(T))
        return

    if args.TaskID is not None:
        if not 1 <= args.TaskID <= len(T):
            raise SystemExit(f"TaskID {args.TaskID} outside 1..{len(T)}")
        dataset, variant, seeds = T[args.TaskID - 1]
        print(f"--- {dataset} | {variant} | seeds {seeds[0]}-{seeds[-1]} ---", flush=True)
        base = baselines(dataset, [variant])
        for s in seeds:
            _, el = run_one(dataset, variant, s, out_root, base, args.arms)
            print(f"    seed {s}: " + ("exists" if el is None else f"{el/60:.1f} min"), flush=True)
        return

    if not args.local:
        raise SystemExit("pass --TaskID (cluster) or --local")

    base = {d: baselines(d, args.variants) for d in args.datasets}
    order = {d: i for i, d in enumerate(["dgp_three_regime", "dgp_two_regime", "qsar",
                                         "housing", "no2", "pm10", "mpg", "beer"])}
    jobs = sorted([(d, v, s) for d, v, seeds in T for s in seeds], key=lambda j: order.get(j[0], 99))
    print(f"{len(jobs)} runs, {args.workers} workers -> {out_root}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, d, v, s, out_root, base[d], args.arms) for d, v, s in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            f.result()
            if i % 40 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
