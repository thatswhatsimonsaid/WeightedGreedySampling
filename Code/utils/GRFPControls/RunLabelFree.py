"""
Same-state bandit without the oracle: the per-arm error drop d_k estimated
without the held-out test set, one ingredient at a time.

Every variant is `same_state_oracle_std` with five arms (full information,
d_k standardized across arms each round, no forced opening pulls, mab_c=2.0,
reward_scaling="std", v2 protocol) with only d_k changed: WiGS_MAB_Selector's
reward_form="same_state_proxy" with

    ss_true_loo       label true    (ORACLE)  evaluation loo
    ss_true_valid     label true    (ORACLE)  evaluation valid
    ss_impute_loo     label impute            evaluation loo
    ss_impute_valid   label impute            evaluation valid
    ss_plugin_loo     label plugin            evaluation loo

The oracle itself, ss_true_test, is `same_state_oracle_std` with five arms
from the reward tests (Results/reward_tests/raw/, reused, not rerun).

Every variant also logs the oracle d_k (pool label, held-out test RMSE) for
all five arms each round (RunControlIteration's LogSameStateOracle), after the
choice and for logging only. The CV error is not computed (ComputeCV=False):
no variant reads it.

The `valid` configuration labels a seeded 10% of the pool at round 0 and adds
it to the labelled set (RunControlIteration's ValidationProportion); the
`*_valid` variants score d_k on those points. The comparators are rerun from
the same start: the random arm (RandomArmSelector, the v2 arms {0.25, 0.5,
0.75}), fixed w in {0, 0.25, 0.5, 0.75, 1} and passive, with ComputeCV=False
(none of them reads the CV error, so their choices are unchanged by it).

ORACLE runs carry ORACLE in the file name and `oracle: True` in the pickle.
One pickle per (dataset, run, seed) under Results/label_free/raw/.

Usage (from the Code/ directory):
    # smoke test
    python -m utils.GRFPControls.RunLabelFree --local --workers 7 \\
        --datasets concrete_slump bodyfat mpg --seeds 20
    # one SLURM array task
    python -m utils.GRFPControls.RunLabelFree --TaskID $SLURM_ARRAY_TASK_ID --runs ...
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from utils.GRFPControls.ControlLoop import RunControlIteration
from utils.GRFPControls.RunControlsV2 import DATASETS, N_SEEDS, RUN_KWARGS, columnar

FIVE = [0.0, 0.25, 0.5, 0.75, 1.0]
VALID_PROPORTION = 0.10
BASE_PARAMS = {"mab_c": 2.0, "reward_scaling": "std", "mab_arms": FIVE, "forced_opening": False,
               "reward_form": "same_state_proxy"}
VARIANTS = {
    "ss_true_loo":     {"proxy_label": "true", "proxy_eval": "loo"},
    "ss_impute_loo":   {"proxy_label": "impute", "proxy_eval": "loo"},
    "ss_plugin_loo":   {"proxy_label": "plugin", "proxy_eval": "loo"},
    "ss_true_valid":   {"proxy_label": "true", "proxy_eval": "valid"},
    "ss_impute_valid": {"proxy_label": "impute", "proxy_eval": "valid"},
}
COMPARATORS = {
    "RandomArm (valid)":    ("RandomArmSelector", {}),
    "Passive (valid)":      ("PassiveLearningSelector", {}),
    "Fixed w=0.00 (valid)": ("WeightedGreedySamplingSelector", {"weight_strategy": "static", "w_x": 0.0}),
    "Fixed w=0.25 (valid)": ("WeightedGreedySamplingSelector", {"weight_strategy": "static", "w_x": 0.25}),
    "Fixed w=0.50 (valid)": ("WeightedGreedySamplingSelector", {"weight_strategy": "static", "w_x": 0.50}),
    "Fixed w=0.75 (valid)": ("WeightedGreedySamplingSelector", {"weight_strategy": "static", "w_x": 0.75}),
    "Fixed w=1.00 (valid)": ("WeightedGreedySamplingSelector", {"weight_strategy": "static", "w_x": 1.0}),
}
RUNS = list(VARIANTS) + list(COMPARATORS)    # sweep order: loo variants, valid variants, comparators
SEEDS_PER_TASK = 20


def default_out():
    return os.path.join(os.path.dirname(os.getcwd()), "Results", "label_free", "raw")


def is_oracle(run):
    return run in VARIANTS and VARIANTS[run]["proxy_label"] == "true"


def uses_valid(run):
    return run in COMPARATORS or VARIANTS[run]["proxy_eval"] == "valid"


def label(run):
    return run + (" (ORACLE)" if is_oracle(run) else "")


def out_path(out_root, dataset, run, seed):
    safe = run.replace(" (valid)", "_valid").replace(" ", "_").replace("=", "")
    return os.path.join(out_root, dataset, f"{safe}{'_ORACLE' if is_oracle(run) else ''}__seed{seed:03d}.pkl")


def run_one(dataset, run, seed, out_root):
    path = out_path(out_root, dataset, run, seed)
    if os.path.exists(path):
        return path, None
    if run in VARIANTS:
        sel_type, params = "WiGS_MAB_Selector", dict(BASE_PARAMS, **VARIANTS[run])
    else:
        sel_type, params = COMPARATORS[run]
    kwargs = dict(RUN_KWARGS, ComputeCV=False, LogSameStateOracle=run in VARIANTS,
                  ValidationProportion=VALID_PROPORTION if uses_valid(run) else None)
    t0 = time.time()
    out = RunControlIteration(DataFileInput=dataset, Seed=seed, SelectorType=sel_type,
                              selector_params=params, **kwargs)
    rec = {
        "dataset": dataset, "run": run, "label": label(run), "seed": seed, "oracle": is_oracle(run),
        "config": "valid" if uses_valid(run) else "v2",
        "arms": list(params.get("mab_arms", [0.25, 0.5, 0.75])) if "Fixed" not in run and "Passive" not in run else None,
        "curves": {m: np.asarray(v["RMSE"], dtype=float) for m, v in out["Curves"].items()},
        "state": columnar(out["SelectorStateHistory"]),
        "n_initial_train": out["n_initial_train"],
        "validation_indices": out["ValidationIndices"],
        "n_rounds": out["n_rounds"],
        "elapsed": time.time() - t0,
        "run_kwargs": dict(kwargs, selector_params=params),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rec, fh, protocol=4)
    os.replace(tmp, path)
    return path, rec["elapsed"]


def tasks(runs, datasets, n_seeds):
    """(dataset, run, seeds) per array task, in a fixed order."""
    chunks = [list(range(s, min(s + SEEDS_PER_TASK, n_seeds))) for s in range(0, n_seeds, SEEDS_PER_TASK)]
    return [(d, r, c) for r in runs for d in datasets for c in chunks]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--TaskID", type=int, help="1-based SLURM array index.")
    ap.add_argument("--local", action="store_true", help="Run every task here.")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--runs", nargs="+", default=RUNS, choices=RUNS)
    ap.add_argument("--n-tasks", action="store_true", help="Print the array size and exit.")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_root = args.out or default_out()
    T = tasks(args.runs, args.datasets, args.seeds)

    if args.n_tasks:
        print(len(T))
        return

    if args.TaskID is not None:
        if not 1 <= args.TaskID <= len(T):
            raise SystemExit(f"TaskID {args.TaskID} outside 1..{len(T)}")
        dataset, run, seeds = T[args.TaskID - 1]
        print(f"--- {dataset} | {run} | seeds {seeds[0]}-{seeds[-1]} ---", flush=True)
        for s in seeds:
            _, el = run_one(dataset, run, s, out_root)
            print(f"    seed {s}: " + ("exists" if el is None else f"{el/60:.1f} min"), flush=True)
        return

    if not args.local:
        raise SystemExit("pass --TaskID (cluster) or --local")

    order = {d: i for i, d in enumerate(["dgp_three_regime", "dgp_two_regime", "qsar",
                                         "housing", "no2", "pm10", "mpg", "beer"])}
    jobs = sorted([(d, r, s) for d, r, seeds in T for s in seeds],
                  key=lambda j: (args.runs.index(j[1]), order.get(j[0], 99)))
    print(f"{len(jobs)} runs, {args.workers} workers -> {out_root}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one, d, r, s, out_root) for d, r, s in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            f.result()
            if i % 40 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
