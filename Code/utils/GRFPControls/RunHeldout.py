"""
Held-out validation set as the evaluation set of the same-state bandit.

Every variant is `same_state_oracle_std` with five arms (full information,
d_k standardized across arms each round, no forced opening pulls, mab_c=2.0,
reward_scaling="std", v2 protocol) with only d_k changed: WiGS_MAB_Selector's
reward_form="same_state_proxy" with proxy_eval="holdout", so d_k is the RMSE
on a held-out set before less after adding arm k's candidate to the labelled
set (refit on the labelled set only), with

    ho_true_05      label true    (ORACLE label)  held-out share 5%
    ho_true_10      label true    (ORACLE label)  held-out share 10%
    ho_impute_05    label impute                  held-out share 5%
    ho_impute_10    label impute                  held-out share 10%

The held-out set is round(h * pool) points of the v2 pool, labelled at round 0
(RunControlIteration's HoldoutProportion: the first points of a permutation
seeded by Seed + 500000, so on a seed the 5% points are among the 10% points),
removed from the pool and never added to the labelled set; the initial
labelled set is v2's. Its labels count against the budget: a run has n_h fewer
rounds than the v2 run on its seed, and AnalyzeHeldout.py pairs it with the
v2 comparators at equal total labels. The comparators are not rerun.

Every run also logs the oracle d_k (pool label, held-out test RMSE) for all
five arms each round (RunControlIteration's LogSameStateOracle), after the
choice and for logging only. The CV error is not computed (ComputeCV=False):
no variant reads it.

ORACLE runs carry ORACLE in the file name and `oracle: True` in the pickle.
One pickle per (dataset, run, seed) under Results/heldout/raw/.

Usage (from the Code/ directory):
    # smoke test
    python -m utils.GRFPControls.RunHeldout --local --workers 7 \\
        --datasets concrete_slump bodyfat mpg yacht --seeds 20
    # one SLURM array task
    python -m utils.GRFPControls.RunHeldout --TaskID $SLURM_ARRAY_TASK_ID --runs ...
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
BASE_PARAMS = {"mab_c": 2.0, "reward_scaling": "std", "mab_arms": FIVE, "forced_opening": False,
               "reward_form": "same_state_proxy", "proxy_eval": "holdout"}
VARIANTS = {
    "ho_true_05":   {"proxy_label": "true", "holdout": 0.05},
    "ho_true_10":   {"proxy_label": "true", "holdout": 0.10},
    "ho_impute_05": {"proxy_label": "impute", "holdout": 0.05},
    "ho_impute_10": {"proxy_label": "impute", "holdout": 0.10},
}
RUNS = list(VARIANTS)
SMOKE_DATASETS = ["concrete_slump", "bodyfat", "mpg", "yacht"]
SEEDS_PER_TASK = 20


def default_out():
    return os.path.join(os.path.dirname(os.getcwd()), "Results", "heldout", "raw")


def is_oracle(run):
    return VARIANTS[run]["proxy_label"] == "true"


def label(run):
    return run + (" (ORACLE)" if is_oracle(run) else "")


def selector_params(run):
    return dict(BASE_PARAMS, proxy_label=VARIANTS[run]["proxy_label"])


def run_kwargs(run):
    return dict(RUN_KWARGS, ComputeCV=False, LogSameStateOracle=True, HoldoutProportion=VARIANTS[run]["holdout"])


def out_path(out_root, dataset, run, seed):
    return os.path.join(out_root, dataset, f"{run}{'_ORACLE' if is_oracle(run) else ''}__seed{seed:03d}.pkl")


def run_one(dataset, run, seed, out_root):
    path = out_path(out_root, dataset, run, seed)
    if os.path.exists(path):
        return path, None
    params, kwargs = selector_params(run), run_kwargs(run)
    t0 = time.time()
    out = RunControlIteration(DataFileInput=dataset, Seed=seed, SelectorType="WiGS_MAB_Selector",
                              selector_params=params, **kwargs)
    rec = {
        "dataset": dataset, "run": run, "label": label(run), "seed": seed, "oracle": is_oracle(run),
        "holdout": VARIANTS[run]["holdout"], "arms": list(FIVE),
        "curves": {m: np.asarray(v["RMSE"], dtype=float) for m, v in out["Curves"].items()},
        "state": columnar(out["SelectorStateHistory"]),
        "n_initial_train": out["n_initial_train"],
        "holdout_indices": out["HoldoutIndices"],
        "n_holdout": len(out["HoldoutIndices"]),
        "holdout_rounds_checked": out["HoldoutRoundsChecked"],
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
