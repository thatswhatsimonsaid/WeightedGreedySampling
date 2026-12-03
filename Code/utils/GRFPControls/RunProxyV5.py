"""
Proxy tests v5: unbiased evaluation sets and labels that do not come from the current fit.

Every variant is the five-arm same-state bandit of ss_true_test (arms {0, 0.25,
0.5, 0.75, 1}, full information, d_k standardized across arms each round, no
forced opening, mab_c=2.0, reward_scaling="std", v2 protocol, learner, initial
labelled set and budget); only d_k and the query change:

    iw_true       importance-weighted LOO, pool label        (ORACLE label)
    iw_boot       importance-weighted LOO, bootstrap labels
    iw_full       importance-weighted LOO, labels bought every 10th round
    rand_true     LOO over random evaluation queries, pool label (ORACLE label)
    rand_boot     LOO over random evaluation queries, bootstrap labels
    rand_full     LOO over random evaluation queries, labels bought every 10th round
    ctrl_softmax  ss_true_test with the softmax query of "iw"    (ORACLE)
    ctrl_eps      ss_true_test with the eps = 0.1 random queries of "rand" (ORACLE)

WiGS_MAB_Selector's same_state_proxy (proxy_eval "iw" / "rand", proxy_label
"true" / "boot" / "full") and query_mode ("softmax", tau = 1; "eps", eps = 0.1);
B = 10 bootstrap fits, full-label rounds 0, 10, 20, ... Choices settled with Troy:
on an eps round every arm is scored and credited as usual; the points labelled on
a full-label round get, under "iw", q = the mean over the arms proposing the point
of that arm's softmax probability for it, and are not evaluation points under
"rand"; the "full" curves are put on the label axis by carrying the test RMSE
forward through a full-label round (AnalyzeProxyV5.py).

Every run logs the oracle d_k (pool label, test set) for all five arms every
round (LogSameStateOracle), after the choice and for logging only, and counts
test-set reads on the selector's path (RunControlIteration's TestReads); the
non-ORACLE variants run with AssertNoTestAccess, which stops a run on any such
read. The CV error is not computed (ComputeCV=False). ORACLE runs carry ORACLE in
the file name and `oracle: True` in the pickle. One pickle per (dataset, run,
seed) under Results/proxy_v5/raw/.

Usage (from the Code/ directory):
    # smoke test
    python -m utils.GRFPControls.RunProxyV5 --local --workers 7 \\
        --datasets concrete_slump bodyfat mpg yacht --seeds 20
    # one SLURM array task
    python -m utils.GRFPControls.RunProxyV5 --TaskID $SLURM_ARRAY_TASK_ID --runs ...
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
TAU, EPS, BOOT_DRAWS, FULL_EVERY = 1.0, 0.1, 10, 10
BASE_PARAMS = {"mab_c": 2.0, "reward_scaling": "std", "mab_arms": FIVE, "forced_opening": False,
               "query_tau": TAU, "query_eps": EPS, "boot_draws": BOOT_DRAWS, "full_every": FULL_EVERY}
PROXY = {"reward_form": "same_state_proxy"}
VARIANTS = {
    "iw_true":      dict(PROXY, proxy_eval="iw", proxy_label="true", query_mode="softmax"),
    "iw_boot":      dict(PROXY, proxy_eval="iw", proxy_label="boot", query_mode="softmax"),
    "iw_full":      dict(PROXY, proxy_eval="iw", proxy_label="full", query_mode="softmax"),
    "rand_true":    dict(PROXY, proxy_eval="rand", proxy_label="true", query_mode="eps"),
    "rand_boot":    dict(PROXY, proxy_eval="rand", proxy_label="boot", query_mode="eps"),
    "rand_full":    dict(PROXY, proxy_eval="rand", proxy_label="full", query_mode="eps"),
    "ctrl_softmax": dict(reward_form="same_state_oracle_std", reward_source="test_oracle", query_mode="softmax"),
    "ctrl_eps":     dict(reward_form="same_state_oracle_std", reward_source="test_oracle", query_mode="eps"),
}
ORACLE_RUNS = ("iw_true", "rand_true", "ctrl_softmax", "ctrl_eps")
RUNS = list(VARIANTS)
SEEDS_PER_TASK = 20


def default_out():
    return os.path.join(os.path.dirname(os.getcwd()), "Results", "proxy_v5", "raw")


def is_oracle(run):
    return run in ORACLE_RUNS


def label(run):
    return run + (" (ORACLE)" if is_oracle(run) else "")


def selector_params(run):
    return dict(BASE_PARAMS, **VARIANTS[run])


def run_kwargs(run):
    return dict(RUN_KWARGS, ComputeCV=False, LogSameStateOracle=True, AssertNoTestAccess=not is_oracle(run))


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
        "arms": list(FIVE),
        "curves": {m: np.asarray(v["RMSE"], dtype=float) for m, v in out["Curves"].items()},
        "state": columnar(out["SelectorStateHistory"]),
        "labels_per_round": np.asarray(out["LabelsPerRound"], dtype=int),
        "selected": np.asarray(out["SelectedObservationHistory"], dtype=float),
        "initial_train": list(out["InitialTrainIndices"]),
        "n_initial_train": out["n_initial_train"],
        "test_reads": dict(out["TestReads"]),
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
