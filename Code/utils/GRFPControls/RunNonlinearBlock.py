"""
Two new directions, smoke test: a nonlinear learner (Part 1) and block-level rewards (Part 2).

Part 1, random forest (ForestPredictor.py: 100 trees, sklearn defaults,
random_state = seed, n_jobs=1, oob_score=True) in every run, v2 protocol
otherwise; datasets concrete_slump, bodyfat, mpg, yacht, housing:

    rf_passive, rf_random_arm (five arms), rf_fixed_000 ... rf_fixed_100
                     comparators, run fresh with the forest
    rf_ss_true_test  same_state_oracle_std, five arms, full information, no
                     forced opening (as ss_true_test)                    ORACLE
    rf_boot_test     same_state_proxy, label "boot" (10 trees drawn each round,
                     their predictions at the candidate), evaluation "test"
                                                                         ORACLE
    rf_impute_test   label "impute" (y ~ N(yhat, s2), s2 from the out-of-bag
                     residuals of the 5 nearest labelled points, 5 draws),
                     evaluation "test"                                   ORACLE
    rf_boot_rand     label "boot", evaluation "rand" (out-of-bag error over the
                     initial points and the eps = 0.1 random queries)
    rf_boot_iw       label "boot", evaluation "iw" (importance-weighted
                     out-of-bag error, softmax query, tau = 1)

The same-state runs log the oracle d_k (pool label, test set) for every arm every
round (LogSameStateOracle).

Part 2, ridge (the v2 learner), BlockMAB.py, blocks of b = 10 arm-chosen
queries, five arms, one opening block per arm; datasets bodyfat, mpg, yacht,
housing, qsar:

    block_test       block drop on the test set                          ORACLE
    block_rand       block drop as LOO RMSE over the random evaluation points
                     (eps = 0.1), the same points at both ends of the block
    randarm_eps      the v2 random arm (three arms) with eps = 0.1 random
                     queries, the source of block_rand's baseline

Baselines (mean drop of the v2 random arm over the block's rounds): for
block_test the mean v2 random-arm test curve over 100 seeds
(Results/reward_tests/round_baselines/, tracked); for block_rand the
randarm_eps runs on seeds 0-19 of the same dataset, the LOO RMSE over each
run's evaluation points at the block's start, at the start and at the end.
randarm_eps therefore runs before block_rand.

Every run: ComputeCV=False; non-ORACLE runs with AssertNoTestAccess. One pickle
per (dataset, run, seed) under Results/nonlinear_block/raw/.

Usage (from the Code/ directory):
    python -m utils.GRFPControls.RunNonlinearBlock --local --workers 7 --runs ...
    python -m utils.GRFPControls.RunNonlinearBlock --TaskID $SLURM_ARRAY_TASK_ID   # CLUSTER_RUNS, one seed per task
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import sklearn

from utils.Auxiliary.DataFrameUtils import get_features_and_target
from utils.GRFPControls.ControlLoop import RunControlIteration, _load_dataset
from utils.GRFPControls.ForestPredictor import ForestPredictor
from utils.GRFPControls.RunControlsV2 import RUN_KWARGS, columnar
from utils.GRFPControls.RunRewardTests import LAMBDA
from utils.Selector.WiGS_MAB import ridge_hat

P1_DATASETS = ["concrete_slump", "bodyfat", "mpg", "yacht", "housing"]
P2_DATASETS = ["bodyfat", "mpg", "yacht", "housing", "qsar"]
N_SEEDS = 20
FIVE = [0.0, 0.25, 0.5, 0.75, 1.0]
TAU, EPS, BOOT_DRAWS, BLOCK = 1.0, 0.1, 10, 10

SS = {"mab_c": 2.0, "reward_scaling": "std", "mab_arms": FIVE, "forced_opening": False}
PROXY = dict(SS, reward_form="same_state_proxy", boot_draws=BOOT_DRAWS, query_tau=TAU, query_eps=EPS)
WGS = "WeightedGreedySamplingSelector"
RUNS = {
    "rf_passive":      (1, "PassiveLearningSelector", {}),
    "rf_random_arm":   (1, "RandomArmSelector", {"mab_arms": FIVE}),
    **{f"rf_fixed_{int(w * 100):03d}": (1, WGS, {"weight_strategy": "static", "w_x": w}) for w in FIVE},
    "rf_ss_true_test": (1, "WiGS_MAB_Selector", dict(SS, reward_form="same_state_oracle_std",
                                                     reward_source="test_oracle")),
    "rf_boot_test":    (1, "WiGS_MAB_Selector", dict(PROXY, proxy_label="boot", proxy_eval="test",
                                                     reward_source="test_oracle")),
    "rf_impute_test":  (1, "WiGS_MAB_Selector", dict(PROXY, proxy_label="impute", proxy_eval="test",
                                                     reward_source="test_oracle")),
    "rf_boot_rand":    (1, "WiGS_MAB_Selector", dict(PROXY, proxy_label="boot", proxy_eval="rand", query_mode="eps")),
    "rf_boot_iw":      (1, "WiGS_MAB_Selector", dict(PROXY, proxy_label="boot", proxy_eval="iw",
                                                     query_mode="softmax")),
    "randarm_eps":     (2, "RandomArmSelector", {"query_eps": EPS}),
    "block_test":      (2, "BlockMABSelector", {"mab_arms": FIVE, "mab_c": 2.0, "block_size": BLOCK,
                                                "eval_set": "test"}),
    "block_rand":      (2, "BlockMABSelector", {"mab_arms": FIVE, "mab_c": 2.0, "block_size": BLOCK,
                                                "eval_set": "rand", "query_eps": EPS}),
}
ORACLE_RUNS = ("rf_ss_true_test", "rf_boot_test", "rf_impute_test", "block_test")
SAME_STATE = ("rf_ss_true_test", "rf_boot_test", "rf_impute_test", "rf_boot_rand", "rf_boot_iw")
CLUSTER_RUNS = ("rf_boot_test", "rf_impute_test", "rf_boot_rand", "rf_boot_iw")
LOCAL_RUNS = tuple(r for r in RUNS if r not in CLUSTER_RUNS)


def default_out():
    return os.path.join(os.path.dirname(os.getcwd()), "Results", "nonlinear_block", "raw")


def baselines_dir():
    return os.path.join(os.path.dirname(os.getcwd()), "Results", "reward_tests", "round_baselines")


def is_oracle(run):
    return run in ORACLE_RUNS


def label(run):
    return run + (" (ORACLE)" if is_oracle(run) else "")


def datasets_of(run):
    return P1_DATASETS if RUNS[run][0] == 1 else P2_DATASETS


def out_path(out_root, dataset, run, seed):
    return os.path.join(out_root, dataset, f"{run}{'_ORACLE' if is_oracle(run) else ''}__seed{seed:03d}.pkl")


def run_kwargs(run):
    kw = dict(RUN_KWARGS, ComputeCV=False, AssertNoTestAccess=not is_oracle(run),
              LogSameStateOracle=run in SAME_STATE)
    if RUNS[run][0] == 1:
        kw["ModelType"] = "ForestPredictor"
    return kw


### Block baselines ###
class TestBlockBaseline:
    """Mean drop of the v2 random arm's test RMSE from round t1 to round t2 (100 seeds, tracked array)."""

    def __init__(self, dataset):
        self.b = np.load(os.path.join(baselines_dir(), f"error_{dataset}.npz"))["b"]

    def __call__(self, t1, t2):
        return float(self.b[t1] - self.b[t2])


class RandBlockBaseline:
    """
    Mean over the randarm_eps runs (seeds 0-19) of E(t1) - E(t2), E(t) the ridge LOO RMSE with the run's labelled
    set at round t over its evaluation points at round t1 (initial points plus the eps-round queries before t1).
    """

    def __init__(self, dataset, out_root, seeds=range(N_SEEDS)):
        df = _load_dataset(dataset)
        self.runs = []
        for s in seeds:
            p = out_path(out_root, dataset, "randarm_eps", s)
            if not os.path.exists(p):
                raise FileNotFoundError(f"block_rand needs the randarm_eps runs first: {p}")
            with open(p, "rb") as fh:
                r = pickle.load(fh)
            order = list(r["initial_train"]) + list(r["selected"])
            X, y = get_features_and_target(df=df.loc[order], target_column_name="Y")
            self.runs.append((X.values.astype(float), y.values.astype(float), r["n_initial_train"],
                              np.asarray(r["state"]["eps_round"], dtype=bool)))
        self.cache = {}

    def _E(self, i, t, t1):
        key = (i, t, t1)
        if key not in self.cache:
            X, y, n0, eps = self.runs[i]
            rows = np.concatenate([np.arange(n0), n0 + np.flatnonzero(eps[:t1])]).astype(int)
            fitted, omh, _ = ridge_hat(X[:n0 + t], y[:n0 + t], LAMBDA)
            self.cache[key] = float(np.sqrt(np.mean(((y[:n0 + t] - fitted) / omh)[rows] ** 2)))
        return self.cache[key]

    def __call__(self, t1, t2):
        return float(np.mean([self._E(i, t1, t1) - self._E(i, t2, t1) for i in range(len(self.runs))]))


def selector_params(run, dataset, out_root):
    params = dict(RUNS[run][2])
    if run == "block_test":
        params["block_baseline"] = TestBlockBaseline(dataset)
    elif run == "block_rand":
        params["block_baseline"] = RandBlockBaseline(dataset, out_root)
    return params


def run_one(dataset, run, seed, out_root):
    path = out_path(out_root, dataset, run, seed)
    if os.path.exists(path):
        return path, None
    part, sel, _ = RUNS[run]
    params, kwargs = selector_params(run, dataset, out_root), run_kwargs(run)
    t0 = time.time()
    out = RunControlIteration(DataFileInput=dataset, Seed=seed, SelectorType=sel, selector_params=params, **kwargs)
    shown = {k: (type(v).__name__ if k == "block_baseline" else v) for k, v in params.items()}
    rec = {
        "dataset": dataset, "run": run, "label": label(run), "seed": seed, "oracle": is_oracle(run), "part": part,
        "arms": list(params.get("mab_arms", [0.25, 0.5, 0.75])) if sel != WGS and sel != "PassiveLearningSelector"
        else None,
        "learner": ForestPredictor(seed).settings() if part == 1 else {"class": "sklearn.linear_model.Ridge",
                                                                         "alpha": LAMBDA},
        "sklearn": sklearn.__version__,
        "curves": {m: np.asarray(v["RMSE"], dtype=float) for m, v in out["Curves"].items()},
        "state": columnar(out["SelectorStateHistory"]),
        "blocks": out["SelectorFinalCredits"] if sel == "BlockMABSelector" else None,
        "labels_per_round": np.asarray(out["LabelsPerRound"], dtype=int),
        "selected": np.asarray(out["SelectedObservationHistory"], dtype=float),
        "initial_train": list(out["InitialTrainIndices"]),
        "n_initial_train": out["n_initial_train"],
        "test_reads": dict(out["TestReads"]),
        "n_rounds": out["n_rounds"],
        "elapsed": time.time() - t0,
        "run_kwargs": dict(kwargs, selector_type=sel, selector_params=shown),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rec, fh, protocol=4)
    os.replace(tmp, path)
    return path, rec["elapsed"]


def tasks(runs, n_seeds=N_SEEDS):
    """(dataset, run, seed) per cluster array task: one seed each, the slowest datasets first."""
    order = {d: i for i, d in enumerate(["housing", "mpg", "yacht", "bodyfat", "concrete_slump", "qsar"])}
    return sorted([(d, r, s) for r in runs for d in datasets_of(r) for s in range(n_seeds)],
                  key=lambda j: (order[j[0]], runs.index(j[1]), j[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--TaskID", type=int, help="1-based SLURM array index over CLUSTER_RUNS.")
    ap.add_argument("--local", action="store_true")
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--runs", nargs="+", default=list(LOCAL_RUNS), choices=list(RUNS))
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--n-tasks", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_root = args.out or default_out()

    if args.n_tasks or args.TaskID is not None:
        T = tasks(list(CLUSTER_RUNS), args.seeds)
        if args.n_tasks:
            print(len(T))
            return
        if not 1 <= args.TaskID <= len(T):
            raise SystemExit(f"TaskID {args.TaskID} outside 1..{len(T)}")
        d, run, s = T[args.TaskID - 1]
        print(f"--- {d} | {run} | seed {s} ---", flush=True)
        _, el = run_one(d, run, s, out_root)
        print("    exists" if el is None else f"    {el / 60:.1f} min", flush=True)
        return

    if not args.local:
        raise SystemExit("pass --TaskID (cluster) or --local")
    # randarm_eps first: block_rand's baseline reads it.
    phases = [[r for r in args.runs if r == "randarm_eps"], [r for r in args.runs if r != "randarm_eps"]]
    for runs in phases:
        if not runs:
            continue
        jobs = tasks(runs, args.seeds)
        print(f"{len(jobs)} runs ({', '.join(runs)}), {args.workers} workers -> {out_root}", flush=True)
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(run_one, d, r, s, out_root) for d, r, s in jobs]
            for i, f in enumerate(as_completed(futs), 1):
                f.result()
                if i % 20 == 0 or i == len(jobs):
                    print(f"  {i}/{len(jobs)}  {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
