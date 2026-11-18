"""
Level-based (area-contribution) reward test for the WiGS bandit.

Runs WiGS_MAB_Selector under the v2 protocol (reward_scaling="std",
cv_fallback_to_test=False, repo split, raw features, test RMSE) with one of
four reward forms (see WiGS_MAB_Selector.reward_form) and a reward source:

    reward_source="test_oracle"   error = held-out test RMSE   (ORACLE)
    reward_source="cv"            error = 5-fold CV RMSE

The round-matched baseline b(t) for level_bc and drop_rem is the mean over all
v2 random-arm runs on the same dataset (Results/controls_v2/raw/), of the test
curve for the oracle source or the logged CV RMSE for the cv source. That uses
other runs on the same dataset, so those forms are diagnostics, not methods.

One pickle per (dataset, form, source, seed) under
Results/level_reward/raw/; oracle runs carry ORACLE in the file name and
`oracle: True`.

Usage (from the Code/ directory), Step 1:
    python -m utils.GRFPControls.RunLevelReward --local --workers 7 \\
        --datasets concrete_slump bodyfat mpg --seeds 20 --source test_oracle
"""

from utils.GRFPControls import _bootstrap  # noqa: F401

import argparse
import glob
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from utils.GRFPControls.ControlLoop import RunControlIteration
from utils.GRFPControls.RunControlsV2 import RUN_KWARGS
from utils.GRFPControls.RunControlsV2 import default_out as v2_out

FORMS = ["drop", "level", "level_bc", "drop_rem"]
SOURCES = ["test_oracle", "cv"]
BASE_PARAMS = {"mab_c": 2.0, "reward_scaling": "std"}


def default_out():
    return os.path.join(os.path.dirname(os.getcwd()), "Results", "level_reward", "raw")


def label(form, source):
    return f"MAB {form} ({'ORACLE test' if source == 'test_oracle' else 'cv'})"


def out_path(out_root, dataset, form, source, seed):
    tag = "ORACLE" if source == "test_oracle" else "cv"
    return os.path.join(out_root, dataset, f"MAB_{form}_{tag}__seed{seed:03d}.pkl")


def baseline(dataset, source):
    """Mean random-arm error per round over every v2 seed on this dataset."""
    rows = []
    for p in glob.glob(os.path.join(v2_out("v2"), dataset, "RandomArm_v2__seed*.pkl")):
        with open(p, "rb") as fh:
            r = pickle.load(fh)
        rows.append(r["curves"]["test"] if source == "test_oracle"
                    else np.asarray(r["state"]["current_rmse"], dtype=float))
    if not rows:
        raise SystemExit(f"no v2 random-arm runs for {dataset}")
    n = min(len(x) for x in rows)
    with np.errstate(invalid="ignore"):
        b = np.nanmean(np.vstack([x[:n] for x in rows]), axis=0)
    return b, len(rows)


def run_one(dataset, form, source, seed, out_root, b, T):
    path = out_path(out_root, dataset, form, source, seed)
    if os.path.exists(path):
        return path, None
    params = dict(BASE_PARAMS, reward_form=form, reward_source=source)
    if form in ("level_bc", "drop_rem"):
        params.update(reward_baseline=b, total_rounds=T)
    t0 = time.time()
    out = RunControlIteration(DataFileInput=dataset, Seed=seed,
                              SelectorType="WiGS_MAB_Selector",
                              selector_params=params, **RUN_KWARGS)
    sh = out["SelectorStateHistory"]
    rec = {
        "dataset": dataset, "selector": label(form, source), "form": form,
        "source": source, "seed": seed, "oracle": source == "test_oracle",
        "curves": {m: np.asarray(v["RMSE"], dtype=float) for m, v in out["Curves"].items()},
        "state": {k: np.asarray([s[k] for s in sh]) for k in sh[0]},
        "total_rounds": T,
        "elapsed": time.time() - t0,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rec, fh, protocol=4)
    os.replace(tmp, path)
    return path, rec["elapsed"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", required=True)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--forms", nargs="+", default=FORMS, choices=FORMS)
    ap.add_argument("--source", nargs="+", default=["test_oracle"], choices=SOURCES)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out_root = args.out or default_out()

    jobs = []
    for d in args.datasets:
        for src in args.source:
            b, n_b = baseline(d, src)
            T = len(b)        # error evaluations per run, rounds 0..T-1
            print(f"{d} [{src}]: baseline from {n_b} random-arm runs, T={T}", flush=True)
            jobs += [(d, f, src, s, out_root, b, T) for f in args.forms for s in range(args.seeds)]
    print(f"{len(jobs)} runs, {args.workers} workers -> {out_root}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for i, f in enumerate(as_completed([ex.submit(run_one, *j) for j in jobs]), 1):
            f.result()
            if i % 40 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}  {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
