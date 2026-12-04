"""
Instrumented learning loop for the GRFP control experiments (Experiment A).

Mirrors `Code/utils/Main/LearningProcedure.py` step for step, with two
additions and no substitutions:

  * the per-round metric is test RMSE on a held-out set (the paper's metric),
    instead of troy-branch's full-pool error;
  * the arm index, the per-round reward, and each arm's running empirical mean
    are logged every round.

The reward handed to the selector is unchanged: the per-step drop in 5-fold CV
RMSE on the labeled set, from the repo's own `get_cv_rmse`. troy-branch's
fallback when CV is undefined (fewer than 2k labeled points) is kept as-is --
it uses *train* RMSE, so no test information ever reaches the reward.
"""

### Import functions ###
from utils.GRFPControls import _bootstrap  # noqa: F401  (installs optional-dep stubs)

import inspect
import random

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from utils.Auxiliary.LoadDataSet import LoadData
from utils.Auxiliary.DataFrameUtils import get_features_and_target
from utils.Prediction.CrossValidation import get_cv_rmse
from utils.Prediction.RidgeRegressionPredictor import RidgeRegressionPredictor
from utils.Prediction.FullPoolError import FullPoolErrorFunction
from utils.Selector.GreedySamplingSelector import GreedySamplingSelector
from utils.Selector.PassiveLearningSelector import PassiveLearningSelector
from utils.Selector.WeightedGreedySamplingSelector import WeightedGreedySamplingSelector
from utils.Selector.WiGS_MAB import WiGS_MAB_Selector
from utils.Selector.EGALSelector import EGALSelector
from utils.Selector.EMCMSelector import EMCMSelector
from utils.Selector.QBCSelector import QBCSelector
from utils.Selector.UncertaintySamplingSelector import UncertaintySamplingSelector

from utils.GRFPControls.RandomArmSelector import RandomArmSelector
from utils.GRFPControls.ForestPredictor import ForestPredictor
from utils.GRFPControls.BlockMAB import BlockMABSelector
from utils.GRFPControls.ControlProtocol import (
    ControlTrainCandidateSplit,
    PaperTrainCandidateSplit,
    ControlTestSetError,
    standardize_features,
)

### Registry ###
_MODELS = {"RidgeRegressionPredictor": RidgeRegressionPredictor,
           # Nonlinear-learner test only (RunNonlinearBlock.py); takes the run's seed.
           "ForestPredictor": ForestPredictor}
_SELECTORS = {
    "GreedySamplingSelector": GreedySamplingSelector,
    "PassiveLearningSelector": PassiveLearningSelector,
    "WeightedGreedySamplingSelector": WeightedGreedySamplingSelector,
    "WiGS_MAB_Selector": WiGS_MAB_Selector,
    "RandomArmSelector": RandomArmSelector,
    "BlockMABSelector": BlockMABSelector,
    "EGALSelector": EGALSelector,
    "EMCMSelector": EMCMSelector,
    "QBCSelector": QBCSelector,
    "UncertaintySamplingSelector": UncertaintySamplingSelector,
}


def _register_sac():
    """SAC needs torch, which not every environment has. Import it lazily."""
    if "WiGS_SAC_Selector" in _SELECTORS:
        return True
    try:
        from utils.Selector.WiGS_SAC import WiGS_SAC_Selector
        _SELECTORS["WiGS_SAC_Selector"] = WiGS_SAC_Selector
        return True
    except Exception:
        return False

### Selectors that actually consume the reward signal ###
# Only WiGS_MAB_Selector (and its RandomArm control) read `current_rmse`; every
# other selector swallows it in **kwargs. `get_cv_rmse` uses a fixed
# KFold(random_state=42) and so draws nothing from the global RNG stream, which
# means skipping it for the reward-free selectors cannot change their splits,
# their choices or their curves -- it only avoids 5 wasted refits per round.
# `verify_cv_skip.py` asserts the curves are bit-identical either way.
_REWARD_CONSUMERS = {"WiGS_MAB_Selector", "RandomArmSelector", "WiGS_SAC_Selector"}
# WiGS_SAC_Selector puts `current_rmse` straight into its state vector and its
# reward, so skipping the CV feeds it NaN and the actor emits NaN -- a
# ValueError out of torch's Normal. Any selector added here must be checked for
# a `current_rmse` reference first; the skip is only sound for selectors that
# swallow it in **kwargs.


def _load_dataset(name):
    """
    Load a dataset, preferring a GRFP-controls-only one if it exists.

    Falls back to the repo's own LoadData, so every dataset the paper uses is
    read exactly as the paper reads it.
    """
    import os
    import pickle
    local = os.path.join(os.path.dirname(os.getcwd()),
                         "results_grfp_controls", "data", f"{name}.pkl")
    if os.path.exists(local):
        with open(local, "rb") as fh:
            return pickle.load(fh).dropna()
    return LoadData(name)


def RunControlIteration(DataFileInput,
                        Seed,
                        SelectorType,
                        selector_params=None,
                        CandidateProportion=0.99,
                        ModelType="RidgeRegressionPredictor",
                        regularization=0.01,
                        MaxIterations=None,
                        df=None,
                        ComputeCV=None,
                        Metric="test",
                        Protocol="repo",
                        TrainProportion=0.05,
                        Standardize=False,
                        cv_fallback_to_test=True,
                        LogFullPoolExclLabeled=False,
                        ValidationProportion=None,
                        LogSameStateOracle=False,
                        HoldoutProportion=None,
                        AssertNoTestAccess=False):
    """
    Runs one (dataset, seed, selector) control run and returns its logs.

    The seeding and split order replicate OneIterationFunction exactly --
    `random.seed` / `np.random.seed`, then load, then split -- so that for a
    given seed every selector sees the identical test set, initial labeled set
    and candidate pool.

    Args:
        DataFileInput (str): Dataset name under Data/processed.
        Seed (int): Replication seed.
        SelectorType (str): Key into the selector registry.
        selector_params (dict, optional): Extra selector kwargs.
        CandidateProportion (float): Paper's value is 0.99.
        ModelType (str): Paper's value is RidgeRegressionPredictor.
            "ForestPredictor" (GRFPControls/ForestPredictor.py, random_state =
            Seed) is the nonlinear-learner test's; with it, the oracle
            refits of a round (the selector's same-state evaluation and
            LogSameStateOracle) share one fit per candidate, which with a
            deterministic learner gives the same values.
        regularization (float): Paper's value is 0.01.
        MaxIterations (int, optional): Cap on rounds. None = run the pool to
            exhaustion, which is the paper's budget.
        df (pd.DataFrame, optional): Pre-loaded data, used by Experiment B.
        cv_fallback_to_test (bool): True (the original behaviour) substitutes
            the train RMSE when CV is undefined; False passes NaN to the
            selector. Same key and meaning as in LearningProcedure.
        LogFullPoolExclLabeled (bool): Also record the full-pool error on the
            not-yet-labelled points only (FullPoolErrorFunction with
            exclude_labeled=True) as Curves['full_pool_excl']. Off by default.
        ValidationProportion (float, optional): Label this share of the
            candidate pool at round 0 (round(share * pool size) points, drawn
            from a generator seeded by Seed + 400000, so the global stream is
            untouched) and add it to the labelled set; the selector gets
            their index labels as `validation_index`. Every selector run with
            the same seed and share starts from the same labelled set. Off by
            default.
        LogSameStateOracle (bool): After each selection, record in the
            selector's last state the held-out test RMSE after adding each
            arm's logged candidate, with its pool label, to the labelled set
            (`oracle_rmse_by_arm`) and the drop from this round's test RMSE
            (`oracle_d`). Logging only: it runs after `select` returns, and
            no selector reads it. Off by default.
        HoldoutProportion (float, optional): Label this share of the
            candidate pool at round 0 (round(share * pool size) points, the
            first of a permutation of the pool drawn from a generator seeded
            by Seed + 500000, so the global stream is untouched and a smaller
            share's points are among a larger share's) and hold it out: it
            leaves the pool, never enters the labelled set, and is passed to
            the selector as `holdout_data` (features and label) for scoring
            only. Every round checks that no held-out point is in the
            labelled set or the pool. The initial labelled set is the one
            without it. Not combinable with ValidationProportion. Off by
            default.
        AssertNoTestAccess (bool): Stop the run if the selector's path reads
            the test set (the test RMSE passed as its reward, or a test-set
            refit asked for by `select`). The reads are always counted in
            the output's `TestReads` (selector path and oracle logging, which
            is separate); the flag only makes a selector-path read an error.
            Off by default.

    Returns:
        dict with the test-metric curves and the per-round arm/reward logs.
    """
    selector_params = dict(selector_params or {})

    ### Set Up (identical order to OneIterationFunction) ###
    random.seed(Seed)
    np.random.seed(Seed)

    ### Load Data ###
    # GRFP-controls-only datasets (e.g. the manuscript's GMM Two-Regime DGP,
    # which the shipped Data/processed does not contain) live in a separate
    # directory so that nothing is added to the paper's input data.
    if df is None:
        df = _load_dataset(DataFileInput)

    ### Feature scaling ###
    # Deterministic, so it does not disturb the RNG stream the split consumes.
    if Standardize:
        df = standardize_features(df)

    ### Three-way split ###
    if Protocol == "paper":
        df_Train, df_Candidate, df_Test = PaperTrainCandidateSplit(
            df, TrainProportion=TrainProportion)
    else:
        df_Train, df_Candidate, df_Test = ControlTrainCandidateSplit(df, CandidateProportion)
    InitialTrainIndices = list(df_Train.index)

    ### Validation set labelled at round 0 (off by default) ###
    ValidationIndices = []
    if ValidationProportion:
        n_valid = int(round(ValidationProportion * len(df_Candidate)))
        if not 1 <= n_valid < len(df_Candidate):
            raise ValueError(f"ValidationProportion={ValidationProportion} gives {n_valid} of "
                             f"{len(df_Candidate)} pool points")
        pick = np.sort(np.random.default_rng(Seed + 400_000).choice(len(df_Candidate), n_valid, replace=False))
        df_Valid = df_Candidate.iloc[pick]
        df_Candidate = df_Candidate.drop(df_Valid.index)
        df_Train = pd.concat([df_Train, df_Valid])
        ValidationIndices = list(df_Valid.index)

    ### Held-out evaluation set labelled at round 0 (off by default) ###
    HoldoutIndices = []
    HoldoutRoundsChecked = 0
    if HoldoutProportion:
        if ValidationProportion:
            raise ValueError("HoldoutProportion and ValidationProportion cannot both be set")
        n_hold = int(round(HoldoutProportion * len(df_Candidate)))
        if not 1 <= n_hold < len(df_Candidate):
            raise ValueError(f"HoldoutProportion={HoldoutProportion} gives {n_hold} of "
                             f"{len(df_Candidate)} pool points")
        pick = np.sort(np.random.default_rng(Seed + 500_000).permutation(len(df_Candidate))[:n_hold])
        df_Holdout = df_Candidate.iloc[pick]
        df_Candidate = df_Candidate.drop(df_Holdout.index)
        HoldoutIndices = list(df_Holdout.index)

    ### Initialize Model ###
    ModelClass = _MODELS[ModelType]
    model_cfg = {"regularization": regularization, "Seed": Seed}
    model_init_args = {k: v for k, v in model_cfg.items()
                       if k in inspect.signature(ModelClass.__init__).parameters}
    predictor_model = ModelClass(**model_init_args)

    ### Initialize Selector ###
    if SelectorType == "WiGS_SAC_Selector" and SelectorType not in _SELECTORS:
        if not _register_sac():
            raise RuntimeError("WiGS_SAC_Selector needs torch, which is not importable here.")
    SelectorClass = _SELECTORS[SelectorType]
    sel_cfg = dict(selector_params)
    sel_cfg.setdefault("Seed", Seed)
    sel_cfg.setdefault("initial_candidate_size", len(df_Candidate))
    if ValidationIndices:
        sel_cfg.setdefault("validation_index", ValidationIndices)
    if HoldoutIndices:
        sel_cfg.setdefault("holdout_data", df_Holdout)
    sig = inspect.signature(SelectorClass.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        selector_init_args = sel_cfg
    else:
        selector_init_args = {k: v for k, v in sel_cfg.items() if k in sig.parameters}
    selector_model = SelectorClass(**selector_init_args)
    needs_reward = SelectorType in _REWARD_CONSUMERS if ComputeCV is None else ComputeCV
    # Diagnostic only: reward from the held-out test RMSE instead of CV.
    oracle_reward = getattr(selector_model, "reward_source", "cv") == "test_oracle"

    TestReads = {"selector": 0, "oracle_log": 0}

    def count_test_read(path, n=1):
        TestReads[path] += n
        if path == "selector" and AssertNoTestAccess:
            raise RuntimeError("the selector's path read the test set (AssertNoTestAccess)")

    def same_state_eval_for(df_Train, df_Candidate, path="selector", cache=None):
        """ORACLE: test RMSE after adding each candidate, with its pool label, to the labelled set."""
        def evaluate(index_labels):
            count_test_read(path, len(index_labels))
            rmse = []
            for idx in index_labels:
                if cache is not None and idx in cache:
                    rmse.append(cache[idx])
                    continue
                X_df, y_series = get_features_and_target(
                    df=pd.concat([df_Train, df_Candidate.loc[[idx]]]), target_column_name="Y")
                m = ModelClass(**model_init_args)
                m.fit(X_train_df=X_df, y_train_series=y_series)
                rmse.append(ControlTestSetError(InputModel=m, df_Test=df_Test)["RMSE"])
                if cache is not None:
                    cache[idx] = rmse[-1]
            return rmse
        return evaluate

    def label_eval_for(df_Train):
        """ORACLE: test RMSE after adding points with given features and labels (not pool labels) to the labelled set."""
        X_tr, y_tr = get_features_and_target(df=df_Train, target_column_name="Y")

        def evaluate(X_new, y_new):
            X_new = np.atleast_2d(np.asarray(X_new, dtype=float))
            count_test_read("selector", 1)
            X_df = pd.concat([X_tr, pd.DataFrame(X_new, columns=X_tr.columns)], ignore_index=True)
            y_series = pd.concat([y_tr, pd.Series(np.asarray(y_new, dtype=float).ravel(), name=y_tr.name)],
                                 ignore_index=True)
            m = ModelClass(**model_init_args)
            m.fit(X_train_df=X_df, y_train_series=y_series)
            return ControlTestSetError(InputModel=m, df_Test=df_Test)["RMSE"]
        return evaluate

    ### Logs ###
    # Both metrics are recorded every round. They cost one extra predict each
    # and are not comparable, so computing both once avoids a second full sweep
    # when the question changes from "does it generalise" to "what does the
    # manuscript's number say".
    Curves = {m: {'RMSE': [], 'MAE': [], 'R2': [], 'CC': []}
              for m in ('test', 'full_pool')
                       + (('full_pool_excl',) if LogFullPoolExclLabeled else ())}
    ArmLog = []
    SelectedObservationHistory = []
    LabelsPerRound = []
    cv_history = []

    ### Algorithm ###
    i = 0
    while True:

        ## 0. Held-out points in neither the labelled set nor the pool (held-out runs only) ##
        if HoldoutIndices:
            if df_Train.index.isin(HoldoutIndices).any() or df_Candidate.index.isin(HoldoutIndices).any():
                raise RuntimeError(f"round {i}: held-out points in the labelled set or the pool")
            HoldoutRoundsChecked += 1

        ## 1. Features / target of current training set ##
        X_train_df, y_train_series = get_features_and_target(df=df_Train, target_column_name="Y")

        ## 2. Fit ##
        predictor_model.fit(X_train_df=X_train_df, y_train_series=y_train_series)

        ## 3. Per-round metric ##
        # "test"      -- held-out test RMSE, which the manuscript's Evaluation
        #                Metrics section names as the global evaluation.
        # "full_pool" -- the repo's own FullPoolErrorFunction, imported
        #                unmodified. The manuscript's *quoted numbers* match this
        #                one, so the controls have to be scored on it too.
        both = {
            'test': ControlTestSetError(InputModel=predictor_model, df_Test=df_Test),
            'full_pool': FullPoolErrorFunction(InputModel=predictor_model,
                                               df_Train=df_Train,
                                               df_Candidate=df_Candidate),
        }
        if LogFullPoolExclLabeled:
            both['full_pool_excl'] = FullPoolErrorFunction(InputModel=predictor_model,
                                                           df_Train=df_Train,
                                                           df_Candidate=df_Candidate,
                                                           exclude_labeled=True)
        for mname, out in both.items():
            for metric_name, value in out.items():
                Curves[mname][metric_name].append(value)
        TestOutputs = both['full_pool' if Metric == 'full_pool' else 'test']

        ## 4. CV error (the bandit's reward signal -- unchanged) ##
        if oracle_reward:
            count_test_read("selector")
            current_cv_rmse = both['test']['RMSE']
        elif needs_reward:
            sklearn_model = predictor_model.model
            if sklearn_model is not None:
                current_cv_rmse = get_cv_rmse(sklearn_model, X_train_df, y_train_series, k=5)
            else:
                current_cv_rmse = np.nan
            if np.isnan(current_cv_rmse) and cv_fallback_to_test:
                # troy-branch fallback: train RMSE, never test #
                train_predictions = predictor_model.predict(X_train_df)
                current_cv_rmse = np.sqrt(mean_squared_error(y_train_series, train_predictions))
        else:
            current_cv_rmse = np.nan
        cv_history.append(current_cv_rmse)

        ## 5. Break conditions ##
        if len(df_Candidate) == 0:
            break
        if MaxIterations is not None and i >= MaxIterations:
            break

        ## 6. Sampling ##
        select_kwargs = {}
        round_cache = None if ModelType == "RidgeRegressionPredictor" else {}
        if getattr(selector_model, "needs_same_state_eval", False):
            select_kwargs["same_state_eval"] = same_state_eval_for(df_Train, df_Candidate, cache=round_cache)
        if getattr(selector_model, "needs_label_eval", False):
            select_kwargs["label_eval"] = label_eval_for(df_Train)
        SelectorFuncOutput = selector_model.select(df_Candidate=df_Candidate,
                                                   df_Train=df_Train,
                                                   Model=predictor_model,
                                                   current_rmse=current_cv_rmse,
                                                   **select_kwargs)

        ## 6b. ORACLE logging after the choice (off by default) ##
        if LogSameStateOracle:
            state = selector_model.state_history[-1]
            e_next = np.asarray(same_state_eval_for(df_Train, df_Candidate, "oracle_log", round_cache)(
                state["candidates_by_arm"]), dtype=float)
            state["oracle_rmse_by_arm"] = e_next
            state["oracle_d"] = both['test']['RMSE'] - e_next

        ## 7. Query ##
        QueryObservationIndex = SelectorFuncOutput["IndexRecommendation"]
        if len(QueryObservationIndex) == 0:
            break
        QueryObservation = df_Candidate.loc[QueryObservationIndex]
        SelectedObservationHistory.extend(QueryObservationIndex)
        LabelsPerRound.append(len(QueryObservationIndex))

        ## 8. Arm / reward instrumentation ##
        arm_values = getattr(selector_model, "arm_values", None)
        arm_counts = getattr(selector_model, "arm_counts", None)
        ArmLog.append({
            "round": i,
            "w_x": SelectorFuncOutput.get("w_x", np.nan),
            "arm_index": SelectorFuncOutput.get("arm_index",
                                                getattr(selector_model, "last_arm_pulled", np.nan)),
            "reward": SelectorFuncOutput.get("reward", np.nan),
            "cv_rmse": current_cv_rmse,
            "test_rmse": TestOutputs["RMSE"],
            "arm_values": None if arm_values is None else arm_values.copy(),
            "arm_counts": None if arm_counts is None else arm_counts.copy(),
        })

        ## 9. Update sets ##
        df_Train = pd.concat([df_Train, QueryObservation])
        df_Candidate = df_Candidate.drop(QueryObservationIndex)

        ## 10. Next round ##
        i += 1

    ### Credits still pending at the end (multi-step reward only; no choice depends on them) ###
    finalize = getattr(selector_model, "finalize", None)
    if callable(finalize):
        finalize(current_cv_rmse)

    ### Derive the realized reward for every logged round ###
    # WiGS_MAB_Selector keeps its reward internally and does not return it, and
    # the brief forbids editing that file. The reward it uses is exactly
    # `last_cv_rmse - current_cv_rmse`, so it is reconstructed here from the CV
    # trace and attributed to the arm that was pulled that round. For
    # RandomArmSelector, which does return its reward, the two agree exactly --
    # asserted in the verification script.
    for t, row in enumerate(ArmLog):
        if t + 1 < len(cv_history):
            row["reward_derived"] = float(cv_history[t] - cv_history[t + 1])
        else:
            row["reward_derived"] = np.nan

    return {
        "ErrorVecs": Curves['full_pool' if Metric == 'full_pool' else 'test'],
        "Curves": Curves,
        "ArmLog": ArmLog,
        "cv_history": cv_history,
        "SelectedObservationHistory": SelectedObservationHistory,
        "InitialTrainIndices": InitialTrainIndices,
        "ValidationIndices": ValidationIndices,
        "HoldoutIndices": HoldoutIndices,
        "HoldoutRoundsChecked": HoldoutRoundsChecked,
        "LabelsPerRound": LabelsPerRound,
        "TestReads": TestReads,
        "n_test": len(df_Test),
        "n_initial_train": len(InitialTrainIndices),
        "n_rounds": len(Curves['test']["RMSE"]),
        "SelectorStateHistory": getattr(selector_model, "state_history", None),
        "SelectorFinalCredits": getattr(selector_model, "final_credits", None),
    }
