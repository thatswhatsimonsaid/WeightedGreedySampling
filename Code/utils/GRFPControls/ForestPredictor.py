"""
Random-forest learner for the GRFP nonlinear-learner test (RunNonlinearBlock.py).

sklearn RandomForestRegressor with 100 trees and sklearn's defaults otherwise
(max_features=1.0, min_samples_leaf=1, bootstrap=True), random_state = the run's
seed (every fit of a run, including refits, uses the same random_state),
n_jobs=1 (the fitted forest is the same as with n_jobs=-1; one core per run so
parallel runs do not oversubscribe), oob_score=True (adds the out-of-bag
predictions; the trees are unchanged).

Unlike Code/utils/Prediction/RandomForestRegressorPredictor.py (the paper
pipeline's wrapper, not changed), it never seeds the global NumPy RNG, and it
fits and predicts on plain arrays.

Out-of-bag predictions: `oob(forest, n)` returns sklearn's oob_prediction_ with
NaN where a point is in every tree's bootstrap sample (sklearn would return 0
there); the per-point counts come from the same index generator sklearn uses.
"""

import warnings

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble._forest import _generate_unsampled_indices, _get_n_samples_bootstrap

N_ESTIMATORS = 100


def oob_counts(forest, n):
    """Number of trees for which each of the n training points is out of bag."""
    nb = _get_n_samples_bootstrap(n, forest.max_samples)
    counts = np.zeros(n, dtype=int)
    for tree in forest.estimators_:
        counts[_generate_unsampled_indices(tree.random_state, n, nb)] += 1
    return counts


def oob(forest, n):
    """Out-of-bag prediction per training point; NaN where no tree has it out of bag."""
    pred = np.asarray(forest.oob_prediction_, dtype=float).ravel().copy()
    pred[oob_counts(forest, n) == 0] = np.nan
    return pred


class ForestPredictor:
    """Random forest with fixed settings; see the module docstring."""

    is_forest = True

    def __init__(self, Seed: int, n_estimators: int = N_ESTIMATORS, **kwargs):
        self.Seed = int(Seed)
        self.n_estimators = int(n_estimators)
        self.model = None
        self.n_train = 0

    def settings(self):
        return {"class": "sklearn.ensemble.RandomForestRegressor", "n_estimators": self.n_estimators,
                "random_state": self.Seed, "n_jobs": 1, "oob_score": True, "other": "sklearn defaults"}

    def new_fit(self, X, y):
        """A forest with this learner's settings fitted on (X, y), arrays; the learner itself is unchanged."""
        f = RandomForestRegressor(n_estimators=self.n_estimators, random_state=self.Seed, n_jobs=1, oob_score=True)
        with warnings.catch_warnings():
            # Few labelled points: some have no out-of-bag tree (handled by `oob`), and R^2 can be undefined.
            warnings.simplefilter("ignore")
            f.fit(np.asarray(X, dtype=float), np.asarray(y, dtype=float))
        return f

    def fit(self, X_train_df, y_train_series):
        self.model = self.new_fit(X_train_df, y_train_series)
        self.n_train = len(y_train_series)

    def predict(self, X_data_df):
        return self.model.predict(np.asarray(X_data_df, dtype=float))

    def oob_prediction(self):
        return oob(self.model, self.n_train)
