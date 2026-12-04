### Libraries ###
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import rankdata
from utils.Auxiliary.DataFrameUtils import get_features_and_target

### Reward forms ###
# Credited at the next call to the arm pulled at the previous one, from the error passed in.
_PREVIOUS_PULL_FORMS = ("drop", "level", "level_bc", "drop_rem")
_VAR_REL_FORMS = ("var_collapse_rel", "var_collapse_rel_bc", "var_collapse_rel_ss")
_VAR_FORMS = ("var_collapse", "var_collapse_bc", "var_collapse_ss") + _VAR_REL_FORMS
_SAME_STATE_FORMS = ("same_state_oracle", "same_state_oracle_raw", "same_state_oracle_std",
                     "same_state_oracle_rank")
# Same-state comparison with the per-arm error drop estimated without the held-out test set.
_PROXY_FORMS = ("same_state_proxy",)
PROXY_LABELS = ("true", "impute", "plugin", "boot", "full")
PROXY_EVALS = ("loo", "valid", "holdout", "iw", "rand", "test")
# How the query is taken once the arm is chosen (full-information forms only).
QUERY_MODES = ("argmax", "softmax", "eps")
# Every arm is credited every round; counts are rewards received, equal across arms.
_FULL_INFO_FORMS = ("var_collapse_ss", "var_collapse_rel_ss") + _SAME_STATE_FORMS + _PROXY_FORMS
REWARD_FORMS = _PREVIOUS_PULL_FORMS + _VAR_FORMS + _SAME_STATE_FORMS + ("multistep",) + _PROXY_FORMS
STANDARDIZE_EPS = 1e-12


def standardize(d):
    """Per-round standardization across arms: (d - mean) / (sd + eps), sd with ddof=0."""
    return (d - d.mean()) / (d.std() + STANDARDIZE_EPS)


def centered_ranks(d):
    """Rank across arms, centred: +1 / 0 / -1 for the largest / middle / smallest of three; ties split."""
    return rankdata(d) - (len(d) + 1) / 2


def variance_drops(X_labeled, X_pool, cand_ilocs, lam):
    """
    Drop in the summed ridge predictive variance over the pool from labelling each candidate.

    v(x) = x^T (X^T X + lam I)^{-1} x, as in RidgeRegressionPredictor.predict_with_std
    (no intercept term). For candidate q = X_pool[i] the drop summed over the pool
    less q is, by Sherman-Morrison,
        sum_{x in pool, x != q} (x^T A^{-1} q)^2 / (1 + q^T A^{-1} q),
    with A = X_labeled^T X_labeled + lam I.

    Args:
        X_labeled (np.ndarray): Labelled design, n_labeled x d.
        X_pool (np.ndarray): Unlabelled pool, n_pool x d.
        cand_ilocs (list): Row positions in X_pool of the candidates.
        lam (float): Ridge penalty.

    Returns:
        np.ndarray: One drop per candidate.
    """
    X_labeled = np.asarray(X_labeled, dtype=float)
    X_pool = np.asarray(X_pool, dtype=float)
    A = X_labeled.T @ X_labeled + lam * np.eye(X_labeled.shape[1])
    Z = X_pool @ np.linalg.solve(A, X_pool[cand_ilocs].T)
    self_term = Z[cand_ilocs, np.arange(len(cand_ilocs))]
    return ((Z ** 2).sum(axis=0) - self_term ** 2) / (1.0 + self_term)


def pool_variance(X_labeled, X_pool, cand_ilocs, lam):
    """
    V_{t-1} for each candidate: the summed predictive variance over the pool less
    that candidate, before it is labelled (same v(x) as `variance_drops`).
    """
    X_labeled = np.asarray(X_labeled, dtype=float)
    X_pool = np.asarray(X_pool, dtype=float)
    A = X_labeled.T @ X_labeled + lam * np.eye(X_labeled.shape[1])
    v = np.einsum("ij,ji->i", X_pool, np.linalg.solve(A, X_pool.T))
    return v.sum() - v[cand_ilocs]


def relative_variance_drops(X_labeled, X_pool, cand_ilocs, lam):
    """
    (V_{t-1} - V_t) / V_{t-1} per candidate, both sums over the pool less the candidate.

    Returns (absolute drops, relative drops). The relative drop is 0 when the pool
    less the candidate is empty (the last query of a run).
    """
    drops = variance_drops(X_labeled, X_pool, cand_ilocs, lam)
    V = pool_variance(X_labeled, X_pool, cand_ilocs, lam)
    return drops, np.divide(drops, V, out=np.zeros_like(drops), where=V > 0)


def ridge_hat(X, Y, lam):
    """
    Ridge with an unpenalized intercept, the model sklearn's Ridge(alpha=lam) fits, in closed form
    from the SVD of the centred design X_c = U S V^T.

    Fitted values are mean(Y) + U diag(f) U^T (Y - mean(Y)) with f_j = s_j^2 / (s_j^2 + lam), and the
    leverages h_ii = 1/n + sum_j U_ij^2 f_j. 1 - h_ii is formed as
    sum_j U_ij^2 (1 - f_j) + (1 - 1/n - sum_j U_ij^2), which keeps its precision when h_ii is near 1.
    Exact leave-one-out residuals are then (Y_i - fitted_i) / (1 - h_ii), as for any penalized least
    squares fit with a fixed quadratic penalty.

    Args:
        X (np.ndarray): Design, n x p.
        Y (np.ndarray): Labels, n or n x J (J label vectors sharing the design).
        lam (float): Ridge penalty.

    Returns:
        (fitted, one_minus_h, predict): fitted values (shape of Y), 1 - h_ii (length n), and a function
        mapping rows m x p to predictions (m or m x J).
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    n = X.shape[0]
    xm = X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X - xm, full_matrices=False)
    s2 = s ** 2
    U2 = U ** 2
    one_minus_h = U2 @ (lam / (s2 + lam)) + (1.0 - 1.0 / n - U2.sum(axis=1))
    ym = Y.mean(axis=0)
    UtY = U.T @ (Y - ym)
    scale = (lambda v, A: v[:, None] * A) if Y.ndim == 2 else (lambda v, A: v * A)
    fitted = ym + U @ scale(s2 / (s2 + lam), UtY)
    coef = Vt.T @ scale(s / (s2 + lam), UtY)

    def predict(X_new):
        return ym + (np.asarray(X_new, dtype=float) - xm) @ coef
    return fitted, one_minus_h, predict


def loo_rmse(X, y, lam):
    """Exact leave-one-out RMSE of `ridge_hat` on (X, y)."""
    fitted, one_minus_h, _ = ridge_hat(X, y, lam)
    return float(np.sqrt(np.mean(((np.asarray(y, dtype=float) - fitted) / one_minus_h) ** 2)))


class WiGS_MAB_Selector:
    """
    Implements a WiGS selector using a Multi-Armed Bandit (MAB) for weight selection. 🤖

    Attributes:
        arms (list): The list of possible `w_x` values that can be chosen.
        mab_c (float): The exploration parameter for the UCB1 algorithm.
        arm_counts (np.ndarray): The number of times each arm has been pulled.
        arm_values (np.ndarray): The running average reward for each arm.
        iteration (int): The current selection step.
        last_arm_pulled (int): The index of the arm chosen in the previous step.
        last_rmse (float): The RMSE recorded from the previous step.
        reward_scaling (str): "none" (UCB1 bonus scaled by `mab_c`) or "std"
            (bonus scaled by the running standard deviation of the rewards).
        reward_history (list): Every reward computed so far, across all arms.
        state_history (list): One dict per `select` call with the bandit's state.
        reward_source (str): "cv" or "test_oracle"; read by the learning loop.
        reward_form (str): One of REWARD_FORMS.
        credit_counts (np.ndarray): Rewards received per arm (all forms but the
            previous-pull ones, which average over `arm_counts`).
        needs_same_state_eval (bool): The learning loop must pass `same_state_eval`.
        final_credits (list): Multi-step credits resolved by `finalize`.
    """

    ### Initialize ###
    def __init__(self,
                 mab_arms: list = None,
                 mab_c: float = 2.0,
                 reward_scaling: str = "none",
                 reward_source: str = "cv",
                 reward_form: str = "drop",
                 reward_baseline=None,
                 total_rounds: int = None,
                 credit_horizon: int = 1,
                 forced_opening: bool = True,
                 Seed: int = None,
                 proxy_label: str = "true",
                 proxy_eval: str = "loo",
                 validation_index=None,
                 impute_draws: int = 5,
                 impute_neighbors: int = 5,
                 holdout_data=None,
                 query_mode: str = "argmax",
                 query_tau: float = 1.0,
                 query_eps: float = 0.1,
                 boot_draws: int = 10,
                 full_every: int = 10,
                 **kwargs):
        
        """
        Initializes the WiGS_MAB_Selector.

        Args:
            mab_arms (list, optional): A list of floats between 0 and 1 representing the possible `w_x` values 
                (ie. the "arms" of the bandit).
            mab_c (float, optional): The exploration parameter `c` for the UCB1 algorithm.
                 Higher values encourage more exploration of less-tried arms.
                 Used only when `reward_scaling="none"`.
            reward_scaling (str, optional): "none" keeps the original bonus
                `mab_c * sqrt(ln t / n_k)`, which assumes rewards in [0, 1].
                "std" replaces it with `sigma_hat * sqrt(2 ln t / n_k)`, where
                `sigma_hat` is the standard deviation of all rewards so far, so
                the bonus is on the same scale as the rewards (RMSE drops in the
                units of y). Until three rewards exist the original bonus is used.
            reward_source (str, optional): Which RMSE the learning loop passes
                as `current_rmse`. "cv" (default) is the 5-fold CV RMSE on the
                labelled set. "test_oracle" is the held-out test RMSE, so the
                reward is the true per-round test-error drop. That is a
                diagnostic using information no real method has; it is only
                supported by the GRFP control loop, and its outputs are marked
                ORACLE.
            reward_form (str, optional): How the reward is formed from the
                error e_t observed at round t (the `current_rmse` passed in).
                "drop" (default): e_{t-1} - e_t.
                "level": -e_t, the error level, whose sum over a run is the
                    (negative) area; uncorrected for error falling over time.
                "level_bc": -(e_t - b(t)), with b(t) a round-matched baseline.
                "drop_rem": (T - t) * ((e_{t-1} - e_t) - (b(t-1) - b(t))),
                    the drop weighted by the rounds it stays in the area, less
                    the baseline's; same total as level_bc up to a constant.
                The forms below ignore `current_rmse` unless stated.
                "var_collapse": label-free. The drop in the ridge predictive
                    variance summed over the pool (less the queried point) from
                    labelling the pulled arm's candidate (`variance_drops`, with
                    the learner's own penalty), credited to that arm at once.
                "var_collapse_bc": the same less b(t), the mean variance drop at
                    round t of the random-arm runs (`reward_baseline`).
                "var_collapse_ss": full information. Every arm gets its own
                    candidate's variance drop less the mean over the arms, all
                    from the same labelled set.
                "same_state_oracle": ORACLE, full information. The learning loop
                    refits the learner on the labelled set plus each arm's
                    candidate (with its pool label) and returns the held-out
                    test RMSE e^(k); with d_k = e_{t-1} - e^(k), arm k gets
                    (T - t) * (d_k - mean_j d_j). Needs reward_source="test_oracle".
                "same_state_oracle_raw": as above, with
                    (T - t) * (d_k - (b(t-1) - b(t))) instead of the centring.
                "multistep": the arm pulled at round t gets
                    (T - t) * ((e_{t-1} - e_{t+k-1}) - (b(t-1) - b(t+k-1))),
                    k = `credit_horizon`, credited at round t + k - 1; credits
                    still pending when the run ends are resolved by `finalize`
                    with the last error. k = 1 is "drop_rem".
                "var_collapse_rel", "var_collapse_rel_bc": as "var_collapse" and
                    "var_collapse_bc" with the relative drop (V_{t-1} - V_t) / V_{t-1}
                    (`relative_variance_drops`), V the summed variance over the
                    pool less the queried point; the baseline is on that scale.
                "var_collapse_rel_ss": full information, each arm's relative drop
                    standardized across the arms that round (`standardize`).
                "same_state_oracle_std": as "same_state_oracle" with d_k
                    standardized across the arms that round and no (T - t) weight.
                "same_state_oracle_rank": the same with +1 / 0 / -1 for the arm
                    with the largest / middle / smallest d_k (`centered_ranks`).
                "same_state_proxy": full information, as "same_state_oracle_std"
                    (d_k standardized across the arms that round, no weight)
                    with d_k = error before - error after adding arm k's
                    candidate to the labelled set, taken without the held-out
                    test set: the candidate's label from `proxy_label` and the
                    error on the set from `proxy_eval`, both in closed form
                    (`ridge_hat`, the learner's own penalty). Ignores
                    `current_rmse`.
                Full-information forms choose the arm from earlier rounds'
                rewards, then credit every arm from the same state, so a round's
                rewards are used from the next round on, as in the bandit forms.
                Their UCB mean and bonus use the rewards received (equal across
                arms), so after the opening (see `forced_opening`) the choice is
                the argmax of the means. "multistep" averages over the credits
                received and keeps the pull count in the bonus.
            reward_baseline (array-like, optional): b(t) per round, required by
                "level_bc", "drop_rem", "same_state_oracle_raw" and "multistep"
                (mean error curve) and by "var_collapse_bc" / "var_collapse_rel_bc"
                (mean absolute / relative variance drop per round). Built from
                other runs on the same dataset, so the forms using it are
                diagnostics, not methods.
            total_rounds (int, optional): T, the number of error evaluations in
                a run (curve length); required by "drop_rem", "multistep",
                "same_state_oracle" and "same_state_oracle_raw".
            credit_horizon (int, optional): k for "multistep".
            forced_opening (bool, optional): True (default) pulls each arm once,
                in order, in the first rounds. False, for full-information forms
                only, uses the UCB index from round 0 with every arm at count 0
                and value 0. Ties of the index (equal to within 1e-9 relative)
                are logged per round as `ucb_tied`: at round 0, where every arm
                ties, the arm nearest the middle of `mab_arms` is pulled (w=0.5
                for three arms); later, one of the tied arms is drawn from a
                generator seeded by `Seed`, which leaves the global RNG alone.
            Seed (int, optional): Seeds that tie-break generator; the learning
                loop passes the run's seed. Unused when forced_opening=True.
                Also seeds the imputation draws of "same_state_proxy" (a
                separate generator, so neither touches the global RNG).
            proxy_label (str, optional): "same_state_proxy" only. The label
                given to each arm's candidate: "true" (its pool label; uses
                information no real method has, so runs are ORACLE), "impute"
                (y ~ N(yhat(x_k), s2(x_k)), yhat the current fit and s2 the
                mean squared leave-one-out residual of the `impute_neighbors`
                labelled points nearest x_k in standardized feature space;
                the drop is averaged over `impute_draws` draws, the same
                standard-normal draws for every arm in a round) or "plugin"
                (y = yhat(x_k)). "impute" and "plugin" never read pool labels.
            proxy_eval (str, optional): "same_state_proxy" only. The error the
                drop is taken on: "loo", the exact leave-one-out RMSE over the
                labelled points (the candidate is added to the training set,
                not to the points scored, so before and after are on the same
                points); "valid", the RMSE of the fit on the points in
                `validation_index` (labelled, and in the training set);
                "holdout", the RMSE on `holdout_data`, labelled points in
                neither the labelled set nor the pool (the fit before and the
                refits after use the labelled set only).
            validation_index (list, optional): Index labels of the validation
                points in the labelled set; required by proxy_eval="valid".
            impute_draws (int, optional): Label draws per candidate for "impute".
            impute_neighbors (int, optional): Nearest labelled points for s2(x_k).
            holdout_data (pd.DataFrame, optional): Features and "Y" of the
                held-out points; required by proxy_eval="holdout".
                Further "same_state_proxy" options:
                proxy_label="boot": the candidate's labels are the predictions
                    at it of `boot_draws` ridge fits on bootstrap resamples of
                    the labelled set (seeded by Seed + 700000); the drop is
                    averaged over them, each from the main model refit.
                proxy_label="full": every `full_every`-th round (rounds 0,
                    full_every, ...) all distinct arm candidates are labelled,
                    scored with their pool labels, credited and all added to
                    the labelled set; other rounds score and credit nothing.
                proxy_eval="iw": importance-weighted LOO RMSE over the
                    labelled points, sqrt(sum w_i e_i^2 / sum w_i), with
                    w_i = 1 / (pool size when queried * q_i), q_i the query's
                    draw probability (initial points: w_i = 1). Needs
                    query_mode="softmax".
                proxy_eval="rand": LOO RMSE over the initial points and the
                    points drawn at random on eps rounds. Needs
                    query_mode="eps".
            query_mode (str, optional): Full-information forms only. "argmax"
                (default) queries the pulled arm's candidate. "softmax" draws
                the query from the pool with probability proportional to
                exp(z / query_tau), z the pulled arm's WiGS score standardized
                across the pool. "eps" queries a uniform draw from the pool
                with probability query_eps, else the pulled arm's candidate;
                every arm is scored and credited on such rounds as usual.
                Draws from a generator seeded by Seed + 600000.
            query_tau, query_eps (float, optional): See `query_mode`.
                proxy_eval="test" (ORACLE evaluation set): the held-out test
                    RMSE, before = this round's (needs reward_source=
                    "test_oracle"), after = the learning loop's refit with the
                    candidate and its label (`label_eval`), averaged over the
                    label draws. Forest learner only.
                A random-forest learner (`is_forest`, GRFPControls/
                ForestPredictor.py) is handled by `_proxy_drops_forest`:
                "boot" labels are the predictions at the candidate of
                `boot_draws` of its trees (drawn without replacement each round,
                seeded by Seed + 700000, the same trees for every arm); "impute"
                takes s2 from out-of-bag residuals; "loo", "iw" and "rand" use
                out-of-bag predictions in place of leave-one-out ones, before
                (the current fit) and after (a refit with the candidate).
            boot_draws (int, optional): Bootstrap fits for proxy_label="boot".
            full_every (int, optional): Spacing of proxy_label="full" rounds.
            **kwargs: Accepts and ignores additional keyword arguments for consistency.
        """

        ## Set up MAB ##
        self.arms = mab_arms if mab_arms is not None else [0.25, 0.5, 0.75]
        self.mab_c = mab_c 
        if reward_scaling not in ("none", "std"):
            raise ValueError(f"reward_scaling must be 'none' or 'std', got {reward_scaling!r}")
        self.reward_scaling = reward_scaling
        if reward_source not in ("cv", "test_oracle"):
            raise ValueError(f"reward_source must be 'cv' or 'test_oracle', got {reward_source!r}")
        self.reward_source = reward_source
        if reward_form not in REWARD_FORMS:
            raise ValueError(f"reward_form must be one of {REWARD_FORMS}, got {reward_form!r}")
        if reward_form in ("level_bc", "drop_rem", "var_collapse_bc", "var_collapse_rel_bc",
                           "same_state_oracle_raw", "multistep") and reward_baseline is None:
            raise ValueError(f"reward_form={reward_form!r} needs reward_baseline")
        if reward_form in ("drop_rem", "multistep", "same_state_oracle",
                           "same_state_oracle_raw") and total_rounds is None:
            raise ValueError(f"reward_form={reward_form!r} needs total_rounds")
        if reward_form in _SAME_STATE_FORMS and reward_source != "test_oracle":
            raise ValueError(f"reward_form={reward_form!r} needs reward_source='test_oracle'")
        if int(credit_horizon) < 1:
            raise ValueError(f"credit_horizon must be >= 1, got {credit_horizon!r}")
        if not forced_opening and reward_form not in _FULL_INFO_FORMS:
            raise ValueError("forced_opening=False needs a full-information reward_form")
        if reward_form in _PROXY_FORMS:
            if proxy_label not in PROXY_LABELS or proxy_eval not in PROXY_EVALS:
                raise ValueError(f"proxy_label must be one of {PROXY_LABELS} and proxy_eval one of "
                                 f"{PROXY_EVALS}, got {proxy_label!r}, {proxy_eval!r}")
            if proxy_eval == "valid" and not validation_index:
                raise ValueError("proxy_eval='valid' needs validation_index")
            if proxy_eval == "holdout" and (holdout_data is None or len(holdout_data) == 0):
                raise ValueError("proxy_eval='holdout' needs holdout_data")
            if proxy_eval == "iw" and query_mode != "softmax":
                raise ValueError("proxy_eval='iw' needs query_mode='softmax'")
            if proxy_eval == "rand" and query_mode != "eps":
                raise ValueError("proxy_eval='rand' needs query_mode='eps'")
            if proxy_eval == "test" and reward_source != "test_oracle":
                raise ValueError("proxy_eval='test' needs reward_source='test_oracle'")
            if proxy_label == "full" and proxy_eval not in ("iw", "rand"):
                raise ValueError("proxy_label='full' is implemented for proxy_eval 'iw' and 'rand'")
        if query_mode not in QUERY_MODES:
            raise ValueError(f"query_mode must be one of {QUERY_MODES}, got {query_mode!r}")
        if query_mode != "argmax" and reward_form not in _FULL_INFO_FORMS:
            raise ValueError("query_mode other than 'argmax' needs a full-information reward_form")
        self.query_mode = query_mode
        self.query_tau = float(query_tau)
        self.query_eps = float(query_eps)
        self.boot_draws = int(boot_draws)
        self.full_every = int(full_every)
        self._query_rng = np.random.default_rng(None if Seed is None else Seed + 600_000)
        self._boot_rng = np.random.default_rng(None if Seed is None else Seed + 700_000)
        self._iw_weight = {}
        self._eval_points = set()
        self._started = False
        self._v5 = (query_mode != "argmax" or (reward_form in _PROXY_FORMS
                                                and (proxy_eval in ("iw", "rand") or proxy_label in ("boot", "full"))))
        self.proxy_label = proxy_label
        self.proxy_eval = proxy_eval
        self.validation_index = None if validation_index is None else list(validation_index)
        self.holdout_data = holdout_data
        self._holdout_Xy = None
        self.impute_draws = int(impute_draws)
        self.impute_neighbors = int(impute_neighbors)
        self._impute_rng = np.random.default_rng(None if Seed is None else Seed + 300_000)
        self._feature_center = None
        self._feature_scale = None
        self.reward_form = reward_form
        self.reward_baseline = None if reward_baseline is None else np.asarray(reward_baseline, dtype=float)
        self.total_rounds = total_rounds
        self.credit_horizon = int(credit_horizon)
        self.forced_opening = bool(forced_opening)
        self._tie_rng = np.random.default_rng(None if Seed is None else Seed + 200_000)
        self.needs_same_state_eval = reward_form in _SAME_STATE_FORMS
        self.needs_label_eval = reward_form in _PROXY_FORMS and proxy_eval == "test"
        
        # MAB state variables
        self.arm_counts = np.zeros(len(self.arms))
        self.arm_values = np.zeros(len(self.arms))
        self.iteration = 0
        self.last_arm_pulled = None
        self.last_rmse = None
        self.reward_history = []
        self.state_history = []
        self.credit_counts = np.zeros(len(self.arms))
        self.rmse_history = []
        self.pull_history = []
        self.final_credits = []
        self._rewards_this_round = np.full(len(self.arms), np.nan)

    ### Running-mean update for one reward (all forms but the previous-pull ones) ###
    def _credit(self, arm, reward):
        self.credit_counts[arm] += 1
        self.reward_history.append(reward)
        old_value = self.arm_values[arm]
        self.arm_values[arm] = old_value + (reward - old_value) / self.credit_counts[arm]
        self._rewards_this_round[arm] = reward
        return reward

    ### Argmax for forced_opening=False: round 0 takes the middle arm, later ties a seeded draw ###
    def _argmax_no_opening(self, scores):
        top = np.flatnonzero(np.isclose(scores, scores.max(), rtol=1e-9, atol=1e-12))
        if len(top) == 1:
            return int(top[0]), False
        if self.iteration == 0:
            mid = (len(self.arms) - 1) / 2
            return int(top[np.argmin(np.abs(top - mid))]), True
        return int(self._tie_rng.choice(top)), True

    ### Multi-step credit: the pull at round p, by the error drop from p to i ###
    def _resolve(self, p, i):
        e_p, e_i = self.rmse_history[p], self.rmse_history[i]
        if np.isnan(e_p) or np.isnan(e_i):
            return np.nan
        b = self.reward_baseline
        remaining = self.total_rounds - (p + 1)
        return self._credit(self.pull_history[p], remaining * ((e_p - e_i) - (b[p] - b[i])))

    ### Resolve the multi-step credits still pending when the run ends ###
    def finalize(self, final_rmse):
        """
        Called by the learning loop once, after the last query, with the final error.

        For "multistep" the pulls whose k-round window runs past the end are
        credited with the drop to the final error (k truncated). It changes
        no choice; the credits are kept in `final_credits`. A no-op otherwise.
        """
        if self.reward_form != "multistep":
            return
        self.rmse_history.append(final_rmse)
        i = self.iteration
        for p in range(max(0, i - self.credit_horizon), i):
            reward = self._resolve(p, i)
            self.final_credits.append({"pull_round": p, "arm": int(self.pull_history[p]), "reward": reward})

    ### Same-state proxy: each arm's error drop without the held-out test set ###
    def _proxy_drops(self, X_Train, y_Train, X_Candidate, df_Candidate, candidate_ilocs, lam):
        """
        d_k for "same_state_proxy": the error on the evaluation set (`proxy_eval`) before less after adding
        arm k's candidate, with the label from `proxy_label`, to the labelled set. Pool labels are read for
        proxy_label="true" only.

        Returns:
            (d, info): d per arm, and the logged pieces (error before, mean error after per arm, and for
            "impute" the prediction and noise estimate per arm).
        """
        X = X_Train.values.astype(float)
        y = y_Train.values.astype(float)
        n = len(X)
        fitted, one_minus_h, predict = ridge_hat(X, y, lam)
        loo_resid = (y - fitted) / one_minus_h
        if self.proxy_eval == "loo":
            rows = np.arange(n)
            before = float(np.sqrt(np.mean(loo_resid ** 2)))
        elif self.proxy_eval == "valid":
            rows = X_Train.index.get_indexer(self.validation_index)
            if (rows < 0).any():
                raise ValueError("validation points missing from the labelled set")
            before = float(np.sqrt(np.mean((y[rows] - fitted[rows]) ** 2)))
        elif self.proxy_eval == "iw":
            rows = np.arange(n)
            wts = np.array([self._iw_weight[i] for i in X_Train.index], dtype=float)
            before = float(np.sqrt(np.sum(wts * loo_resid ** 2) / wts.sum()))
        elif self.proxy_eval == "rand":
            rows = X_Train.index.get_indexer(list(self._eval_points))
            if (rows < 0).any():
                raise ValueError("evaluation points missing from the labelled set")
            before = float(np.sqrt(np.mean(loo_resid[rows] ** 2)))
        else:
            if self._holdout_Xy is None:
                Xh_df, yh_s = get_features_and_target(df=self.holdout_data, target_column_name="Y")
                if list(Xh_df.columns) != list(X_Train.columns):
                    raise ValueError("held-out features do not match the labelled set's")
                self._holdout_Xy = (Xh_df.values.astype(float), yh_s.values.astype(float))
            Xh, yh = self._holdout_Xy
            held = self.holdout_data.index
            if X_Train.index.isin(held).any() or X_Candidate.index.isin(held).any():
                raise ValueError("held-out points in the labelled set or the pool")
            before = float(np.sqrt(np.mean((yh - predict(Xh)) ** 2)))

        info = {}
        X_cand = X_Candidate.values.astype(float)
        unique = sorted(set(int(i) for i in candidate_ilocs))
        Xq = X_cand[unique]
        if self.proxy_label in ("true", "full"):
            Yq = df_Candidate["Y"].values[unique].astype(float)[:, None]
        elif self.proxy_label == "boot":
            draws = self._boot_rng.integers(0, n, size=(self.boot_draws, n))
            Yq = np.column_stack([ridge_hat(X[b], y[b], lam)[2](Xq) for b in draws])
            at = [unique.index(int(i)) for i in candidate_ilocs]
            info.update(boot_mean_by_arm=Yq.mean(axis=1)[at], boot_sd_by_arm=Yq.std(axis=1)[at])
        else:
            yhat = predict(Xq)
            if self.proxy_label == "plugin":
                Yq = yhat[:, None]
            else:
                if self._feature_center is None:
                    X_all = np.vstack([X, X_cand])
                    sd = X_all.std(axis=0)
                    self._feature_center, self._feature_scale = X_all.mean(axis=0), np.where(sd > 0, sd, 1.0)
                Z = (X - self._feature_center) / self._feature_scale
                Zq = (Xq - self._feature_center) / self._feature_scale
                m = min(self.impute_neighbors, n)
                nearest = np.argpartition(cdist(Zq, Z), m - 1, axis=1)[:, :m]
                s2 = (loo_resid ** 2)[nearest].mean(axis=1)
                z = self._impute_rng.standard_normal(self.impute_draws)
                Yq = yhat[:, None] + np.sqrt(s2)[:, None] * z[None, :]
                at = [unique.index(int(i)) for i in candidate_ilocs]
                info.update(impute_yhat_by_arm=yhat[at], impute_s2_by_arm=s2[at])

        after = {}
        for j, q in enumerate(unique):
            X_a = np.vstack([X, Xq[j]])
            Y_a = np.vstack([np.repeat(y[:, None], Yq.shape[1], axis=1), Yq[j][None, :]])
            fitted_a, one_minus_h_a, predict_a = ridge_hat(X_a, Y_a, lam)
            if self.proxy_eval == "holdout":
                resid = yh[:, None] - predict_a(Xh)
            else:
                resid = Y_a[rows] - fitted_a[rows]
                if self.proxy_eval in ("loo", "iw", "rand"):
                    resid = resid / one_minus_h_a[rows, None]
            if self.proxy_eval == "iw":
                after[q] = float(np.mean(np.sqrt((wts[:, None] * resid ** 2).sum(axis=0) / wts.sum())))
            else:
                after[q] = float(np.mean(np.sqrt(np.mean(resid ** 2, axis=0))))
        after_by_arm = np.array([after[int(i)] for i in candidate_ilocs])
        info.update(proxy_before=before, proxy_after_by_arm=after_by_arm)
        return before - after_by_arm, info

    ### Same-state proxy with a random-forest learner ###
    def _proxy_drops_forest(self, X_Train, y_Train, X_Candidate, df_Candidate, candidate_ilocs, Model,
                            current_rmse, label_eval):
        """
        d_k for "same_state_proxy" when the learner is a random forest (see the class docstring): the error on the
        evaluation set before less after adding arm k's candidate with its label, averaged over the label draws.
        Out-of-bag errors are taken, per draw, on the evaluation points that have an out-of-bag prediction both
        before and after. Pool labels are read for proxy_label="true" only.
        """
        if (self.proxy_label not in ("true", "impute", "plugin", "boot")
                or self.proxy_eval not in ("test", "loo", "iw", "rand")):
            raise ValueError(f"the forest proxy supports labels true/impute/plugin/boot and evaluation sets "
                             f"test/loo/iw/rand, got {self.proxy_label!r}, {self.proxy_eval!r}")
        from utils.GRFPControls.ForestPredictor import oob  # lazy: the selector module stays learner-free
        X = X_Train.values.astype(float)
        y = y_Train.values.astype(float)
        n = len(X)
        X_cand = X_Candidate.values.astype(float)
        unique = sorted(set(int(i) for i in candidate_ilocs))
        Xq = X_cand[unique]
        at = [unique.index(int(i)) for i in candidate_ilocs]
        info = {"y_sd": float(np.std(y))}
        oob0 = Model.oob_prediction() if (self.proxy_eval != "test" or self.proxy_label == "impute") else None

        if self.proxy_label == "true":
            Yq = df_Candidate["Y"].values[unique].astype(float)[:, None]
        elif self.proxy_label == "boot":
            trees = self._boot_rng.choice(len(Model.model.estimators_), self.boot_draws, replace=False)
            Yq = np.column_stack([Model.model.estimators_[b].predict(Xq) for b in trees])
            info.update(boot_trees=np.asarray(trees, dtype=float), boot_mean_by_arm=Yq.mean(axis=1)[at],
                        boot_sd_by_arm=Yq.std(axis=1)[at])
        else:
            yhat = Model.predict(Xq)
            if self.proxy_label == "plugin":
                Yq = yhat[:, None]
            else:
                if self._feature_center is None:
                    X_all = np.vstack([X, X_cand])
                    sd = X_all.std(axis=0)
                    self._feature_center, self._feature_scale = X_all.mean(axis=0), np.where(sd > 0, sd, 1.0)
                ok = np.isfinite(oob0)
                Z = (X[ok] - self._feature_center) / self._feature_scale
                Zq = (Xq - self._feature_center) / self._feature_scale
                r2 = ((y - oob0) ** 2)[ok]
                m = min(self.impute_neighbors, int(ok.sum()))
                if m > 0:
                    nearest = np.argpartition(cdist(Zq, Z), m - 1, axis=1)[:, :m]
                    s2 = r2[nearest].mean(axis=1)
                else:
                    s2 = np.zeros(len(unique))
                z = self._impute_rng.standard_normal(self.impute_draws)
                Yq = yhat[:, None] + np.sqrt(s2)[:, None] * z[None, :]
                info.update(impute_yhat_by_arm=yhat[at], impute_s2_by_arm=s2[at])

        if self.proxy_eval == "test":
            before = float(current_rmse)
            if not np.isfinite(before):
                raise ValueError("proxy_eval='test' needs this round's test RMSE as current_rmse")
            after_u = np.array([np.mean([label_eval(Xq[j], [Yq[j, b]]) for b in range(Yq.shape[1])])
                                for j in range(len(unique))])
            d_u = before - after_u
            info.update(proxy_before=before, proxy_after_by_arm=after_u[at])
            return d_u[at], info

        if self.proxy_eval == "rand":
            rows = X_Train.index.get_indexer(list(self._eval_points))
            if (rows < 0).any():
                raise ValueError("evaluation points missing from the labelled set")
        else:
            rows = np.arange(n)
        wts = (np.array([self._iw_weight[i] for i in X_Train.index], dtype=float)[rows]
               if self.proxy_eval == "iw" else np.ones(len(rows)))

        def err(pred, mask):
            e2 = (y[rows] - pred[rows]) ** 2
            return float(np.sqrt(np.sum(wts[mask] * e2[mask]) / np.sum(wts[mask]))) if mask.any() else np.nan
        ok0 = np.isfinite(oob0[rows])
        before = err(oob0, ok0)
        d_u, after_u = np.zeros(len(unique)), np.zeros(len(unique))
        for j in range(len(unique)):
            dd, aa = [], []
            for b in range(Yq.shape[1]):
                f = Model.new_fit(np.vstack([X, Xq[j]]), np.append(y, Yq[j, b]))
                p = oob(f, n + 1)[:n]
                mask = ok0 & np.isfinite(p[rows])
                aa.append(err(p, mask))
                dd.append(err(oob0, mask) - aa[-1])
            d_u[j], after_u[j] = np.mean(dd), np.mean(aa)
        info.update(proxy_before=before, proxy_after_by_arm=after_u[at], oob_missing=int((~ok0).sum()))
        return d_u[at], info

    ### Reward from the error observed this round ###
    def _form_reward(self, current_rmse):
        if self.reward_form == "drop":
            return self.last_rmse - current_rmse
        t, b = self.iteration, self.reward_baseline
        if self.reward_form == "level":
            return -current_rmse
        if self.reward_form == "level_bc":
            return -(current_rmse - b[t])
        remaining = self.total_rounds - t
        return remaining * ((self.last_rmse - current_rmse) - (b[t - 1] - b[t]))

    ### Select Observation ###
    def select(self,
               df_Candidate: pd.DataFrame, 
               Model=None, 
               df_Train: pd.DataFrame = None,
               current_rmse: float = None,
               same_state_eval=None,
               label_eval=None) -> dict:
        """
        Selects a point by first choosing a weight `w_x` via the MAB algorithm.

        Args:
            df_Candidate (pd.DataFrame): The pool of unlabeled data points.
            Model (object): A trained model with a `.predict()` method.
            df_Train (pd.DataFrame): The current set of labeled training data.
            auxiliary_columns (list, optional): Columns to exclude from features.
            current_rmse (float): The RMSE of the model *before* the current selection is made. 
                NaN means no reward is available this round (the CV RMSE was
                undefined and the loop did not substitute a fallback); the arm
                values are then left unchanged.
            same_state_eval (callable, optional): Same-state forms only. Maps a
                list of candidate index labels to the held-out test RMSE after
                adding each candidate, with its label, to the labelled set.

        Returns:
            dict: A dictionary containing the recommended point's index, in the
                format `{'IndexRecommendation': [index]}`.

        """
        
        ### Update values based on the reward from the last iteration ####
        reward = np.nan
        self._rewards_this_round = np.full(len(self.arms), np.nan)
        if self.reward_form == "multistep":
            if current_rmse is None:
                raise ValueError("MAB strategy requires 'current_rmse' to be passed.")
            self.rmse_history.append(current_rmse)
            p = self.iteration - self.credit_horizon
            if p >= 0:
                reward = self._resolve(p, self.iteration)
        elif (self.reward_form in _PREVIOUS_PULL_FORMS
              and self.last_arm_pulled is not None and self.last_rmse is not None):
            if current_rmse is None:
                raise ValueError("MAB strategy requires 'current_rmse' to be passed.")
            # A NaN on either side means no reward this round. The pull has
            # already been counted, so that arm's value is averaged over a count
            # that includes the unrewarded pull.
            if not (np.isnan(current_rmse) or np.isnan(self.last_rmse)):
                reward = self._form_reward(current_rmse)
                self.reward_history.append(reward)

                last_arm_idx = self.last_arm_pulled
                old_value = self.arm_values[last_arm_idx]
                new_count = self.arm_counts[last_arm_idx]
                self.arm_values[last_arm_idx] = old_value + (reward - old_value) / new_count
        self.last_rmse = current_rmse

        ### Calculate distances and normalize ###
        if df_Candidate.empty:
            return {"IndexRecommendation": []}
        
        X_Candidate, _ = get_features_and_target(df=df_Candidate, target_column_name="Y")
        X_Train, y_Train = get_features_and_target(df=df_Train, target_column_name="Y")
        if self._v5 and not self._started:
            # The initial labelled set: weight 1 (a uniform draw) and an evaluation point for "rand".
            self._started = True
            for idx in df_Train.index:
                self._iw_weight[idx] = 1.0
                self._eval_points.add(idx)
        d_nmX = cdist(X_Candidate.values, X_Train.values, metric='euclidean')
        Predictions = Model.predict(X_Candidate)
        d_nmY = cdist(Predictions.reshape(-1, 1), y_Train.values.reshape(-1, 1), metric='euclidean')
        
        epsilon = 1e-8
        d_prime_nmX = (d_nmX - d_nmX.min()) / (d_nmX.max() - d_nmX.min() + epsilon)
        d_prime_nmY = (d_nmY - d_nmY.min()) / (d_nmY.max() - d_nmY.min() + epsilon)

        ###Select an arm for the current step using UCB1 ###
        arm_to_pull = -1
        exploration_bonus = np.full(len(self.arms), np.nan)
        sigma_hat = np.nan
        ucb_tied = False
        if self.forced_opening and self.iteration < len(self.arms):
            arm_to_pull = self.iteration
        elif self.iteration == 0:
            # No forced opening: every arm is unobserved, so every UCB index is infinite.
            arm_to_pull, ucb_tied = self._argmax_no_opening(np.full(len(self.arms), np.inf))
        else:
            counts = self.credit_counts if self.reward_form in _FULL_INFO_FORMS else self.arm_counts
            safe_arm_counts = counts + epsilon
            if self.reward_scaling == "std" and len(self.reward_history) >= 3:
                sigma_hat = float(np.std(self.reward_history))
                exploration_bonus = sigma_hat * np.sqrt(2 * np.log(self.iteration) / safe_arm_counts)
            else:
                exploration_bonus = self.mab_c * np.sqrt(np.log(self.iteration) / safe_arm_counts)
            ucb_scores = self.arm_values + exploration_bonus
            if self.forced_opening:
                arm_to_pull = np.argmax(ucb_scores)
            else:
                arm_to_pull, ucb_tied = self._argmax_no_opening(ucb_scores)

        w_x = self.arms[arm_to_pull]
        w_y = 1.0 - w_x
        
        self.last_arm_pulled = arm_to_pull
        self.arm_counts[arm_to_pull] += 1

        ## Final Score and Selection ##
        # Every arm's candidate is computed, not only the pulled one's, so the
        # state log records what each arm would have queried this round.
        candidate_ilocs = []
        arm_scores = []
        for arm_w_x in self.arms:
            score_matrix = (arm_w_x * d_prime_nmX) + ((1.0 - arm_w_x) * d_prime_nmY)
            final_scores = score_matrix.min(axis=1)
            candidate_ilocs.append(np.argmax(final_scores))
            arm_scores.append(final_scores)
        best_candidate_iloc = candidate_ilocs[arm_to_pull]
        full_round = (self.reward_form in _PROXY_FORMS and self.proxy_label == "full"
                      and self.iteration % self.full_every == 0)
        if self.reward_form == "multistep":
            self.pull_history.append(arm_to_pull)

        ## Rewards formed at this round's state ##
        extra = {}
        if self.reward_form in _VAR_FORMS:
            lam = getattr(Model, "regularization", None)
            if lam is None:
                raise ValueError("variance rewards need a ridge learner exposing `regularization`")
            if self.reward_form in _VAR_REL_FORMS:
                drops, d = relative_variance_drops(X_Train.values, X_Candidate.values, candidate_ilocs, lam)
                extra["var_rel_drop_by_arm"] = d
            else:
                drops = d = variance_drops(X_Train.values, X_Candidate.values, candidate_ilocs, lam)
            if self.reward_form == "var_collapse_ss":
                for k, r in enumerate(drops - drops.mean()):
                    self._credit(k, r)
            elif self.reward_form == "var_collapse_rel_ss":
                for k, r in enumerate(standardize(d)):
                    self._credit(k, r)
            else:
                r = d[arm_to_pull]
                if self.reward_form in ("var_collapse_bc", "var_collapse_rel_bc"):
                    r = r - self.reward_baseline[self.iteration]
                self._credit(arm_to_pull, r)
            extra["var_drop_by_arm"] = drops
        elif self.reward_form in _SAME_STATE_FORMS:
            if same_state_eval is None:
                raise ValueError(f"reward_form={self.reward_form!r} needs `same_state_eval` from the learning loop")
            e_next = np.asarray(same_state_eval([df_Candidate.index[i] for i in candidate_ilocs]), dtype=float)
            d = current_rmse - e_next
            if self.reward_form == "same_state_oracle_std":
                rewards = standardize(d)
            elif self.reward_form == "same_state_oracle_rank":
                rewards = centered_ranks(d)
            else:
                t = self.iteration + 1
                remaining = self.total_rounds - t
                if self.reward_form == "same_state_oracle":
                    rewards = remaining * (d - d.mean())
                else:
                    b = self.reward_baseline
                    rewards = remaining * (d - (b[t - 1] - b[t]))
            for k, r in enumerate(rewards):
                self._credit(k, r)
            extra.update(same_state_rmse_by_arm=e_next, same_state_d=d)
        elif self.reward_form in _PROXY_FORMS:
            forest = getattr(Model, "is_forest", False)
            lam = getattr(Model, "regularization", None)
            if lam is None and not forest:
                raise ValueError("same_state_proxy needs a ridge learner exposing `regularization` or a forest")
            if self.proxy_eval == "test" and not forest:
                raise ValueError("proxy_eval='test' is implemented for the forest learner only")
            if forest:
                if self.proxy_label == "full":
                    raise ValueError("proxy_label='full' is not implemented for the forest learner")
                d, info = self._proxy_drops_forest(X_Train, y_Train, X_Candidate, df_Candidate, candidate_ilocs,
                                                   Model, current_rmse, label_eval)
                for k, r in enumerate(standardize(d)):
                    self._credit(k, r)
            elif self.proxy_label == "full" and not full_round:
                # Between full-label rounds nothing is scored or credited.
                d = np.full(len(self.arms), np.nan)
                info = {"proxy_before": np.nan, "proxy_after_by_arm": np.full(len(self.arms), np.nan)}
            else:
                d, info = self._proxy_drops(X_Train, y_Train, X_Candidate, df_Candidate, candidate_ilocs, lam)
                for k, r in enumerate(standardize(d)):
                    self._credit(k, r)
            extra.update(proxy_d_by_arm=d, **info)
        elif self.reward_form == "multistep":
            extra["credited_round"] = self.iteration - self.credit_horizon
        if not self.forced_opening:
            extra["ucb_tied"] = ucb_tied
        if self.reward_form in _VAR_FORMS + _SAME_STATE_FORMS + _PROXY_FORMS:
            reward = self._rewards_this_round[arm_to_pull]

        ## Query: the pulled arm's candidate, a draw (query_mode), or every candidate on a full-label round ##
        query_ilocs = [best_candidate_iloc]
        if self._v5:
            K, n_pool = len(self.arms), len(df_Candidate)
            qs, eps_round = [np.nan], False

            def draw_probs(s):
                z = (s - s.mean()) / (s.std() if s.std() > 0 else 1.0)
                e = np.exp((z - z.max()) / self.query_tau)
                return e / e.sum()
            if full_round:
                query_ilocs = sorted(set(int(i) for i in candidate_ilocs))
                qs = [np.nan] * len(query_ilocs)
                if self.query_mode == "softmax":
                    P = [draw_probs(s) for s in arm_scores]
                    qs = [float(np.mean([P[k][i] for k in range(K) if candidate_ilocs[k] == i])) for i in query_ilocs]
            elif self.query_mode == "softmax":
                p = draw_probs(arm_scores[arm_to_pull])
                i = int(self._query_rng.choice(n_pool, p=p))
                query_ilocs, qs = [i], [float(p[i])]
            elif self.query_mode == "eps" and self._query_rng.random() < self.query_eps:
                query_ilocs, eps_round = [int(self._query_rng.integers(n_pool))], True
            # Evaluation-set diagnostics at this round's state, before its queries join the labelled set.
            w = np.array([self._iw_weight.get(i, np.nan) for i in df_Train.index], dtype=float)
            queried = [df_Candidate.index[i] for i in query_ilocs]
            pad = lambda v: np.array(list(v) + [np.nan] * (K - len(v)), dtype=float)  # noqa: E731
            v5_state = {
                "full_round": full_round, "eps_round": eps_round, "pool_size": n_pool,
                "n_labelled": len(df_Train), "n_queried": len(queried),
                "queried": pad(queried), "queried_q": pad(qs),
                "iw_max_w": float(np.max(w) / np.sum(w)) if self.query_mode == "softmax" else np.nan,
                "iw_ess": float(np.sum(w) ** 2 / np.sum(w ** 2)) if self.query_mode == "softmax" else np.nan,
                "n_eval": len(self._eval_points),
            }
            if self.query_mode == "softmax":
                for idx, qq in zip(queried, qs):
                    self._iw_weight[idx] = 1.0 / (n_pool * qq)
            if eps_round:
                self._eval_points.add(queried[0])

        ## Log state ##
        state = {
            "iteration": self.iteration,
            "arm_pulled": int(arm_to_pull),
            "w_x": w_x,
            "reward": reward,
            "current_rmse": current_rmse,
            "cv_was_nan": bool(current_rmse is not None and np.isnan(current_rmse)),
            "arm_counts": self.arm_counts.copy(),
            "arm_values": self.arm_values.copy(),
            "bonus": np.asarray(exploration_bonus, dtype=float).copy(),
            "sigma_hat": sigma_hat,
            "candidates_by_arm": [df_Candidate.index[i] for i in candidate_ilocs],
        }
        if self.reward_form not in _PREVIOUS_PULL_FORMS:
            state.update({
                "rewards_by_arm": self._rewards_this_round.copy(),
                "credit_counts": self.credit_counts.copy(),
                "candidates_distinct": len(set(candidate_ilocs)) == len(self.arms),
                **extra,
            })
        if self._v5:
            state.update(v5_state)
        self.state_history.append(state)
        self.iteration += 1

        if self._v5:
            return {"IndexRecommendation": [float(df_Candidate.index[i]) for i in query_ilocs], "w_x": w_x}
        IndexRecommendation = df_Candidate.iloc[[best_candidate_iloc]].index[0]
        return {"IndexRecommendation": [float(IndexRecommendation)], "w_x": w_x}