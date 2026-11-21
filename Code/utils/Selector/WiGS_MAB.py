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
# Every arm is credited every round; counts are rewards received, equal across arms.
_FULL_INFO_FORMS = ("var_collapse_ss", "var_collapse_rel_ss") + _SAME_STATE_FORMS
REWARD_FORMS = _PREVIOUS_PULL_FORMS + _VAR_FORMS + _SAME_STATE_FORMS + ("multistep",)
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
        self.reward_form = reward_form
        self.reward_baseline = None if reward_baseline is None else np.asarray(reward_baseline, dtype=float)
        self.total_rounds = total_rounds
        self.credit_horizon = int(credit_horizon)
        self.forced_opening = bool(forced_opening)
        self._tie_rng = np.random.default_rng(None if Seed is None else Seed + 200_000)
        self.needs_same_state_eval = reward_form in _SAME_STATE_FORMS
        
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
               same_state_eval=None) -> dict:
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
        for arm_w_x in self.arms:
            score_matrix = (arm_w_x * d_prime_nmX) + ((1.0 - arm_w_x) * d_prime_nmY)
            final_scores = score_matrix.min(axis=1)
            candidate_ilocs.append(np.argmax(final_scores))
        best_candidate_iloc = candidate_ilocs[arm_to_pull]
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
        elif self.reward_form == "multistep":
            extra["credited_round"] = self.iteration - self.credit_horizon
        if not self.forced_opening:
            extra["ucb_tied"] = ucb_tied
        if self.reward_form in _VAR_FORMS + _SAME_STATE_FORMS:
            reward = self._rewards_this_round[arm_to_pull]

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
        self.state_history.append(state)
        self.iteration += 1

        IndexRecommendation = df_Candidate.iloc[[best_candidate_iloc]].index[0]
        return {"IndexRecommendation": [float(IndexRecommendation)], "w_x": w_x}