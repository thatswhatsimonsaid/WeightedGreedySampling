"""
Block-level bandit for the block-reward test (Part 2 of RunNonlinearBlock.py).

One-arm bandit over the WiGS weights (`mab_arms`), UCB with the sigma-hat
bonus of the v2 bandit (WiGS_MAB_Selector, reward_scaling="std", mab_c=2.0):
each pull commits the arm for a block of `block_size` arm-chosen queries. The
arm's WiGS candidate is queried every round of the block, the learner being
refit after each query as usual. Forced opening: each arm gets one block, in
order. After the opening the arm with the largest UCB index
values + sigma_hat * sqrt(2 ln t / n_k) starts the next block (t = blocks
started, n_k = blocks credited to arm k, sigma_hat = sd of the rewards so far;
mab_c * sqrt(ln t / n_k) until three rewards exist; ties to the lower weight).

At the end of a block (the first round after its last arm-chosen query) the
block drop E_start - E_end is taken on the evaluation set (`eval_set`):

    "test"  the held-out test RMSE (ORACLE; the learning loop passes it as
            current_rmse, reward_source="test_oracle");
    "rand"  the exact ridge leave-one-out RMSE (the learner's own penalty) over
            the evaluation points of the block's start: the initial labelled
            points plus the points queried on eps rounds before the block
            started. E_start and E_end are on the same points, E_end with the
            labelled set at the block's end. A round is an eps round with
            probability `query_eps` (generator seeded by Seed + 600000, as
            WiGS_MAB_Selector's query_mode="eps"): it queries a uniform draw
            from the pool, which does not count toward the block's
            `block_size` arm-chosen queries and becomes an evaluation point.

The reward is (drop - baseline) / sd, baseline = `block_baseline(t_start,
t_end)`, the mean drop of the v2 random-arm runs over the same rounds (= label
counts) on the same kind of evaluation set (RunNonlinearBlock.py builds it),
and sd = the standard deviation of every baseline-adjusted drop so far,
including this one; the opening blocks are all scaled by the sd of the five
opening drops when the opening ends. The block in progress when the pool runs
out is not credited.

Per-round state in `state_history`; one dict per block in `final_credits`
(returned by the learning loop as SelectorFinalCredits).
"""

import numpy as np
from scipy.spatial.distance import cdist

from utils.Auxiliary.DataFrameUtils import get_features_and_target
from utils.Selector.WiGS_MAB import ridge_hat

EVAL_SETS = ("test", "rand")


class BlockMABSelector:

    def __init__(self, mab_arms=None, mab_c=2.0, block_size=10, eval_set="test", query_eps=0.1,
                 block_baseline=None, Seed=None, **kwargs):
        if eval_set not in EVAL_SETS:
            raise ValueError(f"eval_set must be one of {EVAL_SETS}, got {eval_set!r}")
        if block_baseline is None:
            raise ValueError("BlockMABSelector needs block_baseline")
        self.arms = list(mab_arms) if mab_arms is not None else [0.0, 0.25, 0.5, 0.75, 1.0]
        self.mab_c = float(mab_c)
        self.block_size = int(block_size)
        self.eval_set = eval_set
        self.query_eps = float(query_eps) if eval_set == "rand" else 0.0
        self.block_baseline = block_baseline
        self.reward_source = "test_oracle" if eval_set == "test" else "label_free"
        self._query_rng = np.random.default_rng(None if Seed is None else Seed + 600_000)
        K = len(self.arms)
        self.arm_counts = np.zeros(K)
        self.credit_counts = np.zeros(K)
        self.arm_values = np.zeros(K)
        self.reward_history = []
        self.adjusted = []
        self.final_credits = []
        self.state_history = []
        self.iteration = 0
        self.last_arm_pulled = None
        self._block = None
        self._eval_points = []
        self._started = False

    def _error(self, X_Train, y_Train, current_rmse, points):
        if self.eval_set == "test":
            return float(current_rmse)
        rows = X_Train.index.get_indexer(points)
        if (rows < 0).any():
            raise ValueError("evaluation points missing from the labelled set")
        y = y_Train.values.astype(float)
        fitted, one_minus_h, _ = ridge_hat(X_Train.values.astype(float), y, self._lam)
        return float(np.sqrt(np.mean(((y - fitted) / one_minus_h)[rows] ** 2)))

    def _credit(self, blk, sd):
        r = blk["adjusted"] / sd
        k = blk["arm"]
        self.credit_counts[k] += 1
        self.arm_values[k] += (r - self.arm_values[k]) / self.credit_counts[k]
        self.reward_history.append(r)
        blk.update(reward=r, sd=sd, credited_at_round=self.iteration)

    def _close(self, X_Train, y_Train, current_rmse, n_labelled):
        blk = self._block
        blk["E_end"] = self._error(X_Train, y_Train, current_rmse, blk.pop("points"))
        blk.update(t_end=self.iteration, L_end=n_labelled, complete=True)
        blk["drop"] = blk["E_start"] - blk["E_end"]
        blk["baseline"] = float(self.block_baseline(blk["t_start"], blk["t_end"]))
        blk["adjusted"] = blk["drop"] - blk["baseline"]
        self.adjusted.append(blk["adjusted"])
        K = len(self.arms)
        sd = float(np.std(self.adjusted))
        sd = sd if sd > 0 else 1.0
        if len(self.adjusted) == K:
            for b in self.final_credits[:K]:
                self._credit(b, sd)
        elif len(self.adjusted) > K:
            self._credit(blk, sd)
        self._block = None

    def _open(self, X_Train, y_Train, current_rmse, n_labelled):
        K, nb = len(self.arms), len(self.final_credits)
        bonus, sigma_hat = np.full(K, np.nan), np.nan
        if nb < K:
            arm = nb
        else:
            safe = self.credit_counts + 1e-8
            if len(self.reward_history) >= 3:
                sigma_hat = float(np.std(self.reward_history))
                bonus = sigma_hat * np.sqrt(2 * np.log(nb) / safe)
            else:
                bonus = self.mab_c * np.sqrt(np.log(nb) / safe)
            arm = int(np.argmax(self.arm_values + bonus))
        self.arm_counts[arm] += 1
        points = list(self._eval_points)
        self._block = {"block": nb, "arm": arm, "w_x": self.arms[arm], "t_start": self.iteration,
                       "L_start": n_labelled, "n_eval_start": len(points), "points": points,
                       "E_start": self._error(X_Train, y_Train, current_rmse, points),
                       "n_arm": 0, "n_eps": 0, "complete": False, "reward": np.nan,
                       "bonus": np.asarray(bonus, dtype=float).copy(), "sigma_hat": sigma_hat,
                       "arm_values_at_open": self.arm_values.copy()}
        self.final_credits.append(self._block)

    def finalize(self, final_rmse):
        """The block in progress when the pool runs out: logged, not credited."""
        if self._block is not None:
            self._block.pop("points", None)
            self._block = None

    def select(self, df_Candidate, Model=None, df_Train=None, current_rmse=None, **kwargs):
        if df_Candidate.empty:
            return {"IndexRecommendation": []}
        if self.eval_set == "test" and not np.isfinite(current_rmse):
            raise ValueError("eval_set='test' needs this round's test RMSE as current_rmse")
        if self.eval_set == "rand":
            self._lam = getattr(Model, "regularization", None)
            if self._lam is None:
                raise ValueError("eval_set='rand' needs the ridge learner")
        if not self._started:
            self._started = True
            self._eval_points = list(df_Train.index)
        X_Candidate, _ = get_features_and_target(df=df_Candidate, target_column_name="Y")
        X_Train, y_Train = get_features_and_target(df=df_Train, target_column_name="Y")

        closed = self._block is not None and self._block["n_arm"] == self.block_size
        if closed:
            self._close(X_Train, y_Train, current_rmse, len(df_Train))
        opened = self._block is None
        if opened:
            self._open(X_Train, y_Train, current_rmse, len(df_Train))
        blk = self._block
        arm = blk["arm"]

        ## WiGS candidates (as WiGS_MAB_Selector) ##
        d_nmX = cdist(X_Candidate.values, X_Train.values, metric='euclidean')
        Predictions = Model.predict(X_Candidate)
        d_nmY = cdist(Predictions.reshape(-1, 1), y_Train.values.reshape(-1, 1), metric='euclidean')
        epsilon = 1e-8
        d_prime_nmX = (d_nmX - d_nmX.min()) / (d_nmX.max() - d_nmX.min() + epsilon)
        d_prime_nmY = (d_nmY - d_nmY.min()) / (d_nmY.max() - d_nmY.min() + epsilon)
        candidate_ilocs = []
        for arm_w_x in self.arms:
            score_matrix = (arm_w_x * d_prime_nmX) + ((1.0 - arm_w_x) * d_prime_nmY)
            candidate_ilocs.append(int(np.argmax(score_matrix.min(axis=1))))
        query = candidate_ilocs[arm]

        eps_round = False
        if self.query_eps > 0 and self._query_rng.random() < self.query_eps:
            eps_round = True
            query = int(self._query_rng.integers(len(df_Candidate)))
        queried = df_Candidate.index[query]
        if eps_round:
            blk["n_eps"] += 1
            self._eval_points.append(queried)
        else:
            blk["n_arm"] += 1

        self.last_arm_pulled = arm
        self.state_history.append({
            "iteration": self.iteration, "block": blk["block"], "arm_pulled": arm, "w_x": self.arms[arm],
            "block_opened": opened, "block_closed": closed, "eps_round": eps_round,
            "n_arm_in_block": blk["n_arm"], "queried": float(queried), "n_eval": len(self._eval_points),
            "n_labelled": len(df_Train), "current_rmse": current_rmse,
            "arm_counts": self.arm_counts.copy(), "credit_counts": self.credit_counts.copy(),
            "arm_values": self.arm_values.copy(),
            "candidates_by_arm": [df_Candidate.index[i] for i in candidate_ilocs],
        })
        self.iteration += 1
        return {"IndexRecommendation": [float(queried)], "w_x": self.arms[arm], "arm_index": arm}
