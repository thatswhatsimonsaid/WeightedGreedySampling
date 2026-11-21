#!/bin/bash
# SUPERSEDED by the addendum to the reward-tests brief: do not submit as is.
# Test C runs through 10_RunRewardTestsC.sbatch (k = 1 comes from Step 2), and
# Tests A and B are replaced by A_rel and B_std, whose full sweeps wait for
# review. Kept as the record of the original plan.
#
# Three reward tests for the WiGS bandit (RunRewardTests.py), full sweep:
# Tests A (var_collapse x3), C (multistep_k1/5/10/25) and B (same_state x2),
# 13 datasets, 100 seeds. Run only after the smoke tables are reviewed.
# 9 variants x 13 datasets x 5 seed-chunks of 20 = 585 tasks, ordered A, C, B
# (array indices must stay under the cluster's MaxArraySize, typically 1001).
# Needs the v2 random-arm pickles (Results/controls_v2/raw/) for the baselines.
#
# Submit from the Code/ directory:
#     sbatch Cluster/9_RunRewardTests.sbatch
# Then summarise:
#     python -m utils.GRFPControls.AnalyzeRewardTests
#
# The slowest task (dgp_three_regime with a CV-reading variant, 20 seeds) is
# ~70 min on a laptop core; the limit leaves headroom.

#SBATCH --job-name=REWARD_TESTS
#SBATCH --partition=cpu-g2
#SBATCH --array=1-585
#SBATCH --output=Cluster/RunControls/ClusterMessages/out/reward_%A_%a.out
#SBATCH --error=Cluster/RunControls/ClusterMessages/error/reward_%A_%a.err
#SBATCH --time=06:00:00
#SBATCH --mem-per-cpu=4000MB
#SBATCH --cpus-per-task=1

CODE_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
case "$CODE_DIR" in
  */Cluster) CODE_DIR="${CODE_DIR%/Cluster}" ;;
esac
cd "$CODE_DIR" || exit 1

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

if [ -z "${PYTHON:-}" ] && [ -f "../.WiGS_Env/bin/activate" ]; then
    # shellcheck disable=SC1091
    source ../.WiGS_Env/bin/activate
fi

"${PYTHON:-python}" -m utils.GRFPControls.RunRewardTests --TaskID "$SLURM_ARRAY_TASK_ID"
