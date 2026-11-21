#!/bin/bash
# Reward tests, Test C full sweep (RunRewardTests.py): multistep_k5,
# multistep_k10 and multistep_k25 (ORACLE), 13 datasets, 100 seeds.
# multistep_k1 is not run: the analysis takes k = 1 from Step 2's drop_rem.
# 3 variants x 13 datasets x 5 seed-chunks of 20 = 195 tasks.
# The round-matched baselines come from Results/reward_tests/round_baselines/
# (tracked), so the v2 random-arm pickles are not needed here.
#
# Submit from the Code/ directory:
#     sbatch Cluster/10_RunRewardTestsC.sbatch
# Then copy Results/reward_tests/raw/ back to the machine that holds Step 2's
# pickles (Results/level_reward/raw/) and summarise there:
#     python -m utils.GRFPControls.AnalyzeRewardTests --tests C
#
# The slowest task (dgp_three_regime, 20 seeds) is about an hour on a laptop core.

#SBATCH --job-name=REWARD_C
#SBATCH --partition=cpu-g2
#SBATCH --array=1-195
#SBATCH --output=Cluster/RunControls/ClusterMessages/out/reward_c_%A_%a.out
#SBATCH --error=Cluster/RunControls/ClusterMessages/error/reward_c_%A_%a.err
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

"${PYTHON:-python}" -m utils.GRFPControls.RunRewardTests --TaskID "$SLURM_ARRAY_TASK_ID" \
    --variants multistep_k5 multistep_k10 multistep_k25
