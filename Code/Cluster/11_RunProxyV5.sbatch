#!/bin/bash
# Proxy tests v5, Step 2 full sweep (RunProxyV5.py): iw_true, iw_boot, iw_full,
# rand_true, rand_boot, rand_full, ctrl_softmax, ctrl_eps (ORACLE runs tagged
# in the file name), 13 datasets, 100 seeds.
# 8 variants x 13 datasets x 5 seed-chunks of 20 = 520 tasks.
# The runner reads no local-only inputs; runs that already exist are skipped.
#
# Submit from the Code/ directory:
#     sbatch Cluster/11_RunProxyV5.sbatch
# Then copy Results/proxy_v5/raw/ back to the machine that holds
# Results/controls_v2/raw/ and Results/reward_tests/raw/ (the comparators) and
# summarise there:
#     python -m utils.GRFPControls.AnalyzeProxyV5
#
# The slowest task (dgp_three_regime, 20 seeds) is roughly 1-1.5 h on a laptop
# core; the limit leaves headroom.

#SBATCH --job-name=PROXY_V5
#SBATCH --partition=cpu-g2
#SBATCH --array=1-520
#SBATCH --output=Cluster/RunControls/ClusterMessages/out/proxy_v5_%A_%a.out
#SBATCH --error=Cluster/RunControls/ClusterMessages/error/proxy_v5_%A_%a.err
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

"${PYTHON:-python}" -m utils.GRFPControls.RunProxyV5 --TaskID "$SLURM_ARRAY_TASK_ID"
