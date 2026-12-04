#!/bin/bash
# Nonlinear-learner smoke test, the forest variants with many refits per round
# (RunNonlinearBlock.py CLUSTER_RUNS): rf_boot_test, rf_impute_test (ORACLE),
# rf_boot_rand, rf_boot_iw; concrete_slump, bodyfat, mpg, yacht, housing;
# seeds 0-19. One seed per task: 4 x 5 x 20 = 400 tasks, housing first.
# The comparators, rf_ss_true_test and Part 2 run locally.
# The runner reads no local-only inputs; runs that already exist are skipped.
#
# Submit from the Code/ directory:
#     sbatch Cluster/12_RunNonlinearBlock.sbatch
# Then copy Results/nonlinear_block/raw/ back to the machine with the local runs
# and the comparator pickles and summarise there:
#     python -m utils.GRFPControls.AnalyzeNonlinearBlock
#
# Slowest task (housing, rf_boot_rand or rf_boot_iw): an estimated 3-5 h on a laptop core (from 20-round timings on bodyfat).

#SBATCH --job-name=NL_BLOCK
#SBATCH --partition=cpu-g2
#SBATCH --array=1-400
#SBATCH --output=Cluster/RunControls/ClusterMessages/out/nl_block_%A_%a.out
#SBATCH --error=Cluster/RunControls/ClusterMessages/error/nl_block_%A_%a.err
#SBATCH --time=12:00:00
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

"${PYTHON:-python}" -m utils.GRFPControls.RunNonlinearBlock --TaskID "$SLURM_ARRAY_TASK_ID"
