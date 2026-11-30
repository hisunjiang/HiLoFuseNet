#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=40G
#SBATCH --time=02:00:00
#SBATCH --job-name=rmn_lstm
#SBATCH --error=logs/%x.e%A_%a
#SBATCH --output=logs/%x.o%A_%a
#SBATCH --array=0-27

set -euo pipefail

module purge
module load MATLAB/2022b

PROJECT_DIR="$(pwd)"
DATA_ROOT="../data/RIKEN_monkey/data_preprocessed_wideband"
COVARIANCE_TOOLBOX="../external/covariancetoolbox"

mapfile -t SESSIONS < <(
    find "${DATA_ROOT}" -maxdepth 1 -type f -name '*_1k.mat' -print \
        | LC_ALL=C sort
)

TASK_ID="${SLURM_ARRAY_TASK_ID}"
if (( TASK_ID >= ${#SESSIONS[@]} )); then
    echo "ERROR: task ${TASK_ID} exceeds the discovered session count ${#SESSIONS[@]}" >&2
    exit 2
fi

SESSION_FILE="${SESSIONS[TASK_ID]}"
SESSION_NAME="$(basename "${SESSION_FILE}" .mat)"
OUTPUT_DIR="${PROJECT_DIR}/results/"
mkdir -p "${OUTPUT_DIR}"

export SESSION_FILE
export OUTPUT_DIR
export COVARIANCE_TOOLBOX
export MATLAB_EXECUTION_ENVIRONMENT=gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

echo "======================= MATLAB RMN job ======================="
echo "Host:          $(hostname)"
echo "Job/task ID:   ${SLURM_ARRAY_JOB_ID}/${TASK_ID}"
echo "Session:       ${SESSION_FILE}"
echo "Output:        ${OUTPUT_DIR}"
echo "=============================================================="
nvidia-smi

matlab -batch "addpath('${PROJECT_DIR}'); run_pipeline_hpc"
