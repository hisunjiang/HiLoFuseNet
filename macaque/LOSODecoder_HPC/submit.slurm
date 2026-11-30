#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --job-name=rmn_loso
#SBATCH --error=logs/%x.e%A_%a
#SBATCH --output=logs/%x.o%A_%a
#SBATCH --array=0-27

set -euo pipefail

module purge
module load MATLAB/2022b

PROJECT_DIR="$(pwd)"
DATA_ROOT="../data/RIKEN_monkey/data_preprocessed_wideband"
COVARIANCE_TOOLBOX="../external/covariancetoolbox"
OUTPUT_DIR="${PROJECT_DIR}/results/loso"

mapfile -t SESSIONS < <(
    find "${DATA_ROOT}" -maxdepth 1 -type f -name '*_1k.mat' -print \
        | LC_ALL=C sort
)

if (( ${#SESSIONS[@]} != 28 )); then
    echo "ERROR: expected 28 monkey sessions, found ${#SESSIONS[@]}" >&2
    exit 2
fi

TASK_ID="${SLURM_ARRAY_TASK_ID}"
if (( TASK_ID < 0 || TASK_ID >= ${#SESSIONS[@]} )); then
    echo "ERROR: task ${TASK_ID} exceeds the discovered session range" >&2
    exit 2
fi

HELD_OUT_FILE="${SESSIONS[TASK_ID]}"
HELD_OUT_NAME="$(basename "${HELD_OUT_FILE}" .mat)"
mkdir -p "${OUTPUT_DIR}"

export HELD_OUT_FILE
export DATA_ROOT
export OUTPUT_DIR
export COVARIANCE_TOOLBOX
export MATLAB_EXECUTION_ENVIRONMENT=gpu
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

echo "===================== MATLAB RMN LOSO job ====================="
echo "Host:             $(hostname)"
echo "Job/task ID:      ${SLURM_ARRAY_JOB_ID}/${TASK_ID}"
echo "Held-out session: ${HELD_OUT_NAME}"
echo "Data root:        ${DATA_ROOT}"
echo "Output:           ${OUTPUT_DIR}"
echo "==============================================================="
nvidia-smi

matlab -batch "addpath('${PROJECT_DIR}'); run_loso_pipeline"
