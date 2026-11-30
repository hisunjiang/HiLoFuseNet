#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=40G
#SBATCH --time=1:00:00
#SBATCH --job-name=finger_o5_features_1s
#SBATCH --error=logs/%x.e%A_%a
#SBATCH --output=logs/%x.o%A_%a
#SBATCH --array=0-23

# Create logs/ before sbatch. Array order: dataset, HGA/LFS representation, seed.
# Four waveform/envelope combinations; LFS cutoff fixed at 70 Hz.
set -eo pipefail
# Activate your Python environment before submitting this job.

set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python -u - <<'PYCODE'
import itertools
import os
import subprocess
import sys

combinations = list(itertools.product(
    ['BCIIV', 'Stanford'],
    ['HGALFS_hgaEnv_lfsWave70', 'HGALFS_hgaEnv_lfsEnv70',
     'HGALFS_hgaWave_lfsWave70', 'HGALFS_hgaWave_lfsEnv70'],
    [42, 43, 44],
))
task_id = int(os.environ['SLURM_ARRAY_TASK_ID'])
if not 0 <= task_id < len(combinations):
    raise SystemExit(f'Invalid array task {task_id}; expected 0..{len(combinations)-1}')
dataset, feature_type, seed = combinations[task_id]
env = os.environ.copy()
env['PYTHONHASHSEED'] = str(seed)
command = [sys.executable, '-u', 'regression_o5_feature_extraction_nn.py',
           '--decoder', 'HiLoFuseNet_GatedConcat',
           '--dataset', dataset, '--feature-type', feature_type,
           '--lossFunc', 'mse', '--seed', str(seed), '--win_size', '1.0']
print(f'Task {task_id}: {command}', flush=True)
subprocess.run(command, env=env, check=True)
PYCODE
