#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=40G
#SBATCH --time=3:00:00
#SBATCH --job-name=finger_o5_fusion_positions
#SBATCH --error=logs/%x.e%A_%a
#SBATCH --output=logs/%x.o%A_%a
#SBATCH --array=0-17

# BCIIV: pre 0-2, mid 3-5, post 6-8; Stanford: pre 9-11, mid 12-14, post 15-17.
# Each block uses seeds 42,43,44. Fixed model grid; no JSON/FUSION_CONFIG dependency.
# All dropout layers use FUSION_POSITION_DROPOUT (default 0.5).
# Create logs/ before sbatch. Array order: dataset, decoder, seed.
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
    ['HiLoFuseNet_PreFusion', 'HiLoFuseNet_GatedConcat', 'HiLoFuseNet_PostFusion'],
    [42, 43, 44],
))
task_id = int(os.environ['SLURM_ARRAY_TASK_ID'])
if not 0 <= task_id < len(combinations):
    raise SystemExit(f'Invalid array task {task_id}; expected 0..{len(combinations)-1}')
dataset, decoder, seed = combinations[task_id]
env = os.environ.copy()
env['PYTHONHASHSEED'] = str(seed)
command = [sys.executable, '-u', 'regression_o5_fusion_positions_nn.py',
           '--dataset', dataset, '--decoder', decoder,
           '--lossFunc', 'mse', '--seed', str(seed), '--win_size', '1.0',
           '--dropout-prob', os.environ.get('FUSION_POSITION_DROPOUT', '0.5'),
           '--save-root', os.environ.get('FUSION_POSITION_SAVE_ROOT', 'results/o5/fusion_position')]
if os.environ.get('FUSION_DATA_ROOT'):
    command += ['--data-root', os.environ['FUSION_DATA_ROOT']]
print(f'Task {task_id}/{len(combinations)}: {command}', flush=True)
subprocess.run(command, env=env, check=True)
PYCODE
