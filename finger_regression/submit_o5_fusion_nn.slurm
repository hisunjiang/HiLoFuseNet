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
# Each block uses seeds 42,43,44. Default config now selects these three models.
# Override FUSION_CONFIG and --array together to run a different model grid.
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

import json
from pathlib import Path

config_path = Path(os.environ.get('FUSION_CONFIG', 'configs/fusion_cross_attention.json')).resolve()
with config_path.open(encoding='utf-8') as handle:
    config = json.load(handle)
combinations = list(itertools.product(config['datasets'], config['decoders'], config['seeds']))
if 'SLURM_ARRAY_TASK_MAX' in os.environ and int(os.environ['SLURM_ARRAY_TASK_MAX']) >= len(combinations):
    raise SystemExit('Slurm array exceeds config grid; update --array.')
task_id = int(os.environ['SLURM_ARRAY_TASK_ID'])
if not 0 <= task_id < len(combinations):
    raise SystemExit(f'Invalid array task {task_id}; expected 0..{len(combinations)-1}')
dataset, decoder, seed = combinations[task_id]
env = os.environ.copy()
env['PYTHONHASHSEED'] = str(seed)
command = [sys.executable, '-u', 'regression_o5_fusion_nn.py',
           '--config', str(config_path), '--dataset', dataset, '--decoder', decoder,
           '--lossFunc', 'mse', '--seed', str(seed), '--win_size', str(config['win_size'])]
if os.environ.get('FUSION_DATA_ROOT'):
    command += ['--data-root', os.environ['FUSION_DATA_ROOT']]
if os.environ.get('FUSION_SAVE_ROOT'):
    command += ['--save-root', os.environ['FUSION_SAVE_ROOT']]
print(f'Task {task_id}/{len(combinations)}: {command}', flush=True)
subprocess.run(command, env=env, check=True)
PYCODE
