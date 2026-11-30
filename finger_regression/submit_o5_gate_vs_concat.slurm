#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=40G
#SBATCH --time=3:00:00
#SBATCH --job-name=finger_gate_vs_concat
#SBATCH --error=logs/%x.e%A_%a
#SBATCH --output=logs/%x.o%A_%a
#SBATCH --array=0-11

# Run mkdir -p logs before sbatch.
# 0-2: BCIIV gated; 3-5: BCIIV direct; 6-8: Stanford gated; 9-11: Stanford direct.
# Each block uses seeds 42,43,44; each task trains all subjects in its dataset.
# Change dropout only in configs/fusion_gate_vs_concat.json (model.dropout_prob).
set -eo pipefail
# Activate your Python environment before submitting this job.

set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python -u - <<'PYCODE'
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

from torch import nn
from models.nn_regressors_cross_fusion import build_model

config_path = Path('configs/fusion_gate_vs_concat.json').resolve()
config = json.loads(config_path.read_text(encoding='utf-8'))
expected = ['HiLoFuseNet_GatedConcat', 'HiLoFuseNet_DirectConcat']
if config['decoders'] != expected:
    raise SystemExit('This submission requires the matched gated/direct pair.')
combinations = list(itertools.product(config['datasets'], config['decoders'], config['seeds']))
if len(combinations) != 12:
    raise SystemExit('Expected 12 combinations; update the Slurm array if changing the grid.')
task_id = int(os.environ['SLURM_ARRAY_TASK_ID'])
if not 0 <= task_id < len(combinations):
    raise SystemExit(f'Invalid task id: {task_id}')
dataset, decoder, seed = combinations[task_id]

# Fail before loading data if the HPC model sources are stale.
dropout = config['model']['dropout_prob']
if not 0 <= dropout < 1:
    raise SystemExit('dropout_prob must be in [0, 1).')
model = build_model(decoder, C=8, F=2, **config['model'])
if model.spatialConv[4].kernel_size != (1, 21):
    raise SystemExit('Expected temporal kernel 21. Upload the updated models/nn_regressors.py.')
dropouts = [m.p for m in model.modules() if isinstance(m, nn.Dropout)]
if len(dropouts) != 3 or any(p != dropout for p in dropouts):
    raise SystemExit(f'Expected three Dropout layers sharing p={dropout}; got {dropouts}')
del model

env = os.environ.copy()
env['PYTHONHASHSEED'] = str(seed)
command = [sys.executable, '-u', 'regression_o5_fusion_nn.py',
           '--config', str(config_path), '--dataset', dataset, '--decoder', decoder,
           '--lossFunc', 'mse', '--seed', str(seed), '--win_size', str(config['win_size']),
           '--save-root', os.environ.get('FUSION_SAVE_ROOT', 'results/o5/gate_vs_concat_k21')]
if os.environ.get('FUSION_DATA_ROOT'):
    command += ['--data-root', os.environ['FUSION_DATA_ROOT']]
print(f'Task {task_id}: dataset={dataset}, decoder={decoder}, seed={seed}, kernel=21, dropout={dropout}', flush=True)
subprocess.run(command, env=env, check=True)
PYCODE
