#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=40G
#SBATCH --time=3:00:00
#SBATCH --job-name=finger_o5_gate_comparison
#SBATCH --error=logs/%x.e%A_%a
#SBATCH --output=logs/%x.o%A_%a
#SBATCH --array=0-11

# BCIIV: AdaptiveGate 0-2, GatedConcat 3-5; Stanford: AdaptiveGate 6-8, GatedConcat 9-11.
# Each block uses seeds 42,43,44. Fixed model grid; no JSON/FUSION_CONFIG dependency.
# All dropout layers use GATE_COMPARISON_DROPOUT (default 0.5).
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
    ['HiLoFuseNet_AdaptiveGate', 'HiLoFuseNet_GatedConcat'],
    [42, 43, 44],
))
task_id = int(os.environ['SLURM_ARRAY_TASK_ID'])
if not 0 <= task_id < len(combinations):
    raise SystemExit(f'Invalid array task {task_id}; expected 0..{len(combinations)-1}')
dataset, decoder, seed = combinations[task_id]
env = os.environ.copy()
env['PYTHONHASHSEED'] = str(seed)
command = [sys.executable, '-u', 'regression_o5_gate_comparison_nn.py',
           '--dataset', dataset, '--decoder', decoder,
           '--lossFunc', 'mse', '--seed', str(seed), '--win_size', '1.0',
           '--dropout-prob', os.environ.get('GATE_COMPARISON_DROPOUT', '0.5'),
           '--save-root', os.environ.get('GATE_COMPARISON_SAVE_ROOT', 'results/adaptive_gate_vs_gatedconcat')]
if os.environ.get('FUSION_DATA_ROOT'):
    command += ['--data-root', os.environ['FUSION_DATA_ROOT']]
print(f'Task {task_id}/{len(combinations)}: {command}', flush=True)
subprocess.run(command, env=env, check=True)
PYCODE
