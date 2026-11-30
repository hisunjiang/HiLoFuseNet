#!/bin/bash -l
#SBATCH --nodes="1"
#SBATCH --ntasks="8"
#SBATCH --gpus-per-node="1"
#SBATCH --mem="40G"
#SBATCH --time="1:00:00"
#SBATCH --job-name="monkey_loso_nn"
#SBATCH --error=logs/%x.e%A_%a
#SBATCH --output=logs/%x.o%A_%a
#SBATCH --array=0-27

set -euo pipefail

# Activate your Python environment before submitting this job.


export PYTHONHASHSEED=42

python - <<PYCODE
import subprocess
from pathlib import Path

data_root = Path('../data/RIKEN_monkey/data_preprocessed_wideband')
decoders = ['HiLoFuseNet_GatedConcat']
sessions = sorted(data_root.glob('*_1k.mat'))
tasks = [(decoder, session) for decoder in decoders for session in sessions]
task_id = int("${SLURM_ARRAY_TASK_ID}")
if len(sessions) != 28 or task_id >= len(tasks):
    raise RuntimeError(f'Expected 28 sessions and 28 tasks; found {len(sessions)} sessions.')

decoder, session = tasks[task_id]
monkey = session.stem.split('_', 1)[0]
subprocess.run([
    'python', 'regression_loso_nn.py',
    '--data_root', str(data_root),
    '--decoder', decoder,
    '--monkey', monkey,
    '--held_out', session.stem,
    '--seed', '42',
    '--win_size', '1.0',
], check=True)
PYCODE
