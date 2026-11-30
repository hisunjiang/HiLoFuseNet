#!/bin/bash -l
#SBATCH --nodes="1"
#SBATCH --ntasks="8"
#SBATCH --gpus-per-node="1"
#SBATCH --mem="40G"
#SBATCH --time="1:00:00"
#SBATCH --job-name="monkey_nn"
#SBATCH --error=logs/%x.e%A_%a
#SBATCH --output=logs/%x.o%A_%a
#SBATCH --array=0-27							# 28 monkey sessions

set -euo pipefail

# Activate your Python environment before submitting this job.


echo "==================== SLURM/Conda/Python ===================="
echo "Running on node: $(hostname)"
echo "Assigned GPUs (SLURM_JOB_GPUS): ${SLURM_JOB_GPUS:-unset}"
echo "Verification Python Path: $(which python)"
python -c "import torch; print('PyTorch version:', torch.__version__)"
echo "Task ID: $SLURM_ARRAY_TASK_ID"
echo "========================= nvidia-smi ========================="
nvidia-smi

export PYTHONHASHSEED=42

python - <<PYCODE
import itertools
import subprocess
import time
from pathlib import Path

data_root = Path('../data/RIKEN_monkey/data_preprocessed_wideband')
sessions = sorted(path.stem for path in data_root.glob('*_1k.mat'))
decoders = ['HiLoFuseNet_GatedConcat'] # RMN choices: RMN_LSTM_LSTM, RMN_LSTM_BiLSTM
lossFuncs = ['mse'] # 'mse'
seeds = [42] #[42,43,44,45,46]
win_sizes = [1.0]

combinations = []
for session in sessions:
    for dec in decoders:
        for ls in lossFuncs:
            for sd in seeds:
                for ws in win_sizes:
                    combinations.append((session, dec, ls, sd, ws))

# get current task ID
task_id = int("${SLURM_ARRAY_TASK_ID}")
if task_id >= len(combinations):
    print(f"Task ID {task_id} out of range (max {len(combinations)-1})")
    exit(1)

session, decoder, lossFunc, seed, win_size = combinations[task_id]

print(f"--- Task {task_id} ---")
print(f"Session: {session} | Decoder: {decoder} | LossFunc: {lossFunc} | Seed: {seed} | Win: {win_size}")

# run jobs
start_time  = time.time()
subprocess.run([
    "python", "regression_nn.py",
    "--data_root", str(data_root),
    "--session", session,
    "--decoder", decoder,
    "--lossFunc", lossFunc,
    "--seed", str(seed),
    "--win_size", str(win_size)
], check=True)

end_time = time.time()
duration = (end_time - start_time) / 60
print(f"==================================================")
print(f"Task {task_id} completed in: {duration:.2f} minutes")
print(f"==================================================")
PYCODE
