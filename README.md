# HiLoFuseNet

PyTorch code for continuous finger-trajectory decoding from high-gamma and low-frequency ECoG features.

**The main model in the revised version is `HiLoFuseNet_GatedConcat`**, implemented in `finger_regression/models/nn_regressors.py`.

## Changes since the TechRxiv version

The revision introduces gated concatenation, comparisons of fusion configurations and input representations, expanded baseline and efficiency evaluations, and within-session and cross-session macaque wrist decoding under a causal offline protocol.

![Architecture](model.png)

## Hand-avatar predictions

<table>
<tr><th>Ground truth</th><th>HiLoFuseNet</th><th>LSTM</th></tr>
<tr>
<td><a href="videos/ground_truth.mp4"><img src="videos/ground_truth.gif" width="240" alt="Ground-truth hand movement"></a></td>
<td><a href="videos/HiLoFuseNet_prediction.mp4"><img src="videos/HiLoFuseNet_prediction.gif" width="240" alt="HiLoFuseNet prediction"></a></td>
<td><a href="videos/LSTM_prediction.mp4"><img src="videos/LSTM_prediction.gif" width="240" alt="LSTM prediction"></a></td>
</tr>
</table>

Each GIF previews the same 60-second interval at 8 fps. Click a preview for its full 25-fps MP4. The LSTM video was encoded from the supplied rendered frames, with transparent PNG pixels composited over white using the hand-avatar tutorial encoder. These are offline decoded trajectories.

## Setup

Install a hardware-compatible PyTorch build and the dependencies:

```sh
python -m pip install -r requirements.txt
```

Download [BCI Competition IV dataset 4](https://www.bbci.de/competition/iv/#dataset4) and [Stanford finger flexion](https://searchworks.stanford.edu/view/zk881ps0522). MATLAB preprocessing requires FieldTrip (the experiments used FieldTrip-20230926). Configure the input paths in `data_preprocessing`, create its `preprocessed_data/BCIIV` and `preprocessed_data/Stanford` directories, and run the corresponding MATLAB scripts.

## Finger decoding

Run from `finger_regression`:

```sh
python regression_nn.py --dataset BCIIV --decoder HiLoFuseNet_GatedConcat --data-root ../data_preprocessing/preprocessed_data --win_size 1.0
```

Use `--dataset Stanford` for the second dataset. The same runner supports the manuscript's neural baselines: MLP, LSTM, EEGNet, DeepFingerNet, CNN_LSTM (CNN-BiLSTM in the paper), WaT, and WaTEi. `regression_ml.py` supports PLS, NPLS, HOPLS, RF, and eBTTR and requires `--subject`.

| Experiment | Entry point |
|---|---|
| Main model, neural baselines, lookback windows | `regression_nn.py` |
| Machine-learning baselines | `regression_ml.py` |
| Fusion configurations and single-stream ablations | `regression_o5_fusion_nn.py` |
| Pre/mid/post fusion comparison | `regression_o5_fusion_positions_nn.py` |
| Gated summation versus gated concatenation | `regression_o5_gate_comparison_nn.py` |
| HGA/LFS waveform and envelope controls | `regression_o5_feature_extraction_nn.py` |

The fusion runner supports `HiLoFuseNet_GatedConcat`, `HiLoFuseNet_DirectConcat`, `HiLoFuseNet_PreFusion`, and `HiLoFuseNet_PostFusion`. Gated summation is named `HiLoFuseNet_AdaptiveGate` in its dedicated comparison runner. For single-stream ablations, use the fusion runner with `--feature-indices 0` (HGA) or `--feature-indices 1` (LFS).

For feature swaps, `regression_nn.py --feature-type HGALFS` is supported for MLP, LSTM, and WaTEi; use `--feature-type wavelet_10_150Hz` for the main model. Specify a separate `--save-root` for each feature-swap experiment to avoid overwriting native-feature results. Use `--help` for the remaining options.

Slurm templates contain no personal account settings. Activate your environment, create `logs/`, and supply your site's partition, account, and working directory when submitting. The fusion configuration is `configs/fusion.json`.

## Visualization and saved results

All six analysis and visualization notebooks are in **`visualization_scripts/`**. Start Jupyter from the repository root or that folder and run the first cell, which configures imports and the experiment working directory.

- `baseline_comparison_1s.ipynb`: numerical comparisons and significance tests.
- `viz_overall_comparison.ipynb`: overall performance and lookback-window figures.
- `viz_trajectory_predictions.ipynb`: trajectory comparisons.
- `viz_movement_detection.ipynb`: movement-dependent and input-ablation analyses.
- `compare_featureExtraction_time.ipynb`: feature extraction timing.
- `compare_model_computationalEfficiency.ipynb`: parameters, MACs, and inference timing.

Install notebook-specific dependencies with `python -m pip install -r visualization_scripts/requirements.txt`.

Saved correlation arrays are in `finger_regression/results/source_data`. Trajectory notebooks additionally require the corresponding experiment-generated `.npz` outputs at the paths specified in their cells. Raw recordings and trained checkpoints are not distributed.

## Macaque wrist decoding

Configure and run `macaque/data_preprocessing/data_preprocessing_RIKEN.m`, then run from `macaque/finger_regression`:

```sh
python regression_nn.py --data_root /path/to/preprocessed_sessions --monkey A --seed 42
python regression_loso_nn.py --data_root /path/to/preprocessed_sessions --monkey A --seed 42
```

Both default to `HiLoFuseNet_GatedConcat`. The first evaluates sessions independently; the second performs leave-one-session-out evaluation within each animal. The manuscript's RMN-LSTM-LSTM comparison is implemented by the MATLAB pipelines in `macaque/WithinSessionDecoder_HPC` and `macaque/LOSODecoder_HPC`; configure their data and covariance-toolbox paths before running.

## Tests

Run `python -m unittest discover -s tests -v` from `finger_regression` and separately from `macaque/finger_regression`. These synthetic checks do not retrain the full scientific experiments.

## Third-party implementations

Comparison code uses or adapts [BTTR](https://github.com/TheAxeC/block-term-tensor-regression), [HOPLS](https://github.com/arthurdehgan/HOPLS), and [DeepFingerNet](https://github.com/UM-Tao/DeepFingerNet). Their attribution and applicable terms remain relevant.
