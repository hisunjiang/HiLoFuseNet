# HiLoFuseNet

PyTorch code for continuous finger-trajectory decoding from high-gamma and low-frequency ECoG features.

## Changes since the TechRxiv version

- Gated concatenation combines the independently encoded HGA and LFS streams before shared recurrent modeling.
- Expanded experiments compare fusion positions, fusion mechanisms, input-stream ablations, and feature-extraction controls.
- The evaluation includes additional decoder baselines, lookback-window analyses, feature-extraction latency, and model-efficiency comparisons.
- The causal offline protocol restricts each prediction to the ECoG history available at its prediction time.
- Additional macaque experiments evaluate three-dimensional wrist decoding within sessions and across sessions in the same animals.

This repository summarizes the changes and provides their code; manuscript PDFs are not distributed here. Personal filesystem paths and cluster account settings are omitted. Third-party source acknowledgements are retained.

![Revised architecture](model.png)

## Hand-avatar clips

The three clips show the same 60-second subject-1 interval at 25 fps:

- [Ground truth](videos/ground_truth.mp4)
- [HiLoFuseNet prediction](videos/HiLoFuseNet_prediction.mp4)
- [LSTM prediction](videos/LSTM_prediction.mp4)

The LSTM MP4 was encoded from the 1,500 rendered prediction frames. These clips visualize offline trajectories; they are not evidence of prospective online validation.

## Revised model

The revised model is `HiLoFuseNet_GatedConcat` in `finger_regression/models/nn_regressors.py`. The older class named `HiLoFuseNet` remains available for historical experiments; it is **not** the gated-concatenation model described in the revised manuscript. Historical runners import the archived implementations in `models/legacy` to preserve their original model and preprocessing behavior.

The revised model uses independent stream-wise spatial filters, a depthwise temporal kernel of 21 samples, joint-conditioned gated concatenation, temporal pooling, a shared LSTM, and a regression head. Default finger-decoding settings are 20 spatial filters per stream, 256 LSTM hidden units, and five outputs. Inputs have shape `(batch, channels, time, streams)`.

Feature extraction is in `models/prepareDataset.py`: causal 70–200 Hz bandpass filtering, Hilbert envelopes computed within the available history window, and five-sample averaging for HGA; causal 70 Hz low-pass filtering followed by five-fold sample selection for LFS. At a 1000 Hz input rate, both streams have a 200 Hz feature rate. The Hilbert operation is window-based: this is a causal offline evaluation protocol, not a demonstrated sample-by-sample online deployment.

## Setup and data

Install a PyTorch build appropriate for your hardware, then install the remaining packages:

```sh
python -m pip install -r requirements.txt
```

MATLAB preprocessing requires FieldTrip (the original experiments used FieldTrip-20230926). Download the human datasets from [BCI Competition IV, dataset 4](https://www.bbci.de/competition/iv/#dataset4) and [Stanford finger flexion](https://searchworks.stanford.edu/view/zk881ps0522).

Run the MATLAB scripts in `data_preprocessing` after setting their input paths and adding FieldTrip to the MATLAB path. Create `preprocessed_data/BCIIV` and `preprocessed_data/Stanford` before running them. They write one MAT file per subject. Pass their parent output folder explicitly as `--data-root` below; it must contain `BCIIV/sub1.mat` through `sub3.mat` and/or the Stanford subject MAT files. No participant recordings or trained checkpoints are included in the new source package.

## Human finger experiments

Run from `finger_regression`:

```sh
python regression_o5_fusion_nn.py --dataset BCIIV --decoder HiLoFuseNet_GatedConcat --data-root ../data_preprocessing/preprocessed_data --seed 42
python regression_o5_fusion_nn.py --dataset Stanford --decoder HiLoFuseNet_GatedConcat --data-root ../data_preprocessing/preprocessed_data --seed 42
```

| Experiment | Entry point |
|---|---|
| Revised model; pre/mid/post fusion | `regression_o5_fusion_nn.py` |
| Dedicated fusion-position comparison | `regression_o5_fusion_positions_nn.py` |
| Gated concatenation / direct concatenation / gated sum | `regression_o5_gate_comparison_nn.py` |
| HGA/LFS feature-extraction controls | `regression_o5_feature_extraction_nn.py` |
| Single-stream feature swaps | `regression_o5_fusion_nn.py --feature-indices 0` (HGA) or `--feature-indices 1` (LFS) |
| Exploratory HGA temporal encoders | `regression_o5_nn_hga_temporal.py` |
| Historical model and neural baselines | `regression_o5_nn.py` |

Use each entry point's `--help` for supported options. The fusion runner fixes the lookback window at 1 s; its default configuration uses seeds 42, 43, and 44 for the pre/mid/post comparison. A single command runs one seed. Historical lookback experiments use the historical runner; do not interpret those outputs as a new gated-model sweep.

Slurm files are templates. Submit from their script directory, create `logs/`, activate your environment, and supply your cluster's partition/account and working-directory options to `sbatch`. Check the experiment grid before submission. For `submit_o5_fusion_nn.slurm`, set `FUSION_DATA_ROOT` to the preprocessed-data parent directory and optionally `FUSION_SAVE_ROOT` for outputs.

## Results and visualization

The revised correlation arrays are in `finger_regression/results/source_data`, organized by experiment. They were copied from the revision's saved outputs; this update does not retrain the full experiments. The original `results/o5` files and `visualization_scripts` remain historical material and should not be treated as the revised model's results.

Run `finger_regression/baseline_comparison_1s.ipynb` or `viz_overall_comparison.ipynb` from `finger_regression` for the updated numerical comparisons. Updated efficiency notebooks are also in that directory. The movement and trajectory notebooks require the corresponding `.npz` trajectory outputs, which are not added in this source update; generate them with the experiment runners and place them in the paths specified by the notebooks. Saved notebook outputs are cleared to remove cached machine information. Install `jupyter`, `statsmodels`, and `thop` as needed for visualization and profiling.

## Macaque wrist experiments

`macaque/data_preprocessing/data_preprocessing_RIKEN.m` prepares broadband, common-average-referenced recordings and aligned three-dimensional wrist trajectories. Set the raw-data, output, and FieldTrip paths in that file. Its output retains 0.1–450 Hz information needed by the comparison models; narrowband legacy files are insufficient for the RMN feature pipeline.

From `macaque/finger_regression`:

```sh
python regression_nn.py --decoder HiLoFuseNet_GatedConcat --data_root /path/to/preprocessed_sessions --monkey A --seed 42
python regression_loso_nn.py --decoder HiLoFuseNet_GatedConcat --data_root /path/to/preprocessed_sessions --monkey A --seed 42
```

The first command evaluates sessions independently; the second holds out one session at a time within each animal. MATLAB comparison pipelines are in `macaque/WithinSessionDecoder_HPC` and `macaque/LOSODecoder_HPC`; configure the covariance toolbox and data paths before using them. These are separate Python projects: run their scripts from their respective directories to avoid importing the human `models` package accidentally.

## Checks

```sh
cd finger_regression
python -m unittest discover -s tests -v
```

Run the same command from `macaque/finger_regression` for its tests. Synthetic tests exercise feature extraction, causality, model gradients, checkpoint round trips, launcher dispatch, and small training runs. They do not reproduce the full reported dataset results.

## Third-party implementations

The comparison code uses or adapts [BTTR](https://github.com/TheAxeC/block-term-tensor-regression), [HOPLS](https://github.com/arthurdehgan/HOPLS), and [DeepFingerNet](https://github.com/UM-Tao/DeepFingerNet). Their attribution and applicable terms remain relevant.
