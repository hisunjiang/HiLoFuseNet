"""
DATASET: BCIIV and Stanford datasets
Fusion comparisons using existing preprocessing, training and validation protocol.
Output 5 finger trajectories. Includes GatedConcat-based pre/mid/post fusion comparisons.

"""

import argparse

import random
import os
import numpy as np
from scipy.io import loadmat
import gc

import json
from pathlib import Path
from models.nn_regressors_cross_fusion import (MODEL_CLASSES, MODEL_VERSION, COMMON_KEYS,
                                     REPRESENTATION_KEYS, HGA_KEYS, build_model, effective_settings, model_description)
import hashlib

from models.nn_train_and_test import train, validation, test, EarlyStopping_performance
from models.nn_lossFunc import MSELoss

import torch
from torch.utils.data import DataLoader

cuda_available = torch.cuda.is_available()
print(f"I am in! CUDA is available: {cuda_available}")

device = torch.device('cuda:0' if cuda_available else 'cpu')

# random seeds for model initialization
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    torch.set_float32_matmul_precision("highest")
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

# random seeds for dataloader
def seed_worker(worker_id):
    np.random.seed(torch.initial_seed() % (2**32))
    random.seed(torch.initial_seed() % (2**32))

def main():
    # Configuration shared by local runs and the Slurm array.
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument('--config', type=Path, default=Path(__file__).resolve().parent / 'configs/fusion_cross_attention.json')
    config_args, _ = config_parser.parse_known_args()
    with config_args.config.open(encoding='utf-8') as handle:
        config = json.load(handle)
    if config['feature_fs'] != 200:
        raise ValueError('Existing HGALFS preprocessing is fixed at 200 Hz')

    # input from the .slurm file
    parser = argparse.ArgumentParser(description='GatedConcat-based fusion architecture comparisons')
    parser.add_argument('--config', type=Path, default=config_args.config)
    parser.add_argument('--epochs', type=int, default=config['training']['epochs'])
    parser.add_argument('--batch-size', type=int, default=config['training']['batch_size'])
    parser.add_argument('--learning-rate', type=float, default=config['training']['learning_rate'])
    parser.add_argument('--dataset', type=str, default='BCIIV', choices=['BCIIV', 'Stanford'],
                        help='Dataset name')
    parser.add_argument('--decoder', type=str, default='HiLoFuseNet_GatedConcat', choices=tuple(MODEL_CLASSES),
                        help='Decoder type')
    parser.add_argument('--feature-type', default='HGALFS',
                        choices=['HGALFS', 'wavelet_10_150Hz', 'wavelet_5_195Hz', 'wavelet_40_200Hz'])
    parser.add_argument('--feature-indices', type=int, nargs='+', default=None,
                        help='Input bands to retain, in order; default all. HGALFS: 0=HGA, 1=LFS')
    parser.add_argument('--lossFunc', type=str, default='mse', choices=['mse'],
                        help='Loss function')
    parser.add_argument('--seed', type=int, default=42,
                        help='seed value')
    parser.add_argument('--win_size', type=float, default=config['win_size'], choices=[1.0],
                        help='lookback window')

    parser.add_argument('--data-root', type=Path, default=Path('../data'),
                        help='Parent of BCIIV and Stanford directories')
    parser.add_argument('--save-root', type=Path, default=Path(__file__).resolve().parent / 'results/o5/fusion_cross_attention_1s')
    args = parser.parse_args()
    epoches, batch_size = args.epochs, args.batch_size
    if epoches < 1 or batch_size < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error('epochs, batch size and learning rate must be positive and finite')
    model_settings = config['model']
    expected_keys = COMMON_KEYS | REPRESENTATION_KEYS
    if not expected_keys.issubset(model_settings) or set(model_settings)-expected_keys-HGA_KEYS or model_settings['output_size'] != 5:
        parser.error('config must contain the fusion model settings, with output_size=5')
    if config['win_size'] != 1.0 or model_settings['pool_size'] < 1 or 200 % model_settings['pool_size']:
        parser.error('Use a 1-s window and pool_size dividing 200')
    available_streams, feature_fs = {'HGALFS': (2, 200), 'wavelet_10_150Hz': (15, 100),
                                   'wavelet_5_195Hz': (20, 100),
                                   'wavelet_40_200Hz': (32, 100)}[args.feature_type]
    feature_indices = args.feature_indices if args.feature_indices is not None else list(range(available_streams))
    if len(set(feature_indices)) != len(feature_indices) or any(i < 0 or i >= available_streams for i in feature_indices):
        parser.error('feature-indices must be unique valid indices for the selected representation')
    run_settings = dict(model_version=MODEL_VERSION, model=model_settings, epochs=epoches, batch_size=batch_size,
                        learning_rate=args.learning_rate, feature_fs=feature_fs, win_size=args.win_size,
                        feature_type=args.feature_type, feature_indices=feature_indices)
    source_files = ['models/nn_regressors.py',
                    'models/nn_regressors_cross_fusion.py',
                    'models/prepareDataset.py', 'models/nn_train_and_test.py',
                    'models/nn_lossFunc.py', 'regression_o5_fusion_nn.py']
    project_root = Path(__file__).resolve().parent
    run_settings['source_sha256'] = {p: hashlib.sha256((project_root / p).read_bytes()).hexdigest()
                                     for p in source_files}
    # Validate before loading/segmenting the dataset.
    build_model(args.decoder, C=1, F=len(feature_indices), **model_settings)
    run_id = hashlib.sha256(json.dumps(run_settings, sort_keys=True).encode()).hexdigest()[:12]

    from models.prepareDataset import Scaler3D, Scaler4D, constructDataset, BatchShuffleSampler, prepare_taskFormatedData, select_ecog_features

    dataset = args.dataset
    decoder = args.decoder
    lossFunc = args.lossFunc
    seed = args.seed
    win_size = args.win_size

    feature_type = args.feature_type
    save_root = args.save_root / run_id
    os.makedirs(save_root, exist_ok=True)

    # metadata for different datasets
    datasets = {
        "BCIIV": {
            "subjects": 3,
            "subject_name": ['sub1', 'sub2', 'sub3'],
            "fs_ecog": 1000,
            "fs_dg": 25,
            # file path to preprocessed data
            "path": '../data/BCIIV/'
        },
        "Stanford": {
            "subjects": 9,
            "subject_name": ['bp', 'cc', 'ht','jc','jp','mv','wc','wm','zt'],
            "fs_ecog": 1000,
            "fs_dg": 25,
            "path": '../data/Stanford/'
        },
    }

    fileLoc = args.data_root / dataset
    fs_dg = datasets[dataset]['fs_dg']
    fs_ecog = datasets[dataset]['fs_ecog']

    corr_allSub = np.zeros((5, datasets[dataset]['subjects']))
    traj_true = {f'sub{iS}': [] for iS in range(datasets[dataset]['subjects'])}
    traj_pred = {f'sub{iS}': [] for iS in range(datasets[dataset]['subjects'])}

    parameter_counts = {}
    selected_checkpoints = {}

    # loop subjects
    for iS in range(datasets[dataset]['subjects']):

        # initialize the random seeds
        set_seed(seed)
        g = torch.Generator()
        g.manual_seed(seed)

        # load data
        data = loadmat(fileLoc / (datasets[dataset]['subject_name'][iS] + '.mat'))

        # data segmentation & feature extraction
        ECoG_train, trajectory_train, ECoG_test, trajectory_test = prepare_taskFormatedData(dataset, data, feature_type, fs_ecog, fs_dg, win_size, delay=0)

        # get the validation set (1/10) from original training set
        val_len = ECoG_train.shape[0] // 10
        ECoG_val, trajectory_val = ECoG_train[-val_len:, ], trajectory_train[-val_len:, :]
        ECoG_train, trajectory_train = ECoG_train[:-val_len, ], trajectory_train[:-val_len, :]

        if val_len == 0 or len(ECoG_train) == 0:
            raise ValueError("Insufficient samples for training/validation split")

        # z-score normalization for ECoG
        if ECoG_train.ndim == 4:
            norm = Scaler4D()

        elif ECoG_train.ndim == 3:
            norm = Scaler3D()

        norm.fit(ECoG_train)
        ECoG_train = norm.transform(ECoG_train)
        ECoG_val = norm.transform(ECoG_val)
        ECoG_test = norm.transform(ECoG_test)

        # z-score normalization for trajectories
        mean_traj = trajectory_train.mean(axis=0)
        std_traj = trajectory_train.std(axis=0)
        std_traj[std_traj == 0] = 1e-6

        trajectory_train = (trajectory_train - mean_traj) / std_traj
        trajectory_val = (trajectory_val - mean_traj) / std_traj
        trajectory_test = (trajectory_test - mean_traj) / std_traj

        # Preserve the feature dimension even when selecting only one stream.
        ECoG_train = select_ecog_features(ECoG_train, window_len=1, freq_idx=feature_indices)
        ECoG_val = select_ecog_features(ECoG_val, window_len=1, freq_idx=feature_indices)
        ECoG_test = select_ecog_features(ECoG_test, window_len=1, freq_idx=feature_indices)
        _, C, T, F = ECoG_train.shape
        model = build_model(decoder, C=C, F=F, **model_settings)
        parameter_counts[datasets[dataset]['subject_name'][iS]] = sum(p.numel() for p in model.parameters())
        print(f"{decoder}: C={C}, T={T}, F={F}, parameters={sum(p.numel() for p in model.parameters())}", flush=True)

        model.to(device)

        # Pytorch data format
        trainDataset = constructDataset(ECoG_train, trajectory_train)
        valDataset = constructDataset(ECoG_val, trajectory_val)
        testDataset = constructDataset(ECoG_test, trajectory_test)

        # sampler
        sampler_train = BatchShuffleSampler(trainDataset, batch_size)
        train_loader = DataLoader(trainDataset, batch_size=batch_size, sampler=sampler_train, worker_init_fn=seed_worker,
                                  generator=g)
        val_loader = DataLoader(valDataset, batch_size=64, shuffle=False, worker_init_fn=seed_worker, generator=g)
        test_loader = DataLoader(testDataset, batch_size=64, shuffle=False, worker_init_fn=seed_worker, generator=g)

        if lossFunc == 'mse':
            loss_function = MSELoss()
        else:
            pass

        optimizer = torch.optim.Adam(list(model.parameters()), lr=args.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=5
            )

        # training
        early_stopping = EarlyStopping_performance(patience=15)
        for epoch in range(epoches):
            # -------- train --------
            loss_train, corr_train = train(train_loader, model, optimizer, loss_function, device)
            # corr_train_str = ", ".join([f"{c:.4f}" for c in corr_train])
            # print(f"[Subject: {iS}, Epoch: {epoch}] Train Loss: {loss_train:.4f}, Corr: {corr_train_str}")

            # -------- validation --------
            loss_val, corr_val = validation(val_loader, model, loss_function, device)
            corr_val_mean = np.mean(corr_val)
            if not np.isfinite(corr_val_mean):
                raise RuntimeError(f'Non-finite validation correlation: subject={iS}, epoch={epoch}')
            # corr_val_str = ", ".join([f"{c:.4f}" for c in corr_val])
            # print(f"[...] Val   Loss: {loss_val:.4f}, Corr: {corr_val_str}")

            # update LR scheduler
            scheduler.step(corr_val_mean)

            # -------- Early Stopping --------
            stop_now = early_stopping(corr_val_mean, model, epoch)
            if stop_now:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

        # Do not silently test an unselected model when all validation scores fail.
        if early_stopping.best_model_weights is None:
            raise RuntimeError("No finite validation checkpoint was selected")
        # test
        early_stopping.load_best_model(model)
        selected_checkpoints[datasets[dataset]['subject_name'][iS]] = dict(
            epoch=early_stopping.best_epoch, validation_cc=float(early_stopping.best_score))
        corr_test, traj_target, traj_predict = test(test_loader, model, device)
        corr_mean = np.mean(corr_test)
        corr_test_str = ", ".join([f"{c:.4f}" for c in corr_test])
        print(f"subject{iS}: test corr = {corr_test_str}, mean = {corr_mean:.4f}\n", flush=True)

        corr_allSub[:, iS] = corr_test
        traj_true[f'sub{iS}'].append(traj_target)
        traj_pred[f'sub{iS}'].append(traj_predict)

        # clean cache
        del data, ECoG_train, ECoG_val, ECoG_test
        del trainDataset, valDataset, testDataset
        del train_loader, val_loader, test_loader
        del model, optimizer, scheduler, loss_function
        gc.collect()
        torch.cuda.empty_cache()

    print(f"all subject corr:\n{corr_allSub} \n mean = {np.mean(corr_allSub): .4f} ", flush=True)

    print(f'Results directory: {save_root}', flush=True)

    # ---- save group corr ----
    save_fileName_cc = f"{dataset}_{decoder}_{lossFunc}_seed{seed}_win{win_size}_o5_cc.npy"
    cc_save_path = os.path.join(save_root, save_fileName_cc)
    np.save(cc_save_path, corr_allSub)

    # ---- save group trajectory ----
    traj_save = {
        'true': traj_true,
        'pred': traj_pred
    }
    save_fileName_traj = f"{dataset}_{decoder}_{lossFunc}_seed{seed}_win{win_size}_o5_trajectory.npz"
    traj_save_path = os.path.join(save_root, save_fileName_traj)
    np.savez(traj_save_path, **traj_save)

    metadata = dict(dataset=dataset, decoder=decoder, seed=seed, win_size=win_size,
                    feature_type=feature_type, feature_indices=feature_indices, run_id=run_id,
                    config_file=str(args.config), settings=run_settings,
                    selected_checkpoints=selected_checkpoints,
                    original_reference=(decoder == 'HiLoFuseNet_HGA_TemporalFirst'),
                    fusion_position_reference=(decoder == 'HiLoFuseNet_GatedConcat'),
                    effective_model_settings=effective_settings(decoder, model_settings),
                    architecture=model_description(decoder),
                    subjects=datasets[dataset]['subject_name'], parameter_counts=parameter_counts,
                    torch_version=torch.__version__, numpy_version=np.__version__,
                    data_root=str(args.data_root), loss=lossFunc)
    with open(save_root / f"{dataset}_{decoder}_{lossFunc}_seed{seed}_win{win_size}_o5_metadata.json", 'w') as handle:
        json.dump(metadata, handle, indent=2)


if __name__ == '__main__':
    main()
