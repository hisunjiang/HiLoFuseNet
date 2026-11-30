"""Within-session multi-output trajectory regression.

The RIKEN monkey protocol uses the previous 1 s of ECoG to predict the
three-axis wrist position every 100 ms. Each recording session is trained
and evaluated independently (within-session).
"""

import argparse
import gc
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.prepareDataset import (
    BatchShuffleSampler,
    Scaler4D,
    constructDataset,
    load_monkey_session,
    prepare_taskFormatedData,
    select_ecog_features,
)
from models.nn_lossFunc import MSELoss
from models.nn_regressors import (
    HiLoFuseNet_GatedConcat,
)
from models.nn_train_and_test import (
    EarlyStopping_performance,
    test,
    train,
    validation,
)

EPOCHS = 200
BATCH_SIZE = 128
MONKEY_DATA_ROOT = r"../data/RIKEN_monkey/data_preprocessed_wideband"
MONKEYS = ('A', 'B', 'C', 'K1')
DECODERS = (
    'HiLoFuseNet_GatedConcat',
)

def set_seed(seed=42):
    """Set model and data-order seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_float32_matmul_precision('highest')
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'


def seed_worker(worker_id):
    """Seed a DataLoader worker deterministically."""
    del worker_id
    np.random.seed(torch.initial_seed() % (2**32))
    random.seed(torch.initial_seed() % (2**32))


def parse_args():
    parser = argparse.ArgumentParser(
        description='Within-session multi-output ECoG trajectory regression'
    )
    parser.add_argument('--decoder', choices=DECODERS, default='HiLoFuseNet_GatedConcat')
    parser.add_argument('--lossFunc', choices=('mse',), default='mse')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument(
        '--epochs', type=int, default=EPOCHS,
        help='number of training epochs (default: 200)',
    )
    parser.add_argument(
        '--win_size', type=float, default=1.0,
        help='causal ECoG lookback window in seconds (default: 1)',
    )
    parser.add_argument(
        '--data_root', type=Path, default=Path(MONKEY_DATA_ROOT),
        help='directory containing the preprocessed RIKEN .mat sessions',
    )
    parser.add_argument(
        '--monkey', choices=('all',) + MONKEYS, default='all',
        help='run all monkeys or only one monkey',
    )
    parser.add_argument(
        '--session', default='all',
        help='run one session by file name/stem, or all selected sessions',
    )
    return parser.parse_args()


def feature_type_for(decoder):
    if decoder == 'HiLoFuseNet_GatedConcat':
        return 'HGALFS'
    raise ValueError(f'Unsupported neural decoder: {decoder}')


def discover_monkey_sessions(data_root, monkey='all', session='all'):
    """Return deterministic RIKEN session paths for within-session runs."""
    data_root = Path(data_root)
    if not data_root.is_dir():
        raise FileNotFoundError(f'Monkey data directory does not exist: {data_root}')

    sessions = []
    for file_path in sorted(data_root.glob('*_1k.mat')):
        monkey_name = file_path.stem.split('_', maxsplit=1)[0]
        if monkey_name not in MONKEYS:
            continue
        if monkey != 'all' and monkey_name != monkey:
            continue
        if session != 'all' and session not in (file_path.name, file_path.stem):
            continue
        sessions.append(file_path)

    if not sessions:
        raise FileNotFoundError(
            f'No matching monkey sessions in {data_root} '
            f'(monkey={monkey}, session={session}).'
        )
    return sessions


def experiment_list(args):
    """Discover the selected RIKEN sessions."""
    return discover_monkey_sessions(args.data_root, args.monkey, args.session)


def load_experiment(file_path):
    data = load_monkey_session(file_path)
    return data, data['fs'], 10


def build_model_and_select_features(decoder, train_x, val_x, test_x, n_outputs):
    """Keep model-specific feature selection in one place."""
    if decoder == 'HiLoFuseNet_GatedConcat':
        train_x = select_ecog_features(train_x, window_len=1, freq_idx=[0, 1])
        val_x = select_ecog_features(val_x, window_len=1, freq_idx=[0, 1])
        test_x = select_ecog_features(test_x, window_len=1, freq_idx=[0, 1])
        _, channels, _, frequencies = train_x.shape
        model = HiLoFuseNet_GatedConcat(
            C=channels,
            F=frequencies,
            lstm_hidden=256,
            D=20,
            output_size=n_outputs,
            dropout_prob=0.5,
        )

    else:
        raise ValueError(f'Unsupported neural decoder: {decoder}')

    return train_x, val_x, test_x, model


def normalize_data(train_x, val_x, test_x, train_y, val_y, test_y):
    scaler = Scaler4D()
    scaler.fit(train_x)
    train_x = scaler.transform(train_x)
    val_x = scaler.transform(val_x)
    test_x = scaler.transform(test_x)

    mean_traj = train_y.mean(axis=0)
    std_traj = train_y.std(axis=0)
    std_traj[std_traj == 0] = 1e-6
    train_y = (train_y - mean_traj) / std_traj
    val_y = (val_y - mean_traj) / std_traj
    test_y = (test_y - mean_traj) / std_traj
    return train_x, val_x, test_x, train_y, val_y, test_y


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    save_root = project_root / 'results' / 'within_session'
    save_root.mkdir(parents=True, exist_ok=True)

    feature_type = feature_type_for(args.decoder)
    experiments = experiment_list(args)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f'CUDA is available: {torch.cuda.is_available()}; device={device}')
    print(f'Running {len(experiments)} independent within-session experiment(s).')

    correlations = {}
    traj_true = {}
    traj_pred = {}

    for experiment_path in experiments:
        label = experiment_path.stem
        print(f'\n[{label}] loading {experiment_path}', flush=True)
        set_seed(args.seed)
        generator = torch.Generator()
        generator.manual_seed(args.seed)

        data, fs_ecog, fs_pred = load_experiment(experiment_path)
        train_x, train_y, test_x, test_y = prepare_taskFormatedData(
            'Monkey',
            data,
            feature_type,
            fs_ecog,
            fs_pred,
            args.win_size,
            delay=0,
        )

        # Chronological validation: the last 10% of the fitting period.
        val_len = train_x.shape[0] // 10
        if val_len == 0 or train_x.shape[0] - val_len == 0:
            raise ValueError(f'Not enough training windows in {label}.')
        val_x, val_y = train_x[-val_len:], train_y[-val_len:]
        train_x, train_y = train_x[:-val_len], train_y[:-val_len]

        train_x, val_x, test_x, train_y, val_y, test_y = normalize_data(
            train_x, val_x, test_x, train_y, val_y, test_y
        )
        n_outputs = train_y.shape[1]
        train_x, val_x, test_x, model = build_model_and_select_features(
            args.decoder, train_x, val_x, test_x, n_outputs
        )
        model.to(device)

        input_description = train_x.shape[1:]
        print(
            f'[{label}] train/val/test windows: '
            f'{len(train_y)}/{len(val_y)}/{len(test_y)}; '
            f'input={input_description}; outputs={n_outputs}; rate={fs_pred} Hz',
            flush=True,
        )

        train_dataset = constructDataset(train_x, train_y)
        val_dataset = constructDataset(val_x, val_y)
        test_dataset = constructDataset(test_x, test_y)

        train_sampler = BatchShuffleSampler(train_dataset, BATCH_SIZE)
        train_loader = DataLoader(
            train_dataset,
            batch_size=BATCH_SIZE,
            sampler=train_sampler,
            worker_init_fn=seed_worker,
            generator=generator,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=64,
            shuffle=False,
            worker_init_fn=seed_worker,
            generator=generator,
        )
        test_loader = DataLoader(
            test_dataset,
            batch_size=64,
            shuffle=False,
            worker_init_fn=seed_worker,
            generator=generator,
        )

        epochs = args.epochs

        loss_function = MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=5
        )
        early_stopping = EarlyStopping_performance(patience=15)

        for epoch in range(epochs):
            train(train_loader, model, optimizer, loss_function, device)
            _, corr_val = validation(
                val_loader, model, loss_function, device
            )
            corr_val_mean = np.mean(corr_val)
            scheduler.step(corr_val_mean)
            if early_stopping(corr_val_mean, model, epoch):
                print(f'[{label}] early stopping at epoch {epoch}.')
                break

        early_stopping.load_best_model(model)

        corr_test, target, prediction = test(test_loader, model, device)
        corr_test = np.asarray(corr_test, dtype=np.float32)
        correlations[label] = corr_test
        traj_true[label] = target.numpy()
        traj_pred[label] = prediction.numpy()

        corr_string = ', '.join(f'{value:.4f}' for value in corr_test)
        print(
            f'[{label}] test corr outputs = {corr_string}; '
            f'mean={corr_test.mean():.4f}',
            flush=True,
        )

        del data, train_x, val_x, test_x, train_y, val_y, test_y
        del train_dataset, val_dataset, test_dataset
        del train_loader, val_loader, test_loader
        del model
        del optimizer, scheduler, early_stopping
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    session_names = np.asarray(list(correlations), dtype=str)
    corr_matrix = np.stack([correlations[name] for name in session_names])

    for monkey in MONKEYS:
        indices = [
            index for index, name in enumerate(session_names)
            if name.split('_', maxsplit=1)[0] == monkey
        ]
        if indices:
            monkey_corr = corr_matrix[indices]
            axis_string = ', '.join(
                f'{value:.4f}' for value in monkey_corr.mean(axis=0)
            )
            print(
                f'Monkey {monkey}: {len(indices)} session(s), '
                f'mean corr x/y/z = {axis_string}; '
                f'overall={monkey_corr.mean():.4f}',
                flush=True,
            )

    selection = args.session
    if selection == 'all':
        selection = args.monkey
    selection = Path(selection).stem
    run_name = (
        f'Monkey_{args.decoder}_{args.lossFunc}_seed{args.seed}_'
        f'win{args.win_size}_{selection}'
    )

    np.savez(
        save_root / f'{run_name}_cc.npz',
        session_names=session_names,
        correlations=corr_matrix,
    )
    np.savez(
        save_root / f'{run_name}_trajectory.npz',
        session_names=session_names,
        true=traj_true,
        pred=traj_pred,
    )


if __name__ == '__main__':
    main()
