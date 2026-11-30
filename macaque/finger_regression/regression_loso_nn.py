"""Session-level leave-one-session-out monkey ECoG trajectory regression.

Each fold holds out one complete session for testing and trains a new model on
all remaining sessions from the same monkey.  Source sessions are split
chronologically into 90% training and 10% validation segments.  Input and
target normalization use pooled source-training data only.
"""

import argparse
import gc
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from models.nn_lossFunc import MSELoss
from models.nn_train_and_test import EarlyStopping_performance, test, train, validation
from models.prepareDataset import (
    BatchShuffleSampler,
    Scaler4D,
    constructDataset,
    extract_task_features,
    load_monkey_session,
)
from regression_nn import (
    BATCH_SIZE,
    EPOCHS,
    MONKEYS,
    MONKEY_DATA_ROOT,
    build_model_and_select_features,
    discover_monkey_sessions,
    feature_type_for,
    seed_worker,
    set_seed,
)


DECODERS = ('HiLoFuseNet_GatedConcat',)
SESSION_COUNTS = {'A': 5, 'B': 10, 'C': 10, 'K1': 3}
CHANNEL_COUNTS = {'A': 32, 'B': 64, 'C': 64, 'K1': 64}
TRAIN_FRACTION = 0.9
FS_PRED = 10
AXES = ('x', 'y', 'z')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Session-level LOSO monkey ECoG trajectory regression'
    )
    parser.add_argument('--decoder', choices=DECODERS, default='HiLoFuseNet_GatedConcat')
    parser.add_argument('--lossFunc', choices=('mse',), default='mse')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--win_size', type=float, default=1.0)
    parser.add_argument('--data_root', type=Path, default=Path(MONKEY_DATA_ROOT))
    parser.add_argument('--monkey', choices=('all',) + MONKEYS, default='all')
    parser.add_argument(
        '--held_out', required=True,
        help='held-out session filename or stem',
    )
    parser.add_argument('--save_root', type=Path, default=None)
    return parser.parse_args()


def result_base(args):
    return (
        f'Monkey_{args.decoder}_{args.lossFunc}_seed{args.seed}_'
        f'win{args.win_size}_LOSO'
    )


def monkey_from_session(path):
    return Path(path).stem.split('_', maxsplit=1)[0]


def discover_inventory(data_root):
    inventory = {monkey: [] for monkey in MONKEYS}
    for path in discover_monkey_sessions(data_root, monkey='all', session='all'):
        monkey = monkey_from_session(path)
        if monkey in inventory:
            inventory[monkey].append(path)

    for monkey in MONKEYS:
        inventory[monkey] = sorted(inventory[monkey])
        if len(inventory[monkey]) != SESSION_COUNTS[monkey]:
            raise ValueError(
                f'{monkey}: expected {SESSION_COUNTS[monkey]} sessions, '
                f'found {len(inventory[monkey])}.'
            )
    return inventory


def validate_session(data, path, monkey, reference=None):
    fs = int(data['fs'])
    channels = int(data['ecog'].shape[1])
    if fs != 1000 or channels != CHANNEL_COUNTS[monkey]:
        raise ValueError(
            f'{path.stem}: expected 1000 Hz/{CHANNEL_COUNTS[monkey]} channels, '
            f'found {fs} Hz/{channels} channels.'
        )
    if reference is not None and (fs, channels) != reference:
        raise ValueError(f'{path.stem}: recording layout differs within {monkey}.')
    return fs, channels


def split_source(data, fs, win_size):
    split = int(len(data['ecog']) * TRAIN_FRACTION)
    minimum = int(win_size * fs) + int(fs / FS_PRED)
    if split <= minimum or len(data['ecog']) - split <= minimum:
        raise ValueError('Source session is too short for a 90/10 split.')
    return split


def fit_target_scaler(source_paths, monkey, win_size):
    """Fit pooled wrist statistics using source-training segments only."""
    count = 0
    total = np.zeros(3, dtype=np.float64)
    total_square = np.zeros(3, dtype=np.float64)
    reference = None

    for path in source_paths:
        data = load_monkey_session(path)
        fs, channels = validate_session(data, path, monkey, reference)
        reference = reference or (fs, channels)
        split = split_source(data, fs, win_size)
        target = np.asarray(data['wrist_trajectory'][:split], dtype=np.float64)
        count += len(target)
        total += target.sum(axis=0)
        total_square += np.square(target).sum(axis=0)

    mean = total / count
    std = np.sqrt(np.maximum(total_square / count - np.square(mean), 0.0))
    if np.any(std <= 1e-6):
        raise ValueError(f'Pooled target standard deviation is too small: {std}.')
    return mean.astype(np.float32), std.astype(np.float32), reference


def extract_fold_data(source_paths, held_out_path, monkey, feature_type, win_size):
    """Extract session-isolated windows and apply source-only normalization."""
    target_mean, target_std, reference = fit_target_scaler(
        source_paths, monkey, win_size
    )
    train_x, train_y, val_x, val_y = [], [], [], []
    source_counts = []

    for path in source_paths:
        print(f'  source: {path.stem}', flush=True)
        data = load_monkey_session(path)
        fs, _ = validate_session(data, path, monkey, reference)
        split = split_source(data, fs, win_size)
        target = (data['wrist_trajectory'] - target_mean) / target_std
        x_train, y_train = extract_task_features(
            data['ecog'][:split], target[:split], feature_type,
            fs, FS_PRED, win_size, delay=0,
        )
        x_val, y_val = extract_task_features(
            data['ecog'][split:], target[split:], feature_type,
            fs, FS_PRED, win_size, delay=0,
        )
        train_x.append(x_train)
        train_y.append(y_train)
        val_x.append(x_val)
        val_y.append(y_val)
        source_counts.append((path.stem, len(y_train), len(y_val)))

    train_x, train_y = np.concatenate(train_x), np.concatenate(train_y)
    val_x, val_y = np.concatenate(val_x), np.concatenate(val_y)

    print(f'  held out: {held_out_path.stem}', flush=True)
    data = load_monkey_session(held_out_path)
    fs, _ = validate_session(data, held_out_path, monkey, reference)
    target = (data['wrist_trajectory'] - target_mean) / target_std
    test_x, test_y = extract_task_features(
        data['ecog'], target, feature_type, fs, FS_PRED, win_size, delay=0,
    )

    if train_x.shape[1:] != val_x.shape[1:] or train_x.shape[1:] != test_x.shape[1:]:
        raise ValueError('Feature dimensions differ across LOSO sessions.')
    scaler = Scaler4D().fit(train_x)
    train_x = scaler.transform(train_x)
    val_x = scaler.transform(val_x)
    test_x = scaler.transform(test_x)
    return (
        train_x, train_y, val_x, val_y, test_x, test_y,
        target_mean, target_std, source_counts,
    )


def make_loaders(train_x, train_y, val_x, val_y, test_x, test_y, seed):
    generator = torch.Generator().manual_seed(seed)
    common = {'worker_init_fn': seed_worker, 'generator': generator}
    train_set = constructDataset(train_x, train_y)
    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE,
        sampler=BatchShuffleSampler(train_set, BATCH_SIZE), **common,
    )
    val_loader = DataLoader(
        constructDataset(val_x, val_y), batch_size=64, shuffle=False, **common,
    )
    test_loader = DataLoader(
        constructDataset(test_x, test_y), batch_size=64, shuffle=False, **common,
    )
    return train_loader, val_loader, test_loader


def run_fold(args, inventory, monkey, held_out_path, save_root):
    source_paths = [path for path in inventory[monkey] if path != held_out_path]
    print(
        f'\n[{monkey}] held out {held_out_path.stem}; '
        f'training on {len(source_paths)} sessions',
        flush=True,
    )
    set_seed(args.seed)
    values = extract_fold_data(
        source_paths, held_out_path, monkey,
        feature_type_for(args.decoder), args.win_size,
    )
    (
        train_x, train_y, val_x, val_y, test_x, test_y,
        target_mean, target_std, source_counts,
    ) = values
    train_x, val_x, test_x, model = build_model_and_select_features(
        args.decoder, train_x, val_x, test_x, train_y.shape[1]
    )

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    train_loader, val_loader, test_loader = make_loaders(
        train_x, train_y, val_x, val_y, test_x, test_y, args.seed
    )
    print(
        f'  windows train/val/test: {len(train_y)}/{len(val_y)}/{len(test_y)}; '
        f'input={train_x.shape[1:]}; device={device}',
        flush=True,
    )

    loss_function = MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )
    early_stopping = EarlyStopping_performance(patience=15)
    for epoch in range(args.epochs):
        train(train_loader, model, optimizer, loss_function, device)
        _, corr_val = validation(val_loader, model, loss_function, device)
        score = float(np.mean(corr_val))
        if not np.isfinite(score):
            raise ValueError(f'Non-finite validation correlation at epoch {epoch}.')
        scheduler.step(score)
        if early_stopping(score, model, epoch):
            print(f'  early stopping at epoch {epoch}', flush=True)
            break
    early_stopping.load_best_model(model)

    corr_test, target_z, prediction_z = test(test_loader, model, device)
    correlations = np.asarray(corr_test, dtype=np.float32)
    target_z = target_z.numpy().astype(np.float32)
    prediction_z = prediction_z.numpy().astype(np.float32)
    target_range = np.ptp(target_z, axis=0)
    if not np.all(np.isfinite(correlations)) or np.any(target_range <= 0):
        raise ValueError(f'{held_out_path.stem}: invalid test result.')
    rmse = np.sqrt(np.mean(np.square(prediction_z - target_z), axis=0))
    nrmse = (rmse / target_range).astype(np.float32)

    result_path = save_root / f'{result_base(args)}_{held_out_path.stem}.npz'
    np.savez(
        result_path,
        session_names=np.asarray([held_out_path.stem]),
        correlations=correlations[None, :],
        true=target_z * target_std + target_mean,
        pred=prediction_z * target_std + target_mean,
        source_sessions=np.asarray([path.stem for path in source_paths]),
        source_window_counts=np.asarray(source_counts),
        nrmse=nrmse,
        target_mean=target_mean,
        target_std=target_std,
    )
    print(
        f'[{held_out_path.stem}] r={correlations.tolist()}; '
        f'NRMSE={nrmse.tolist()}',
        flush=True,
    )

    del train_x, train_y, val_x, val_y, test_x, test_y
    del train_loader, val_loader, test_loader, model, optimizer, scheduler
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    args = parse_args()
    if args.epochs <= 0 or args.win_size <= 0:
        raise ValueError('--epochs and --win_size must be positive.')
    project_root = Path(__file__).resolve().parent
    save_root = args.save_root or project_root / 'results' / 'loso'
    save_root.mkdir(parents=True, exist_ok=True)
    inventory = discover_inventory(args.data_root)

    held_out = Path(args.held_out).stem
    monkeys = MONKEYS if args.monkey == 'all' else (args.monkey,)
    matches = [
        (monkey, path) for monkey in monkeys for path in inventory[monkey]
        if path.stem == held_out
    ]
    if len(matches) != 1:
        raise ValueError(
            f'Expected one held-out match for {held_out}, found {len(matches)}.'
        )

    monkey, held_out_path = matches[0]
    print(
        f'Running one LOSO fold; decoder={args.decoder}; held_out={held_out}; '
        f'seed={args.seed}; window={args.win_size}s.',
        flush=True,
    )
    run_fold(args, inventory, monkey, held_out_path, save_root)


if __name__ == '__main__':
    main()
