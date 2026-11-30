"""Within-session random-forest regression for the RIKEN Monkey dataset.

Each recording session is an independent experiment. The first 10 minutes are
used for model fitting and the final 5 minutes for held-out evaluation. The
last 10% of the fitting windows form a chronological validation split.
"""

import argparse
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, PredefinedSplit

from models.prepareDataset import (
    Scaler4D,
    load_monkey_session,
    prepare_taskFormatedData,
    select_ecog_features,
)


MODEL_NAME = 'RF'
FEATURE_TYPE = 'wavelet_5_195Hz'
MONKEY_DATA_ROOT = r"../data/RIKEN_monkey/data_preprocessed_wideband"
MONKEYS = ('A', 'B', 'C', 'K1')
FS_PRED = 10


def parse_args():
    parser = argparse.ArgumentParser(
        description='Within-session random-forest Monkey trajectory regression'
    )
    parser.add_argument('--seed', type=int, default=42)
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
    parser.add_argument(
        '--n_jobs', type=int, default=-1,
        help='parallel jobs used by RF hyperparameter search (default: all CPUs)',
    )
    return parser.parse_args()


def discover_monkey_sessions(data_root, monkey='all', session='all'):
    """Return deterministic RIKEN session paths, matching regression_nn.py."""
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


def pearson_correlations(y_true, y_pred):
    """Return one finite Pearson correlation per trajectory axis."""
    correlations = []
    for axis in range(y_true.shape[1]):
        if np.std(y_true[:, axis]) <= 1e-6 or np.std(y_pred[:, axis]) <= 1e-6:
            correlations.append(0.0)
        else:
            correlation, _ = pearsonr(y_true[:, axis], y_pred[:, axis])
            correlations.append(float(correlation))
    return np.asarray(correlations, dtype=np.float32)


def mean_pearson_scorer(y_true, y_pred):
    return float(pearson_correlations(y_true, y_pred).mean())


def normalize_data(train_x, val_x, test_x, train_y, val_y, test_y):
    """Fit all normalization parameters on the chronological training split."""
    if train_x.ndim != 4:
        raise ValueError(f'RF expects 4-D wavelet features, got {train_x.shape}.')

    scaler = Scaler4D()
    scaler.fit(train_x)
    train_x = scaler.transform(train_x)
    val_x = scaler.transform(val_x)
    test_x = scaler.transform(test_x)

    target_mean = train_y.mean(axis=0)
    target_std = train_y.std(axis=0)
    target_std[target_std == 0] = 1e-6
    train_y = (train_y - target_mean) / target_std
    val_y = (val_y - target_mean) / target_std
    test_y = (test_y - target_mean) / target_std
    return train_x, val_x, test_x, train_y, val_y, test_y


def flatten_rf_features(train_x, val_x, test_x):
    """Apply the original RF temporal pooling and flatten each window."""
    train_x = select_ecog_features(train_x, window_len=10)
    val_x = select_ecog_features(val_x, window_len=10)
    test_x = select_ecog_features(test_x, window_len=10)
    return (
        train_x.reshape(train_x.shape[0], -1),
        val_x.reshape(val_x.shape[0], -1),
        test_x.reshape(test_x.shape[0], -1),
    )


def fit_random_forest(train_x, train_y, val_x, val_y, seed, n_jobs):
    """Select RF hyperparameters on the chronological validation partition."""
    combined_x = np.vstack((train_x, val_x))
    combined_y = np.vstack((train_y, val_y))
    test_fold = np.concatenate((
        np.full(train_x.shape[0], -1, dtype=int),
        np.zeros(val_x.shape[0], dtype=int),
    ))

    search = GridSearchCV(
        estimator=RandomForestRegressor(
            n_estimators=200,
            max_features='sqrt',
            random_state=seed,
            n_jobs=1,
        ),
        param_grid={
            'max_depth': [10, 20, None],
            'min_samples_leaf': [2, 5, 10],
        },
        cv=PredefinedSplit(test_fold),
        scoring=make_scorer(mean_pearson_scorer, greater_is_better=True),
        n_jobs=n_jobs,
        refit=True,
        verbose=0,
    )
    search.fit(combined_x, combined_y)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent
    save_root = project_root / 'results' / 'within_session'
    save_root.mkdir(parents=True, exist_ok=True)

    experiments = discover_monkey_sessions(
        args.data_root, monkey=args.monkey, session=args.session
    )
    print(f'Running {len(experiments)} independent Monkey RF experiment(s).')

    correlations = {}
    trajectories_true = {}
    trajectories_pred = {}
    best_parameters = {}
    validation_scores = {}

    for experiment_path in experiments:
        label = experiment_path.stem
        print(f'\n[{label}] loading {experiment_path}', flush=True)

        data = load_monkey_session(experiment_path)
        train_x, train_y, test_x, test_y = prepare_taskFormatedData(
            'Monkey',
            data,
            FEATURE_TYPE,
            data['fs'],
            FS_PRED,
            args.win_size,
            delay=0,
        )

        # Match regression_nn.py: use the last 10% of fitting windows for
        # chronological validation without mixing future samples into training.
        val_len = train_x.shape[0] // 10
        if val_len == 0 or train_x.shape[0] - val_len == 0:
            raise ValueError(f'Not enough training windows in {label}.')
        val_x, val_y = train_x[-val_len:], train_y[-val_len:]
        train_x, train_y = train_x[:-val_len], train_y[:-val_len]

        train_x, val_x, test_x, train_y, val_y, test_y = normalize_data(
            train_x, val_x, test_x, train_y, val_y, test_y
        )
        train_x, val_x, test_x = flatten_rf_features(train_x, val_x, test_x)

        print(
            f'[{label}] train/val/test windows: '
            f'{len(train_y)}/{len(val_y)}/{len(test_y)}; '
            f'flattened features={train_x.shape[1]}; outputs={train_y.shape[1]}',
            flush=True,
        )

        model, best_params, validation_score = fit_random_forest(
            train_x, train_y, val_x, val_y, args.seed, args.n_jobs
        )
        prediction = model.predict(test_x)
        corr_test = pearson_correlations(test_y, prediction)

        correlations[label] = corr_test
        trajectories_true[label] = test_y.astype(np.float32)
        trajectories_pred[label] = prediction.astype(np.float32)
        best_parameters[label] = best_params
        validation_scores[label] = validation_score

        corr_string = ', '.join(f'{value:.4f}' for value in corr_test)
        print(
            f'[{label}] best_params={best_params}; val={validation_score:.4f}; '
            f'test corr x/y/z={corr_string}; mean={corr_test.mean():.4f}',
            flush=True,
        )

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
                f'mean corr x/y/z={axis_string}; overall={monkey_corr.mean():.4f}',
                flush=True,
            )

    selection = args.session if args.session != 'all' else args.monkey
    run_name = (
        f'Monkey_{MODEL_NAME}_seed{args.seed}_win{args.win_size}_'
        f'{Path(selection).stem}'
    )
    np.savez(
        save_root / f'{run_name}_cc.npz',
        session_names=session_names,
        correlations=corr_matrix,
        validation_scores=np.asarray(
            [validation_scores[name] for name in session_names], dtype=np.float32
        ),
        best_parameters=np.asarray(
            [best_parameters[name] for name in session_names], dtype=object
        ),
    )
    np.savez(
        save_root / f'{run_name}_trajectory.npz',
        session_names=session_names,
        true=trajectories_true,
        pred=trajectories_pred,
    )


if __name__ == '__main__':
    main()
