import warnings

import torch
from torch.utils.data import Dataset, Sampler
import numpy as np
from scipy.signal import butter, lfilter, hilbert, sosfilt
try:
    from pyriemann.estimation import Covariances
    from pyriemann.utils.mean import mean_riemann
    from pyriemann.utils.tangentspace import tangent_space
except ImportError:
    Covariances = None
    mean_riemann = None
    tangent_space = None
try:
    from sklearn.base import BaseEstimator, TransformerMixin
except ImportError:
    class BaseEstimator:
        pass

    class TransformerMixin:
        def fit_transform(self, X, y=None, **fit_params):
            return self.fit(X, y, **fit_params).transform(X)


RMN_FREQUENCY_BANDS = np.asarray(
    [
        (0.3, 4.0),
        (4.0, 8.0),
        (8.0, 14.0),
        (14.0, 20.0),
        (20.0, 30.0),
        (30.0, 60.0),
        (60.0, 90.0),
        (90.0, 120.0),
        (120.0, 200.0),
        (200.0, 400.0),
    ],
    dtype=np.float64,
)


def _repair_nonfinite_trajectory(trajectory, file_path):
    """Linearly interpolate invalid wrist samples, using nearest edge values."""
    trajectory = np.array(trajectory, dtype=np.float32, copy=True)
    repaired_per_axis = []
    sample_index = np.arange(trajectory.shape[0])
    for axis in range(trajectory.shape[1]):
        values = trajectory[:, axis]
        valid = np.isfinite(values)
        invalid_count = int((~valid).sum())
        repaired_per_axis.append(invalid_count)
        if invalid_count == 0:
            continue
        if valid.sum() < 2:
            raise ValueError(
                f"{file_path}: wrist axis {axis} has fewer than two finite samples."
            )
        values[~valid] = np.interp(
            sample_index[~valid], sample_index[valid], values[valid],
        )

    if any(repaired_per_axis):
        warnings.warn(
            f"{file_path}: interpolated non-finite wrist samples per axis "
            f"{repaired_per_axis}.",
            RuntimeWarning,
        )
    return np.ascontiguousarray(trajectory)


def load_monkey_session(file_path):
    """Load one RIKEN monkey MATLAB v7.3 session in decoder format.

    MATLAB v7.3 stores arrays through HDF5.  h5py exposes the saved ECoG
    matrix as [time, channel] and the wrist matrix as [axis, time], so the
    latter is transposed here.  The returned arrays always follow the common
    decoder convention: ECoG [time, channel], trajectory [time, output].
    """
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Reading the RIKEN MATLAB v7.3 files requires h5py."
        ) from exc

    with h5py.File(file_path, 'r') as mat_file:
        required = {'ecog', 'wrist_trajectory', 'fs'}
        missing = required.difference(mat_file.keys())
        if missing:
            raise KeyError(
                f"Missing fields in {file_path}: {', '.join(sorted(missing))}"
            )

        ecog = np.asarray(mat_file['ecog'], dtype=np.float32)
        wrist = np.asarray(mat_file['wrist_trajectory'], dtype=np.float32)
        fs = int(round(float(np.asarray(mat_file['fs']).squeeze())))
        preprocessing_band_hz = None
        if 'preprocessing_band_hz' in mat_file:
            preprocessing_band_hz = np.asarray(
                mat_file['preprocessing_band_hz'], dtype=np.float64
            ).reshape(-1)

    if ecog.ndim != 2 or wrist.ndim != 2:
        raise ValueError(
            f"Expected 2-D ECoG and wrist arrays, got {ecog.shape} and {wrist.shape}."
        )

    # Make the loader robust to files saved in either MATLAB or NumPy order.
    if ecog.shape[0] < ecog.shape[1]:
        ecog = ecog.T
    if wrist.shape[0] == 3 and wrist.shape[1] != 3:
        wrist = wrist.T

    if wrist.shape[1] != 3:
        raise ValueError(f"Expected three wrist axes, got shape {wrist.shape}.")
    if ecog.shape[0] != wrist.shape[0]:
        raise ValueError(
            "ECoG and wrist sample counts do not match: "
            f"{ecog.shape[0]} != {wrist.shape[0]}."
        )
    if not np.all(np.isfinite(ecog)):
        raise ValueError(f"{file_path}: ECoG contains non-finite values.")
    wrist = _repair_nonfinite_trajectory(wrist, file_path)

    return {
        'ecog': np.ascontiguousarray(ecog),
        'wrist_trajectory': np.ascontiguousarray(wrist),
        'fs': fs,
        'preprocessing_band_hz': preprocessing_band_hz,
    }

class Scaler4D(BaseEstimator, TransformerMixin):
    """
    Z-score normalization for 4D input: [nEpoch, nChannel, nSequence, nBand].
    Mean/std computed over epochs for each (channel, sequence, band).
    Added clipping to avoid extreme values.
    """
    def __init__(self, eps=1e-6, min_std=1e-3, clip_z=5.0):
        self.eps = eps
        self.min_std = min_std
        self.clip_z = clip_z

    def fit(self, X):
        self.scalers_ = {}
        nChannel, nSequence, nBand = X.shape[1], X.shape[2], X.shape[3]
        for c in range(nChannel):
            for s in range(nSequence):
                for b in range(nBand):
                    values = X[:, c, s, b]
                    mean = values.mean()
                    std = values.std()
                    std = max(std, self.min_std)
                    self.scalers_[(c, s, b)] = (mean, std)
        return self

    def transform(self, X):
        X_scaled = np.empty_like(X, dtype=np.float32)
        nChannel, nSequence, nBand = X.shape[1], X.shape[2], X.shape[3]
        for c in range(nChannel):
            for s in range(nSequence):
                for b in range(nBand):
                    mean, std = self.scalers_[(c, s, b)]
                    z = (X[:, c, s, b] - mean) / (std + self.eps)

                    if self.clip_z is not None:
                        z = np.clip(z, -self.clip_z, self.clip_z)

                    X_scaled[:, c, s, b] = z
        return X_scaled

class Scaler3D(BaseEstimator, TransformerMixin):
    """
    Z-score normalization for 3D input: [nEpoch, nSequence, nFeature].
    Mean/std computed over epochs for each (sequence, feature).
    Added clipping to avoid extreme values.
    """
    def __init__(self, eps=1e-6, min_std=1e-3, clip_z=5.0):
        self.eps = eps
        self.min_std = min_std
        self.clip_z = clip_z

    def fit(self, X):
        self.scalers_ = {}
        nSequence, nFeature = X.shape[1], X.shape[2]
        for d1 in range(nSequence):
            for d2 in range(nFeature):
                values = X[:, d1, d2]
                mean = values.mean()
                std = values.std()
                std = max(std, self.min_std)
                self.scalers_[(d1, d2)] = (mean, std)
        return self

    def transform(self, X):
        X_scaled = np.empty_like(X, dtype=np.float32)
        nSequence, nFeature = X.shape[1], X.shape[2]
        for d1 in range(nSequence):
            for d2 in range(nFeature):
                mean, std = self.scalers_[(d1, d2)]
                z = (X[:, d1, d2] - mean) / (std + self.eps)

                # clip to [-clip_z, clip_z]
                if self.clip_z is not None:
                    z = np.clip(z, -self.clip_z, self.clip_z)

                X_scaled[:, d1, d2] = z
        return X_scaled


class RiemannianFeatureFusion(BaseEstimator, TransformerMixin):
    """Fuse normalized spectral values with covariance tangent features.

    Each input row is one AR window with shape ``[channel, band]``. Bands are
    treated as variables and electrodes as spatial observations, matching
    ``extract_riemannian_featuresm.m`` in the reference implementation. The
    returned rows form the time steps of the recurrent sequence.
    """

    def __init__(self, eps=1e-6):
        self.eps = eps

    def _validate(self, features):
        features = np.asarray(features)
        if features.ndim != 3:
            raise ValueError(
                "Riemannian features must have shape "
                "[time, channel, band]."
            )
        if features.shape[1] < 2 or features.shape[2] < 2:
            raise ValueError("At least two channels and two bands are required.")
        if not np.all(np.isfinite(features)):
            raise ValueError("Riemannian input contains non-finite values.")
        return features.astype(np.float64, copy=False)

    def _normalize(self, features):
        return (features - self.band_mean_) / self.band_std_

    def _covariances(self, normalized):
        # [T, C, F] -> [T, F, C]
        matrices = normalized.transpose(0, 2, 1)
        covariances = self.covariance_estimator_.transform(matrices)
        return np.asarray(covariances, dtype=np.float64)

    def fit(self, features, y=None):
        del y
        if Covariances is None:
            raise ImportError(
                "Riemannian decoders require pyriemann. Install pyriemann or "
                "choose a non-RMN decoder."
            )
        features = self._validate(features)
        self.n_bands_ = features.shape[-1]
        self.covariance_estimator_ = Covariances(estimator='oas')
        self.band_mean_ = features.mean(
            axis=(0, 1), keepdims=True
        )
        self.band_std_ = features.std(
            axis=(0, 1), keepdims=True
        )
        self.band_std_ = np.maximum(self.band_std_, self.eps)
        covariances = self._covariances(self._normalize(features))
        self.reference_covariance_ = np.asarray(
            mean_riemann(covariances, tol=1e-7, maxiter=30),
            dtype=np.float64,
        )
        return self

    def transform(self, features):
        features = self._validate(features)
        if features.shape[-1] != self.n_bands_:
            raise ValueError(
                f"Expected {self.n_bands_} bands, got {features.shape[-1]}."
            )
        normalized = self._normalize(features)
        covariances = self._covariances(normalized)
        tangent = tangent_space(
            covariances,
            self.reference_covariance_,
            metric='riemann',
        )

        # MATLAB column-major flattening of [band, channel] is equivalent to
        # C-order flattening of this project's [channel, band] representation.
        spectral = normalized.reshape(normalized.shape[0], -1)
        return np.ascontiguousarray(
            np.concatenate((spectral, tangent), axis=-1), dtype=np.float32
        )

class constructDataset(Dataset):
    def __init__(self, ecog, traj):
        self.inputs = torch.tensor(ecog, dtype=torch.float32)
        self.targets = torch.tensor(traj, dtype=torch.float32)

    def __len__(self):
        return len(self.inputs)
    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]

class BatchShuffleSampler(Sampler):
    def __init__(self, dataset, batch_size):
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_samples = len(dataset)

    def __iter__(self):
        batches = [list(range(i, min(i+self.batch_size, self.num_samples)))
                   for i in range(0, self.num_samples, self.batch_size)]
        np.random.shuffle(batches)
        for batch in batches:
            yield from batch

    def __len__(self):
        return self.num_samples


def extract_task_features(data, traj, feature_type, fs_ecog=1000, fs_pred=10,
                          win_size=1, delay=None):
    """Extract causal decoder features from one continuous recording segment.

    Unlike :func:`prepare_taskFormatedData`, this helper performs no dataset
    split.  Callers are responsible for slicing train/validation/test segments
    before invoking it, which prevents windows from crossing split or session
    boundaries.
    """
    if data.ndim != 2 or traj.ndim != 2:
        raise ValueError(
            f"Expected 2-D ECoG and trajectory arrays, got {data.shape} and "
            f"{traj.shape}."
        )
    if data.shape[0] != traj.shape[0]:
        raise ValueError(
            "ECoG and trajectory sample counts do not match: "
            f"{data.shape[0]} != {traj.shape[0]}."
        )
    if data.shape[0] <= int(win_size * fs_ecog):
        raise ValueError("Continuous segment must be longer than one window.")

    common = {
        'fs': fs_ecog,
        'win_size': win_size,
        'hop_size': 1 / fs_pred,
        'delay': delay,
    }
    if feature_type == 'HGALFS':
        return _extract_hga_lfs(data, traj, **common)
    if feature_type == 'RMNARPSD':
        return _extract_rmn_ar_psd(
            data, traj, fs_pred=fs_pred, **{
                key: value for key, value in common.items() if key != 'hop_size'
            }
        )
    if feature_type == 'wavelet_10_150Hz':
        return _extract_wavelet(
            data, traj, freqs=np.linspace(10, 150, 15), is_power=False,
            batch_size=64, **common,
        )
    if feature_type == 'wavelet_5_195Hz':
        return _extract_wavelet(
            data, traj, freqs=np.geomspace(5, 195, 20), is_power=True,
            batch_size=64, **common,
        )
    if feature_type == 'wavelet_40_200Hz':
        return _extract_wavelet(
            data, traj, freqs=np.geomspace(40, 200, 32), is_power=True,
            batch_size=64, **common,
        )
    if feature_type == 'physiologicalBand':
        return _extract_physiologicalBand(data, traj, **common)
    if feature_type == 'raw':
        return _extract_raw(data, traj, **common)
    raise ValueError(f"Unsupported feature type: {feature_type}")

def prepare_taskFormatedData(dataset, data, feature_type, fs_ecog =1000, fs_pred=10, win_size=1, delay = None):
    """
    Segment continuous ECoG and transform each causal window into features.
    Each window is associated with the trajectory at its end point.

    INPUT:
        - dataset: 'BCIIV', 'Stanford', or 'Monkey'
        - data: the loaded data from the dataset
        - feature_type: 'HGALFS', 'RMNARPSD', 'wavelet',
          'physiologicalBand', or 'raw'
        - fs_ecog: default 1 kHz
        - fs_pred: default 10 Hz.
        - win_size: default 1s. The lookback window for decoding
        - delay (float, optional): Compensation for hardware/physiological latency (seconds).
            - delay < 0 (e.g., -0.05s): Standard Causal Lead. Brain signal at time 't'
              is used to predict trajectory at 't + |delay|'. This aligns with the
              physiological reality that neural intent precedes motor execution.
            - delay > 0 (e.g., 0.05s): Hardware Lag Correction. Brain signal at time 't'
              is paired with trajectory at 't - delay'. This is typically used to
              correct cases where the tracking hardware is faster than the ECoG
              acquisition or to perform post-diction.
            - Default (Zero): Avoids alignment bias.

    OUTPUT: ECoG -> [nEpoch, nChannel, nSequence, nFrequency (optional)],
            trajectory -> [nTarget (=nEpoch), nOutput]
    """

    if dataset == 'BCIIV':
        data_train, dg_train = data['train_data'].T, data['train_dg']
        data_test, dg_test = data['test_data'].T, data['test_dg']

    elif dataset == 'Stanford':
        data_all = data['data'].T
        dg_all = data['flex']

        # split train and test dataset
        if data_all.shape[0] // fs_ecog >= 600:
            data_train, dg_train = data_all[0:400 * fs_ecog, :], dg_all[0:400 * fs_ecog, :]
            data_test, dg_test = data_all[400 * fs_ecog:, :], dg_all[400 * fs_ecog:, :]
        else:
            len = data_all.shape[0] // 3 * 2
            data_train, dg_train = data_all[0:len, :], dg_all[0:len, :]
            data_test, dg_test = data_all[len:, :], dg_all[len:, :]

    elif dataset == 'Monkey':
        data_all = data['ecog']
        dg_all = data['wrist_trajectory']

        if data_all.shape[0] != dg_all.shape[0]:
            raise ValueError("Monkey ECoG and wrist trajectories must be synchronized.")
        if dg_all.shape[1] != 3:
            raise ValueError("Monkey wrist trajectories must contain x/y/z axes.")

        source_band = data.get('preprocessing_band_hz')
        if feature_type == 'RMNARPSD':
            if source_band is None:
                raise ValueError(
                    "RMNARPSD requires wide-band files carrying "
                    "preprocessing_band_hz metadata. Regenerate sessions with "
                    "data_preprocessing_RIKEN.m into data_preprocessed_wideband."
                )
            source_band = np.asarray(source_band).reshape(-1)
            if source_band.size != 2 or source_band[0] > 0.3 or source_band[1] < 400:
                raise ValueError(
                    "RMNARPSD requires ECoG covering 0.3-400 Hz; "
                    f"this file reports {source_band.tolist()} Hz."
                )

        # Published within-session protocol: first 10 min for model fitting,
        # final 5 min for held-out same-session evaluation.
        split_sample = 600 * fs_ecog
        if data_all.shape[0] <= split_sample + int(win_size * fs_ecog):
            raise ValueError(
                "Monkey session must contain more than 10 minutes plus one window."
            )
        data_train, dg_train = data_all[:split_sample, :], dg_all[:split_sample, :]
        data_test, dg_test = data_all[split_sample:, :], dg_all[split_sample:, :]

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    ECoG_train, trajectory_train = extract_task_features(
        data_train, dg_train, feature_type, fs_ecog, fs_pred, win_size, delay,
    )
    ECoG_test, trajectory_test = extract_task_features(
        data_test, dg_test, feature_type, fs_ecog, fs_pred, win_size, delay,
    )

    return ECoG_train, trajectory_train, ECoG_test, trajectory_test

def _extract_hga_lfs(data, traj, fs=1000, fs_feat=200, win_size=1.0, hop_size=0.04,
                                        delay=None):
    """
    Extracts High Gamma Activity (HGA) and Low Frequency Signal (LFS) features with
    causal alignment for BCI finger trajectory prediction.

    This function utilizes global causal filtering to ensure real-time consistency
    while applying a windowed Hilbert transform for envelope extraction. Output
    arrays are optimized for deep learning performance (float32 and contiguous memory).

    Args:
        data (np.ndarray): Raw ECoG signal of shape [Time, Channels].
        traj (np.ndarray): Finger trajectory labels of shape [Time, Dimensions].
        fs (int): Sampling rate of the raw data (Hz). Default is 1000.
        fs_feat (int): Desired temporal resolution of features (Hz). Default is 200.
        win_size (float): Lookback window length in seconds. Default is 1.0.
        hop_size (float): Step size between sliding windows in seconds. Default is 0.04.
        delay (float, optional): Compensation for hardware/physiological latency (seconds).

    Returns:
        X (np.ndarray): Feature tensor of shape [n_samples, n_channels, T, 2].
            - [..., 0]: HGA envelope extracted via Hilbert transform and binning.
            - [..., 1]: LFS extracted via causal 70 Hz low-pass filtering and decimation.
        Y (np.ndarray): Trajectory labels of shape [n_samples, Dimensions].
    """
    data = data.astype(np.float64)
    traj = traj.astype(np.float64)

    # Delay / Causality Alignment
    if delay:
        delay_pts = int(abs(delay) * fs)
        if delay > 0:
            data, traj = data[delay_pts:, :], traj[:-delay_pts, :]
        else:
            data, traj = data[:-delay_pts, :], traj[delay_pts:, :]

    # Parameters
    n_samples, n_channels = data.shape
    hop_pts = int(hop_size * fs)
    win_pts = int(win_size * fs)
    T = int(win_size * fs_feat)
    q = fs // fs_feat

    # Global Causal Filtering
    b_hga, a_hga = butter(4, [70 / (fs / 2), 200 / (fs / 2)], btype='bandpass')
    data_hga_filt = lfilter(b_hga, a_hga, data, axis=0)

    b_lfs, a_lfs = butter(4, 70 / (fs / 2), btype='low')
    data_lfs_filt = lfilter(b_lfs, a_lfs, data, axis=0)

    X, Y = [], []
    for end in range(win_pts, n_samples - hop_pts, hop_pts):
        start = end - win_pts

        # HGA: Windowed Hilbert + Binning
        hga_win = data_hga_filt[start:end, :].T
        analytic = hilbert(hga_win, axis=1)
        envelope = np.abs(analytic)
        hga_feat = envelope[:, :T * q].reshape(n_channels, T, q).mean(axis=2)

        # LFS: Causal Decimation
        lfs_win = data_lfs_filt[start:end, :]
        lfs_feat = lfs_win[::q, :].T
        lfs_feat = lfs_feat[:, :T]

        X.append(np.stack([hga_feat, lfs_feat], axis=-1))
        Y.append(traj[end, :])

    X = np.ascontiguousarray(np.array(X, dtype=np.float32))
    Y = np.ascontiguousarray(np.array(Y, dtype=np.float32))
    return X, Y


def _range_cross_products(prefix, lower, upper, lag):
    """Windowed sums of x[u] * x[u + lag] from a positive-lag prefix."""
    if lag < 0:
        shift = -lag
        lower = lower - shift
        upper = upper - shift
    return prefix[upper] - prefix[lower]


def _modified_covariance_ar_spectra(data, ends, fs, window_size,
                                    order=20, n_fft=1024,
                                    channel_batch_size=4):
    """Vectorized real-signal equivalent of MATLAB ``pmcov``.

    Forward and backward prediction-error equations are accumulated from
    cross-product prefix sums.  This avoids constructing the very large
    per-window regression matrices created by a direct least-squares version.
    """
    data = np.asarray(data)
    starts = ends - window_size
    n_windows = len(ends)
    n_channels = data.shape[1]
    n_rows = window_size - order
    if order <= 0 or n_rows <= order:
        raise ValueError("AR order must be smaller than the spectral window.")

    frequencies = np.arange(n_fft // 2 + 1, dtype=np.float64) * fs / n_fft
    ar_basis = np.exp(
        -2j * np.pi * np.outer(np.arange(1, order + 1), frequencies) / fs
    )
    band_indices = [
        np.flatnonzero((frequencies >= low) & (frequencies <= high))
        for low, high in RMN_FREQUENCY_BANDS
    ]
    spectra = np.empty(
        (n_windows, n_channels, len(RMN_FREQUENCY_BANDS)), dtype=np.float32
    )

    for channel_start in range(0, n_channels, channel_batch_size):
        channel_stop = min(channel_start + channel_batch_size, n_channels)
        signal = np.asarray(
            data[:, channel_start:channel_stop], dtype=np.float64
        )
        n_batch_channels = signal.shape[1]
        normal_matrix = np.empty(
            (n_windows, n_batch_channels, order, order), dtype=np.float64
        )
        normal_vector = np.empty(
            (n_windows, n_batch_channels, order), dtype=np.float64
        )
        target_energy = None

        for lag in range(order + 1):
            if lag == 0:
                products = signal * signal
            else:
                products = signal[:-lag] * signal[lag:]
            prefix = np.vstack((
                np.zeros((1, n_batch_channels), dtype=np.float64),
                np.cumsum(products, axis=0, dtype=np.float64),
            ))

            if lag == 0:
                target_energy = (
                    _range_cross_products(
                        prefix, starts + order, ends, 0
                    )
                    + _range_cross_products(
                        prefix, starts, ends - order, 0
                    )
                )

            if 1 <= lag <= order:
                coefficient = lag - 1
                normal_vector[:, :, coefficient] = -(
                    _range_cross_products(
                        prefix,
                        starts + order - lag,
                        ends - lag,
                        lag,
                    )
                    + _range_cross_products(
                        prefix, starts, ends - order, lag
                    )
                )

            for row in range(order):
                i = row + 1
                for column in range(order):
                    j = column + 1
                    delta = i - j
                    if abs(delta) != lag:
                        continue
                    forward = _range_cross_products(
                        prefix,
                        starts + order - i,
                        ends - i,
                        delta,
                    )
                    backward = _range_cross_products(
                        prefix,
                        starts + i,
                        ends - order + i,
                        -delta,
                    )
                    normal_matrix[:, :, row, column] = forward + backward

        normal_matrix = 0.5 * (
            normal_matrix + np.swapaxes(normal_matrix, -1, -2)
        )
        trace = np.trace(normal_matrix, axis1=-2, axis2=-1)
        ridge = np.maximum(trace / order, 1.0) * 1e-10
        normal_matrix += ridge[..., None, None] * np.eye(order)
        coefficients = np.linalg.solve(normal_matrix, normal_vector)
        residual_energy = target_energy - np.einsum(
            'wcp,wcp->wc', coefficients, normal_vector, optimize=True
        )
        noise_variance = np.maximum(
            residual_energy / (2.0 * n_rows), np.finfo(np.float64).tiny
        )

        spectral_batch_size = 256
        for window_start in range(0, n_windows, spectral_batch_size):
            window_stop = min(
                window_start + spectral_batch_size, n_windows
            )
            ar_response = 1.0 + np.einsum(
                'wcp,pf->wcf',
                coefficients[window_start:window_stop],
                ar_basis,
                optimize=True,
            )
            psd = (
                noise_variance[window_start:window_stop, :, None]
                / np.maximum(np.abs(ar_response) ** 2, np.finfo(np.float64).tiny)
            )
            for band_index, indices in enumerate(band_indices):
                spectra[
                    window_start:window_stop,
                    channel_start:channel_stop,
                    band_index,
                ] = np.log(
                    np.maximum(
                        psd[:, :, indices].mean(axis=-1),
                        np.finfo(np.float32).tiny,
                    )
                ).astype(np.float32)
    return spectra


def _extract_rmn_ar_psd(data, traj, fs=1000, fs_pred=10,
                        win_size=1.0, delay=None):
    """Return one ten-band AR feature matrix per recurrent time step."""
    data = np.asarray(data)
    traj = np.asarray(traj, dtype=np.float64)
    if delay:
        delay_pts = int(abs(delay) * fs)
        if delay > 0:
            data, traj = data[delay_pts:], traj[:-delay_pts]
        else:
            data, traj = data[:-delay_pts], traj[delay_pts:]

    spectral_window = int(round(win_size * fs))
    hop_pts = int(round(fs / fs_pred))
    # The window [end - spectral_window:end] predicts the trajectory at
    # ``end``. Keep every endpoint for which both the complete past window
    # and its label exist, including the final endpoint below len(data).
    ends = np.arange(spectral_window, len(data), hop_pts)
    if len(ends) == 0:
        raise ValueError("Recording is too short for an RMN AR window.")
    timeline = _modified_covariance_ar_spectra(
        data, ends, fs=fs, window_size=spectral_window, order=20, n_fft=1024
    )
    labels = traj[ends]
    return (
        np.ascontiguousarray(timeline, dtype=np.float32),
        np.ascontiguousarray(labels, dtype=np.float32),
    )

def _extract_wavelet(data, traj, fs=1000, fs_feat=100, freqs = np.linspace(10, 150, 15), is_power = True, win_size=1.0, hop_size=0.04,
                     batch_size=128, delay=None):
    """
    Morlet Wavelet feature extraction.
    """
    try:
        import mne
    except ImportError as exc:
        raise ImportError(
            "Wavelet decoders require mne. Install mne or choose a non-wavelet decoder."
        ) from exc
    data = data.astype(np.float64)
    traj = traj.astype(np.float64)

    # Delay / Causality Alignment
    if delay:
        delay_pts = int(abs(delay) * fs)
        if delay > 0:
            data, traj = data[delay_pts:, :], traj[:-delay_pts, :]
        else:
            data, traj = data[:-delay_pts, :], traj[delay_pts:, :]

    # Parameters
    n_samples, n_chans = data.shape
    win_pts = int(win_size * fs)
    hop_pts = int(hop_size * fs)
    T = int(win_size * fs_feat)

    # Causal Downsampling (1kHz -> 500Hz) to save compute
    b_lp, a_lp = butter(4, 200 / (fs / 2), btype='low')
    data_ds = lfilter(b_lp, a_lp, data, axis=0)[::2, :]
    fs_new = fs // 2
    win_pts_ds, hop_pts_ds = win_pts // 2, hop_pts // 2
    n_samples_ds = data_ds.shape[0]

    # Sliding Window Slicing
    X_raw, Y = [], []
    for end_ds in range(win_pts_ds, n_samples_ds - hop_pts_ds, hop_pts_ds):
        start_ds = end_ds - win_pts_ds
        X_raw.append(data_ds[start_ds:end_ds, :].T)
        Y.append(traj[end_ds * 2, :])  # Map back to 1kHz traj

    epochs = np.array(X_raw)
    n_epochs = epochs.shape[0]

    # Batch Wavelet Processing
    n_cycles = freqs / 5.0
    def process_batch(batch):
        if is_power:
            tfr = mne.time_frequency.tfr_array_morlet(
                batch, sfreq=fs_new, freqs=freqs,n_cycles=n_cycles, output='power', n_jobs=1, verbose=False
            )
        else:
            tfr = np.abs(mne.time_frequency.tfr_array_morlet(
                batch, sfreq=fs_new, freqs=freqs, n_cycles=n_cycles, output='complex', n_jobs=1, verbose=False
            ))

        # Time decimation (Binning)
        sub = tfr.shape[-1] // T
        tfr = tfr[..., :sub * T].reshape(batch.shape[0], n_chans, len(freqs), T, sub).mean(axis=-1)
        return np.transpose(tfr, (0, 1, 3, 2)).astype(np.float32)

    # Execute Batches
    features = []
    step = batch_size if batch_size else n_epochs
    for i in range(0, n_epochs, step):
        features.append(process_batch(epochs[i : i + step]))

    return (np.ascontiguousarray(np.concatenate(features, axis=0)),
            np.ascontiguousarray(np.array(Y, dtype=np.float32)))

def _extract_physiologicalBand(data, traj, fs=1000, fs_feat=10, win_size=1.0, hop_size=0.04, delay = None):
    """
    Extracts physiological frequency band power (delta, theta, alpha, beta, gamma)
    using global causal filtering and windowed binning.

    Args:
        data (np.ndarray): Raw ECoG signal [Time, Channels].
        traj (np.ndarray): Finger trajectory [Time, Dimensions].
        fs (int): Raw sampling rate (Hz).
        win_size (float): Lookback window length in seconds.
        hop_size (float): Step size between sliding windows in seconds.
        delay (float, optional): Lag compensation in seconds.

    Returns:
        X (np.ndarray): Feature tensor of shape [n_samples, n_channels, T, n_bands].
        Y (np.ndarray): Trajectory labels of shape [n_samples, Dimensions].
    """
    data = data.astype(np.float64)
    traj = traj.astype(np.float64)

    # Delay / Causality Alignment
    if delay:
        delay_pts = int(abs(delay) * fs)
        if delay > 0:
            data, traj = data[delay_pts:, :], traj[:-delay_pts, :]
        else:
            data, traj = data[:-delay_pts, :], traj[delay_pts:, :]

    # Parameters
    n_samples, n_chans = data.shape
    win_pts = int(win_size * fs)
    hop_pts = int(hop_size * fs)
    T = int(win_size * fs_feat)
    q = fs // fs_feat

    # define functional bands
    bands = {
        "δ": (1.5, 5),
        "θ": (5, 8),
        "α": (8, 12),
        "β1": (12, 24),
        "β2": (24, 34),
        "γ1": (34, 60),
        "γ2": (60, 100),
        "γ3": (100, 130),
    }

    # --- Global Causal Filtering (Pre-calculate all bands) ---
    # We apply sosfilt globally once per band to ensure zero edge artifacts
    # and maintain strict causality for online simulation.
    data_bands = []
    for name, (l, h) in bands.items():
        sos = butter(4, [l / (fs / 2), h / (fs / 2)], btype='bandpass', output='sos')
        filt_signal = sosfilt(sos, data, axis=0)
        amplitude = np.abs(hilbert(filt_signal, axis=0))
        data_bands.append(amplitude)

    data_amplitude_all = np.stack(data_bands, axis=-1)

    X, Y = [], []
    for end in range(win_pts, n_samples - hop_pts, hop_pts):
        start = end - win_pts

        win_power = data_amplitude_all[start:end, :, :]
        win_power = win_power.transpose(2, 1, 0) # -> [n_bands, n_chans, win_pts]

        # Binning
        feat_binned = win_power.reshape(len(bands), n_chans, T, q).mean(axis=-1)

        # Reorder to [n_channels, T, n_bands]
        X.append(feat_binned.transpose(1, 2, 0))
        Y.append(traj[end, :])

    X = np.ascontiguousarray(np.array(X, dtype=np.float32))
    Y = np.ascontiguousarray(np.array(Y, dtype=np.float32))
    return X, Y

def _extract_raw(data, traj, fs=1000, win_size=1.0, hop_size=0.04, delay = None):

    data = data.astype(np.float64)
    traj = traj.astype(np.float64)

    # Delay / Causality Alignment
    if delay:
        delay_pts = int(abs(delay) * fs)
        if delay > 0:
            data, traj = data[delay_pts:, :], traj[:-delay_pts, :]
        else:
            data, traj = data[:-delay_pts, :], traj[delay_pts:, :]

    # Parameters
    win_pts = int(win_size * fs)
    hop_pts = int(hop_size * fs)

    # Causal Downsampling (1kHz -> 500Hz) to save compute
    b_lp, a_lp = butter(4, 200 / (fs / 2), btype='low')
    data_ds = lfilter(b_lp, a_lp, data, axis=0)[::2, :]
    win_pts_ds, hop_pts_ds = win_pts // 2, hop_pts // 2
    n_samples_ds = data_ds.shape[0]

    # Sliding Window Slicing
    X, Y = [], []
    for end_ds in range(win_pts_ds, n_samples_ds - hop_pts_ds, hop_pts_ds):
        start_ds = end_ds - win_pts_ds
        X.append(data_ds[start_ds:end_ds, :].T)
        Y.append(traj[end_ds * 2, :])  # Map back to 1kHz traj

    X = np.ascontiguousarray(np.array(X, dtype=np.float32))
    Y = np.ascontiguousarray(np.array(Y, dtype=np.float32))
    return X, Y

def select_ecog_features(features, window_len=10, freq_idx=None):
    """
    Select and downsample ECoG features.

    Parameters
    ----------
    features : ndarray, shape (N, C, T, F)
        Input feature tensor: trial × channels × time × frequency
    window_len : int
        Window length for temporal averaging (must divide T).
    freq_idx : list or slice, optional
        Indices of frequencies to keep.
        Example: slice(-5, None) (last 5 freqs) or [0, 2, 4].
        Default: keep all.

    Returns
    -------
    features_new : ndarray, shape (N, C, T_new, F_new)
        Reduced feature tensor.
    """
    N, C, T, F = features.shape

    # downsampling by average pooling
    if T % window_len != 0:
        raise ValueError(f"window_len={window_len} must divide T={T} exactly")
    T_new = T // window_len
    # reshape -> mean pooling
    features_time = features.reshape(N, C, T_new, window_len, F).mean(axis=3)

    if freq_idx is not None:
        features_final = features_time[:, :, :, freq_idx]
    else:
        features_final = features_time

    return features_final
