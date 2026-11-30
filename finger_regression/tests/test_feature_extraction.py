"""Synthetic-signal checks for fixed-interface feature extraction controls."""
import unittest
import numpy as np
import torch
from scipy.signal import butter, lfilter, hilbert
from models.prepareDataset import (
    _extract_hga_lfs, _extract_hga_lfs_control,
    HGA_LFS_CONTROLS, prepare_taskFormatedData,
)
from models.nn_regressors import HiLoFuseNet_GatedConcat


class FeatureExtractionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(2400, 4))
        self.y = rng.normal(size=(2400, 5))

    def test_baseline_and_unchanged_branches(self):
        for delay in (0, -0.04, 0.04):
            baseline, labels = _extract_hga_lfs(self.x, self.y, delay=delay)
            for name, options in HGA_LFS_CONTROLS.items():
                x, y = _extract_hga_lfs_control(self.x, self.y, delay=delay, **options)
                self.assertEqual(x.shape, baseline.shape)
                self.assertEqual(x.dtype, np.float32)
                self.assertTrue(x.flags.c_contiguous)
                np.testing.assert_array_equal(y, labels)
                if options['hga_mode'] == 'envelope':
                    np.testing.assert_array_equal(x[..., 0], baseline[..., 0])
                if options['lfs_cutoff'] == 70 and options.get('lfs_mode', 'waveform') == 'waveform':
                    np.testing.assert_array_equal(x[..., 1], baseline[..., 1])

    def test_signed_waveform_and_lowpass_before_sampling(self):
        x, _ = _extract_hga_lfs_control(self.x, self.y, hga_mode='waveform', lfs_cutoff=70)
        b, a = butter(4, [70/500, 200/500], btype='bandpass')
        expected_hga = lfilter(b, a, self.x, axis=0)[:1000:5].T
        b, a = butter(4, 70/500, btype='low')
        expected_lfs = lfilter(b, a, self.x, axis=0)[:1000:5].T
        np.testing.assert_array_equal(x[0, ..., 0], expected_hga.astype(np.float32))
        np.testing.assert_array_equal(x[0, ..., 1], expected_lfs.astype(np.float32))
        self.assertTrue((x[..., 0] < 0).any())

    def test_lfs_envelope_and_stream_independence(self):
        wave, labels = _extract_hga_lfs_control(self.x, self.y)
        env, other_labels = _extract_hga_lfs_control(self.x, self.y, lfs_mode='envelope')
        b, a = butter(4, 70/500, btype='low')
        filtered = lfilter(b, a, self.x, axis=0)[:1000].T
        expected = np.abs(hilbert(filtered, axis=1)).reshape(4, 200, 5).mean(axis=2)
        np.testing.assert_array_equal(env[0, ..., 1], expected.astype(np.float32))
        np.testing.assert_array_equal(wave[..., 0], env[..., 0])
        np.testing.assert_array_equal(labels, other_labels)
        self.assertTrue((env[..., 1] >= 0).all())
        both, _ = _extract_hga_lfs_control(self.x, self.y, hga_mode='waveform', lfs_mode='envelope')
        np.testing.assert_array_equal(both[..., 1], env[..., 1])

    def test_no_future_samples_used(self):
        for options in HGA_LFS_CONTROLS.values():
            x, y = _extract_hga_lfs_control(self.x, self.y, **options)
            changed = self.x.copy()
            changed[1000:] += 1000
            other, _ = _extract_hga_lfs_control(changed, self.y, **options)
            np.testing.assert_array_equal(x[0], other[0])
            np.testing.assert_array_equal(y[0], self.y[1000].astype(np.float32))

    def test_dispatch_and_network(self):
        torch.set_num_threads(1)
        data = dict(train_data=self.x.T, test_data=self.x.T,
                    train_dg=self.y, test_dg=self.y)
        model = HiLoFuseNet_GatedConcat(C=4, F=2, D=20, lstm_hidden=256,
                            output_size=5, dropout_prob=0.5).eval()
        for name in HGA_LFS_CONTROLS:
            train, yt, test, ys = prepare_taskFormatedData('BCIIV', data, name)
            np.testing.assert_array_equal(train, test)
            with torch.no_grad():
                pred = model(torch.from_numpy(train[:2]))
            self.assertEqual(tuple(pred.shape), (2, 5))
            self.assertTrue(torch.isfinite(pred).all())

    def test_invalid_parameters(self):
        for options in (dict(hga_mode='invalid'), dict(lfs_mode='invalid'), dict(fs_feat=300),
                        dict(lfs_cutoff=80), dict(win_size=0), dict(hop_size=0)):
            with self.assertRaises(ValueError):
                _extract_hga_lfs_control(self.x, self.y, **options)


if __name__ == '__main__':
    unittest.main()
