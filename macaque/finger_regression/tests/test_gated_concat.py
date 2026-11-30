"""Regression checks for the RIKEN gated-concatenation pipeline."""
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.signal import butter, lfilter, hilbert
from models.prepareDataset import extract_task_features
from models.nn_regressors import HiLoFuseNet_GatedConcat
import regression_nn as within
import regression_loso_nn as loso


class GatedConcatTests(unittest.TestCase):
    def test_features_and_causality(self):
        rng = np.random.default_rng(42)
        data = rng.normal(size=(2400, 4))
        target = rng.normal(size=(2400, 3))
        x, y = extract_task_features(data, target, 'HGALFS')
        self.assertEqual(x.shape, (13, 4, 200, 2))
        b, a = butter(4, 70 / 500, btype='low')
        expected_lfs = lfilter(b, a, data, axis=0)[:1000:5].T
        b, a = butter(4, [70 / 500, 200 / 500], btype='bandpass')
        filtered = lfilter(b, a, data, axis=0)[:1000].T
        expected_hga = np.abs(hilbert(filtered, axis=1)).reshape(4, 200, 5).mean(-1)
        np.testing.assert_array_equal(x[0, ..., 0], expected_hga.astype(np.float32))
        np.testing.assert_array_equal(x[0, ..., 1], expected_lfs.astype(np.float32))
        np.testing.assert_array_equal(y[0], target[1000].astype(np.float32))
        data[1000:] += 1000
        changed, _ = extract_task_features(data, target, 'HGALFS')
        np.testing.assert_array_equal(x[0], changed[0])

    def test_riken_shapes_and_backward(self):
        torch.set_num_threads(1)
        for channels in (32, 64):
            for steps in (80, 200, 560):
                x = np.random.default_rng(1).normal(size=(2, channels, steps, 2)).astype(np.float32)
                _, _, _, model = within.build_model_and_select_features(
                    'HiLoFuseNet_GatedConcat', x, x, x, 3)
                self.assertIsInstance(model, HiLoFuseNet_GatedConcat)
                temporal = model.spatialConv[4]
                self.assertEqual(temporal.kernel_size, (1, 21))
                self.assertEqual(temporal(torch.randn(2, 40, 1, steps)).shape[-1], steps)
                output = model(torch.from_numpy(x))
                self.assertEqual(tuple(output.shape), (2, 3))
                output.square().mean().backward()
                self.assertTrue(torch.isfinite(model.spatialConv[5].gate.weight.grad).all())

    def test_cli_and_shared_builder(self):
        with patch.object(sys, 'argv', ['regression_nn.py']):
            self.assertEqual(within.parse_args().decoder, 'HiLoFuseNet_GatedConcat')
        with patch.object(sys, 'argv', ['regression_loso_nn.py', '--held_out', 'B_custom', '--seed', '17']):
            args = loso.parse_args()
            self.assertEqual(args.held_out, 'B_custom')
            self.assertEqual(args.seed, 17)
            self.assertIn('HiLoFuseNet_GatedConcat', loso.result_base(args))
        self.assertIs(loso.build_model_and_select_features, within.build_model_and_select_features)
        for decoder in ('MLP', 'LSTM', 'WaTEi'):
            self.assertNotIn(decoder, within.DECODERS)
            self.assertNotIn(decoder, loso.DECODERS)


if __name__ == '__main__':
    unittest.main()
