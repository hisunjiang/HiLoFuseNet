"""Exercise the released neural entry point with synthetic feature tensors."""
import contextlib
import io
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch


class BaselineEntryTests(unittest.TestCase):
    def test_manuscript_decoders_and_feature_swaps(self):
        torch.set_num_threads(1)
        cases = [(n, None) for n in ('HiLoFuseNet_GatedConcat', 'MLP', 'LSTM',
                 'EEGNet', 'DeepFingerNet', 'CNN_LSTM', 'WaT', 'WaTEi')]
        cases += [(n, 'HGALFS') for n in ('MLP', 'LSTM', 'WaTEi')]
        cases += [('HiLoFuseNet_GatedConcat', 'wavelet_10_150Hz')]
        rng = np.random.default_rng(42)

        def features(dataset, data, feature_type, *args, **kwargs):
            time, bands = {'HGALFS': (200, 2), 'wavelet_10_150Hz': (100, 15),
                           'wavelet_5_195Hz': (100, 20),
                           'wavelet_40_200Hz': (100, 32), 'raw': (1000, None)}[feature_type]
            shape = (20, 3, time) + (() if bands is None else (bands,))
            x = rng.normal(size=shape).astype('float32')
            y = rng.normal(size=(20, 5)).astype('float32')
            return x, y, x.copy(), y.copy()

        def train(loader, model, *args):
            x, y = next(iter(loader))
            pred = model(x)
            self.assertEqual(pred.shape, y.shape)
            self.assertTrue(torch.isfinite(pred).all())
            (pred - y).square().mean().backward()
            return 1., np.full(5, .1)

        def test(loader, model, device):
            x, y = next(iter(loader))
            model.eval()
            with torch.no_grad():
                pred = model(x)
            self.assertEqual(pred.shape, y.shape)
            return np.full(5, .1), y.numpy(), pred.numpy()

        for decoder, feature in cases:
            with self.subTest(decoder=decoder, feature=feature), tempfile.TemporaryDirectory() as output:
                argv = ['regression_nn.py', '--decoder', decoder, '--epochs', '1',
                        '--batch-size', '8', '--save-root', output]
                if feature:
                    argv += ['--feature-type', feature]
                with patch.object(sys, 'argv', argv), patch('torch.cuda.is_available', return_value=False), \
                     patch('scipy.io.loadmat', return_value={}), \
                     patch('models.prepareDataset.prepare_taskFormatedData', side_effect=features), \
                     patch('models.nn_train_and_test.train', side_effect=train), \
                     patch('models.nn_train_and_test.validation', return_value=(1., np.full(5, .1))), \
                     patch('models.nn_train_and_test.test', side_effect=test), \
                     contextlib.redirect_stdout(io.StringIO()):
                    runpy.run_path(str(Path(__file__).resolve().parents[1] / 'regression_nn.py'), run_name='__main__')
                self.assertEqual(len(list(Path(output).glob('*_cc.npy'))), 1)


if __name__ == '__main__':
    unittest.main()
