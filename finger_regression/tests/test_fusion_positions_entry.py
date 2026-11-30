"""Dedicated fusion-position submission and synthetic training checks."""
import contextlib
import io
import itertools
import importlib
import importlib.util
import types
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
import regression_o5_fusion_positions_nn as entry


class PositionEntryTests(unittest.TestCase):
    def test_slurm_grid_ignores_legacy_config(self):
        script = Path('submit_o5_fusion_positions_nn.slurm').read_text()
        code = script.split("<<'PYCODE'\n")[1].rsplit('\nPYCODE', 1)[0]
        grid = list(itertools.product(['BCIIV', 'Stanford'], list(entry.MODEL_CLASSES), [42,43,44]))
        self.assertIn('--array=0-17', script)
        self.assertNotIn(b'\r', Path('submit_o5_fusion_positions_nn.slurm').read_bytes())
        for i, (ds, model, seed) in enumerate(grid):
            with patch.dict(os.environ, {'SLURM_ARRAY_TASK_ID':str(i), 'FUSION_CONFIG':'nonexistent.json'}), patch('subprocess.run') as run, contextlib.redirect_stdout(io.StringIO()):
                exec(compile(code, 'slurm', 'exec'), {})
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[2], 'regression_o5_fusion_positions_nn.py')
            for flag,value in [('--dataset',ds),('--decoder',model),('--seed',str(seed))]:
                self.assertEqual(cmd[cmd.index(flag)+1],value)
            self.assertNotIn('--config',cmd)

    def test_synthetic_training_saves_only_cc_and_trajectory(self):
        import torch._dynamo  # Load lazy optimizer dependencies before sys.modules patches.
        torch.set_num_threads(1)
        # Synthetic preprocessing skips MNE filtering and sklearn estimator APIs.
        stubs = {}
        if importlib.util.find_spec('mne') is None:
            stubs['mne'] = types.ModuleType('mne')
        if importlib.util.find_spec('sklearn') is None:
            stubs['sklearn'] = types.ModuleType('sklearn')
            base = types.ModuleType('sklearn.base')
            base.BaseEstimator = type('BaseEstimator', (), {})
            base.TransformerMixin = type('TransformerMixin', (), {})
            stubs['sklearn.base'] = base
        with patch.dict('sys.modules', stubs):
            prepared = importlib.import_module('models.prepareDataset')
        rng = np.random.default_rng(42)
        data = (rng.normal(size=(30,2,200,2)).astype('float32'),
                rng.normal(size=(30,5)).astype('float32'),
                rng.normal(size=(8,2,200,2)).astype('float32'),
                rng.normal(size=(8,5)).astype('float32'))
        with tempfile.TemporaryDirectory() as out:
            for model in entry.MODEL_CLASSES:
                argv=['entry','--dataset','BCIIV','--decoder',model,'--epochs','1',
                      '--batch-size','8','--D','2','--lstm-hidden','8','--save-root',out]
                with patch.dict('sys.modules', {'models.prepareDataset': prepared}), patch('sys.argv',argv), patch.object(entry,'device',torch.device('cpu')), patch.object(entry,'loadmat',return_value={}), patch.object(prepared,'prepare_taskFormatedData',side_effect=lambda *a,**kw: tuple(x.copy() for x in data)), contextlib.redirect_stdout(io.StringIO()):
                    entry.main()
                stem=Path(out)/f'BCIIV_{model}_mse_seed42_win1.0_o5'
                cc=np.load(str(stem)+'_cc.npy')
                self.assertEqual(cc.shape,(5,3));self.assertTrue(np.isfinite(cc).all())
                with np.load(str(stem)+'_trajectory.npz',allow_pickle=True) as z:
                    self.assertEqual(set(z.files),{'true','pred'})
                    for key in ('true','pred'):
                        self.assertEqual(len(z[key].item()),3)
            self.assertEqual(len(list(Path(out).iterdir())),6)
            self.assertFalse(list(Path(out).rglob('*.json')))


if __name__ == '__main__':
    unittest.main()
