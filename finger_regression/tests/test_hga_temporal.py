import json
import unittest
from pathlib import Path
import torch
from torch.nn import functional as F
from models.nn_regressors import LSTM
from models.nn_regressors_hga_temporal import MODEL_CLASSES, build_model


class HGATemporalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): torch.set_num_threads(1)

    def make(self,name):
        torch.manual_seed(42)
        return build_model(name,C=8,lstm_hidden=12,output_size=5,dropout_prob=.5)

    def test_original_lstm_equivalence_and_shared_initialization(self):
        models=[self.make(name).eval() for name in MODEL_CLASSES]
        torch.manual_seed(42)
        original=LSTM(input_size=8,hidden_size=12,output_size=5,dropout_prob=.5).eval()
        x=torch.randn(2,8,200,1)
        pooled=x.reshape(2,8,20,10,1).mean(3)
        torch.testing.assert_close(models[0](x),original(pooled),rtol=1e-5,atol=1e-6)
        for model in models:
            for attr in ('lstm','mlp'):
                for key,value in getattr(original,attr).state_dict().items():
                    torch.testing.assert_close(value,getattr(model,attr).state_dict()[key],rtol=0,atol=0)
        states=[]
        for name in MODEL_CLASSES:
            self.make(name);states.append(torch.get_rng_state())
        self.assertTrue(all(torch.equal(states[0],v) for v in states[1:]))
        self.assertEqual(sum(p.numel() for p in models[1].parameters())-sum(p.numel() for p in models[0].parameters()),8*21)

    def test_residual_exactly_adds_pooled_raw_hga(self):
        baseline,residual=[self.make(n).eval() for n in MODEL_CLASSES]
        x=torch.randn(2,8,200,1)
        expected=F.avg_pool1d(x[...,0]+F.elu(residual.conv(x[...,0])),10,10).transpose(1,2)
        torch.testing.assert_close(residual.encode(x),expected)
        self.assertEqual(residual.encode(x).shape,(2,20,8))
        with torch.no_grad(): residual.conv.weight.zero_()
        torch.testing.assert_close(residual(x),baseline(x),rtol=0,atol=0)

    def test_electrode_independence_and_gradients(self):
        for name in MODEL_CLASSES:
            model=self.make(name)
            x=torch.randn(2,8,200,1,requires_grad=True)
            altered=x.detach().clone();altered[:,0]+=10
            torch.testing.assert_close(model.encode(x)[:,:,1:],model.encode(altered)[:,:,1:],rtol=0,atol=0)
            y=model(x);self.assertEqual(y.shape,(2,5))
            y.square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_reject_wrong_stream_and_kernel(self):
        for name in MODEL_CLASSES:
            with self.assertRaises(ValueError): build_model(name,C=8,F=2)
            with self.assertRaises(ValueError): self.make(name)(torch.randn(2,8,201,1))
        with self.assertRaises(ValueError): build_model('LSTM_HGA_TemporalResidual',C=8,temporal_kernel=20)

    def test_train_validation_checkpoint_test(self):
        from torch.utils.data import DataLoader, TensorDataset
        from models.nn_train_and_test import train, validation, test, EarlyStopping_performance
        loader=DataLoader(TensorDataset(torch.randn(12,8,200,1),torch.randn(12,5)),batch_size=4)
        for name in MODEL_CLASSES:
            model=self.make(name)
            optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            train(loader,model,optimizer,torch.nn.MSELoss(),'cpu')
            loss,cc=validation(loader,model,torch.nn.MSELoss(),'cpu')
            selected=EarlyStopping_performance(patience=2)
            selected(sum(cc)/len(cc),model,0)
            selected.load_best_model(model)
            scores,target,pred=test(loader,model,'cpu')
            self.assertEqual(tuple(pred.shape),(12,5))
            self.assertTrue(torch.isfinite(torch.as_tensor(scores)).all())

    def test_training_entry_and_saved_outputs(self):
        import contextlib, io, tempfile
        import numpy as np
        from unittest.mock import patch
        import regression_o5_nn_hga_temporal as entry
        import importlib.util
        if any(importlib.util.find_spec(name) is None for name in ('mne','sklearn')):
            self.skipTest('Full entry requires mne and scikit-learn')
        import models.prepareDataset as preprocessing
        root=Path(__file__).resolve().parents[1]
        config=json.loads((root/'configs/hga_temporal.json').read_text())
        config['model'].update(lstm_hidden=12,dropout_prob=0)
        rng=np.random.default_rng(9)
        data=(rng.normal(size=(60,8,200,2)),rng.normal(size=(60,5)),
              rng.normal(size=(12,8,200,2)),rng.normal(size=(12,5)))
        with tempfile.TemporaryDirectory() as tmp:
            cfg=Path(tmp)/'config.json';cfg.write_text(json.dumps(config))
            for name in MODEL_CLASSES:
                argv=['entry','--config',str(cfg),'--decoder',name,'--epochs','1',
                      '--batch-size','16','--save-root',tmp,'--data-root',tmp]
                with patch('sys.argv',argv),patch.object(entry,'device',torch.device('cpu')), \
                     patch.object(entry,'loadmat',return_value={}), \
                     patch.object(preprocessing,'prepare_taskFormatedData',return_value=data), \
                     contextlib.redirect_stdout(io.StringIO()):
                    entry.main()
                paths=list(Path(tmp).glob(f'*/BCIIV_{name}_*_metadata.json'))
                self.assertEqual(len(paths),1)
                meta=json.loads(paths[0].read_text())
                self.assertEqual(len(meta['selected_checkpoints']),3)
                for source in meta['settings']['source_sha256']:
                    self.assertTrue((root/source).is_file(),source)
                cc=np.load(str(paths[0]).replace('_metadata.json','_cc.npy'))
                self.assertEqual(cc.shape,(5,3))
                self.assertTrue(np.isfinite(cc).all())

    def test_every_slurm_dispatch(self):
        import contextlib, io, itertools, os
        from unittest.mock import patch
        root=Path(__file__).resolve().parents[1]
        cfg=root/'configs/hga_temporal.json'
        config=json.loads(cfg.read_text())
        script=(root/'submit_o5_nn_hga_temporal.slurm').read_text()
        self.assertEqual(set(config['decoders']),set(MODEL_CLASSES))
        self.assertIn('#SBATCH --array=0-11',script)
        code=script.split("<<'PYCODE'",1)[1].split('PYCODE',1)[0]
        for i,(dataset,model,seed) in enumerate(itertools.product(config['datasets'],config['decoders'],config['seeds'])):
            with patch.dict(os.environ,{'SLURM_ARRAY_TASK_ID':str(i),'HGA_TEMPORAL_CONFIG':str(cfg)}), \
                 patch('subprocess.run') as run,contextlib.redirect_stdout(io.StringIO()):
                exec(compile(code,'slurm','exec'),{})
            command=run.call_args.args[0]
            self.assertEqual(command[command.index('--decoder')+1],model)
            self.assertEqual(command[command.index('--dataset')+1],dataset)
            self.assertEqual(command[command.index('--seed')+1],str(seed))
            self.assertTrue((root/command[2]).is_file())

if __name__ == '__main__': unittest.main()
