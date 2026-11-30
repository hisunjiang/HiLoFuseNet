import contextlib
import io
import itertools
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from models.nn_regressors_cross_fusion import MODEL_CLASSES,build_model

class FusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)

    def make(self,name='HiLoFuseNet_GatedConcat',C=8):
        torch.manual_seed(42)
        return build_model(name,C=C,D=4,lstm_hidden=12,output_size=5,dropout_prob=0)

    def test_shapes_gradients_and_training(self):
        from models.nn_train_and_test import train,validation
        from models.nn_lossFunc import MSELoss
        from torch.utils.data import TensorDataset,DataLoader
        for name in MODEL_CLASSES:
            m=self.make(name)
            x=torch.randn(4,8,200,2,requires_grad=True)
            y=m(x);self.assertEqual(y.shape,(4,5));y.square().mean().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()),name)
            loader=DataLoader(TensorDataset(x.detach(),torch.randn(4,5)),batch_size=2)
            optimizer=torch.optim.Adam(m.parameters(),lr=.001)
            for result in (train(loader,m,optimizer,MSELoss(),'cpu'),validation(loader,m,MSELoss(),'cpu')):
                self.assertTrue(all(torch.isfinite(torch.as_tensor(v)).all() for v in result))

    def test_lstm_time_axis_and_learned_readout(self):
        for name in MODEL_CLASSES:
            if name == 'HiLoFuseNet_PostFusion': continue  # separate branch LSTMs tested below
            model=self.make(name).eval();captured=[]
            hook=model.lstm1.register_forward_pre_hook(lambda m,args:captured.append(args[0]))
            x=torch.randn(2,8,200,2);model(x);hook.remove()
            self.assertEqual(captured[0].shape,(2,20,model.lstm1.input_size))
            if hasattr(model,'fused_sequence'):torch.testing.assert_close(captured[0],model.fused_sequence(x))
        model=self.make()
        for c in (3,17):self.assertEqual(self.make(C=c)(torch.randn(2,c,100,2)).shape,(2,5))






    def test_retained_gate_formulas_and_alignment(self):
        from models.nn_regressors_cross_fusion import _half_grid,effective_settings
        for name in ('HiLoFuseNet_HGA_MultiScaleGatedConcat',):
            m=self.make(name).eval();x=torch.randn(2,8,200,2)
            if hasattr(m,'h_filters'):
                self.assertEqual([f.kernel_size[0] for f in m.h_filters],[11,21,31])
                self.assertEqual(effective_settings(name,{'temporal_kernels':[11,31]})['temporal_kernels'],[11,21,31])
                raw=x[:,:,:,0]
                features=torch.nn.functional.elu(torch.cat([raw]+[f(raw) for f in m.h_filters],1))
                h=m.h_projection(features)
                torch.testing.assert_close(h,m.encode_hga(raw))
            else:
                h=m.hga(x[:,:,:,0].unsqueeze(1)).squeeze(2)
            h=torch.nn.functional.avg_pool1d(_half_grid(h),10,10)
            l=torch.nn.functional.avg_pool1d(m.lfs(x[:,:,:,1].unsqueeze(1)).squeeze(2),10,10)
            z=torch.cat((h,l),1).unsqueeze(2);g=m.fusion.gate_weights(z)
            torch.testing.assert_close(m.fused_sequence(x),(z*g).squeeze(2).transpose(1,2))
            altered=z.clone();altered[:,:,:,4]+=3
            torch.testing.assert_close(m.fusion(altered)[:,:,:,:4],m.fusion(z)[:,:,:,:4])
            self.assertFalse(torch.allclose(m.fusion.gate_weights(altered)[:,:,:,4],g[:,:,:,4]))
            for t in (0,5,201):
                with self.assertRaises(ValueError):m(torch.randn(2,8,t,2))

    def test_default_dimensions_and_stream_gradients(self):
        for name in MODEL_CLASSES:
            m=build_model(name,C=3).eval()
            x=torch.randn(2,3,200,2,requires_grad=True)
            self.assertEqual(m.lstm_hga.input_size if name == 'HiLoFuseNet_PostFusion' else m.lstm1.input_size,
                             20 if name == 'HiLoFuseNet_PostFusion' else 40)
            y=m(x);self.assertEqual(y.shape,(2,5));y.square().sum().backward()
            for stream in (0,1):self.assertGreater(x.grad[:,:,:,stream].abs().sum().item(),0,name)

    def test_gated_concat_kernel21_and_removes_post_bn_elu(self):
        b=self.make('HiLoFuseNet_GatedConcat').eval()
        self.assertEqual(b.spatialConv[4].kernel_size,(1,21))
        self.assertEqual(b.spatialConv[4].padding,(0,10))
        self.assertIsInstance(b.spatialConv[6],torch.nn.Identity)
        self.assertIsInstance(b.spatialConv[7],torch.nn.Identity)
        self.assertIsInstance(b.spatialConv[1],torch.nn.BatchNorm2d)
        self.assertIsInstance(b.spatialConv[2],torch.nn.ELU)
        self.assertIsInstance(b.spatialConv[9],torch.nn.Dropout)
        x=torch.randn(2,8,200,2)
        z=x.permute(0,3,1,2)
        for layer in list(b.spatialConv.children())[:5]:z=layer(z)
        self.assertEqual(z.shape,(2,8,1,200))
        gate=b.spatialConv[5]
        expected=z*gate.gate_weights(z)
        for layer in list(b.spatialConv.children())[6:]:expected=layer(expected)
        captured=[]
        hook=b.lstm1.register_forward_pre_hook(lambda m,args:captured.append(args[0]))
        b(x);hook.remove()
        torch.testing.assert_close(captured[0],expected.squeeze(2).transpose(1,2))
        with torch.no_grad():gate.gate.weight.zero_();gate.gate.bias.zero_()
        torch.testing.assert_close(gate(z),z,rtol=0,atol=0)

    def test_direct_concat_matched_gate_ablation(self):
        gated=self.make('HiLoFuseNet_GatedConcat').eval()
        direct=self.make('HiLoFuseNet_DirectConcat').eval()
        self.assertEqual(set(direct.state_dict()),{k for k in gated.state_dict() if not k.startswith('spatialConv.5.')})
        for k,v in direct.state_dict().items():
            torch.testing.assert_close(v,gated.state_dict()[k],rtol=0,atol=0)
        for i in (5,6,7):self.assertIsInstance(direct.spatialConv[i],torch.nn.Identity)
        self.assertEqual(sum(p.numel() for p in gated.parameters())-sum(p.numel() for p in direct.parameters()),8*8+8)
        with torch.no_grad():
            gated.spatialConv[5].gate.weight.zero_()
            gated.spatialConv[5].gate.bias.zero_()
        x=torch.randn(2,8,200,2)
        torch.testing.assert_close(gated(x),direct(x),rtol=0,atol=0)
        configured=build_model('HiLoFuseNet_DirectConcat',C=8,dropout_prob=.5)
        self.assertEqual(configured.spatialConv[3].p,.5)
        self.assertEqual(configured.spatialConv[9].p,.5)
        self.assertEqual(configured.mlp[2].p,.5)

    def test_positions_structure_and_branch_isolation(self):
        from models.nn_regressors import JointConcatGate
        pre = self.make('HiLoFuseNet_PreFusion').eval()
        mid = self.make('HiLoFuseNet_GatedConcat').eval()
        post = self.make('HiLoFuseNet_PostFusion').eval()
        self.assertEqual(pre.spatialConv[0].groups, 1)
        self.assertEqual(mid.spatialConv[0].groups, 2)
        self.assertEqual(post.spatialConv[0].groups, 2)
        self.assertIsInstance(mid.spatialConv[5], JointConcatGate)
        for model in (pre, post):
            self.assertFalse(any(isinstance(m, JointConcatGate) for m in model.modules()))
        for model in (pre, mid, post):
            self.assertEqual(model.spatialConv[4].kernel_size, (1,21))
            self.assertEqual(model.mlp[0].in_features, 12)
        self.assertEqual(post.lstm_hga.hidden_size, 6)
        self.assertEqual(post.lstm_lfs.hidden_size, 6)
        # A perturbation of either stream must not affect the other branch's state.
        x = torch.randn(2,8,200,2)
        captured = {}
        hooks = [post.lstm_hga.register_forward_hook(lambda m,a,o: captured.update(h=o[0].detach().clone())),
                 post.lstm_lfs.register_forward_hook(lambda m,a,o: captured.update(l=o[0].detach().clone()))]
        post(x)
        baseline = dict(captured)
        for stream, untouched in ((0,'l'), (1,'h')):
            altered = x.clone(); altered[:,:,:,stream] += torch.randn_like(altered[:,:,:,stream])
            post(altered)
            torch.testing.assert_close(captured[untouched],baseline[untouched],rtol=0,atol=0)
        for hook in hooks: hook.remove()
        self.assertEqual(baseline['h'].shape, (2,20,6))
        for name in ('HiLoFuseNet_PreFusion','HiLoFuseNet_GatedConcat','HiLoFuseNet_PostFusion'):
            model = build_model(name,C=8,dropout_prob=.3)
            ps = [m.p for m in model.modules() if isinstance(m,torch.nn.Dropout)]
            self.assertTrue(ps and all(p == .3 for p in ps))
        with self.assertRaises(ValueError):
            build_model('HiLoFuseNet_PostFusion',C=8,lstm_hidden=13)

    def test_config_and_all_slurm_tasks(self):
        root=Path(__file__).resolve().parents[1]
        cfg=json.loads((root/'configs/fusion_cross_attention.json').read_text())
        self.assertEqual(len(MODEL_CLASSES),7)
        self.assertEqual(cfg['decoders'],['HiLoFuseNet_PreFusion','HiLoFuseNet_GatedConcat','HiLoFuseNet_PostFusion'])
        self.assertNotIn(b'\r',(root/'submit_o5_fusion_nn.slurm').read_bytes())
        script=(root/'submit_o5_fusion_nn.slurm').read_text()
        combos=list(itertools.product(cfg['datasets'],cfg['decoders'],cfg['seeds']))
        self.assertIn(f'--array=0-{len(combos)-1}',script)
        self.assertNotIn('#SBATCH --account',script)
        self.assertNotIn('#SBATCH --mail-user',script)
        code=script.split("<<'PYCODE'\n")[1].rsplit('\nPYCODE',1)[0]
        for i,(ds,name,seed) in enumerate(combos):
            with patch.dict(os.environ,{'SLURM_ARRAY_TASK_ID':str(i),'FUSION_CONFIG':str(root/'configs/fusion_cross_attention.json')}),patch('subprocess.run') as run,contextlib.redirect_stdout(io.StringIO()):
                exec(compile(code,'slurm','exec'),{})
            command=run.call_args.args[0]
            for flag,value in (('--dataset',ds),('--decoder',name),('--seed',str(seed))):
                self.assertEqual(command[command.index(flag)+1],value)


if __name__=='__main__':unittest.main()
