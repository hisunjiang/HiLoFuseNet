"""Variable-stream GatedConcat tests, including single-stream feature swaps."""
import unittest
import torch
from models.nn_regressors_cross_fusion import build_model
from models.nn_regressors import JointConcatGate

class VariableStreamTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_shapes_gradients_and_checkpoint_roundtrip(self):
        for f in (1, 2, 5, 20):
            with self.subTest(streams=f):
                kwargs = dict(C=3, F=f, D=4, lstm_hidden=12, output_size=5, dropout_prob=0)
                model = build_model('HiLoFuseNet_GatedConcat', **kwargs).eval()
                x = torch.randn(2, 3, 100, f, requires_grad=True)
                y = model(x)
                self.assertEqual(y.shape, (2, 5))
                self.assertEqual(model.lstm1.input_size, f*4)
                self.assertEqual(model.spatialConv[5].gate.in_features, f*4)
                y.square().mean().backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
                for i in range(f):
                    self.assertGreater(x.grad[..., i].abs().sum().item(), 0)
                restored = build_model('HiLoFuseNet_GatedConcat', **kwargs).eval()
                restored.load_state_dict(model.state_dict(), strict=True)
                torch.testing.assert_close(model(x), restored(x))

    def test_selection_is_external(self):
        model = build_model('HiLoFuseNet_GatedConcat', C=3, F=1, D=4,
                            lstm_hidden=12, output_size=1, dropout_prob=0).eval()
        x = torch.randn(2, 3, 100, 2)
        for i in (0, 1):
            selected = x[..., i:i+1]
            y = model(selected)
            self.assertEqual(y.shape, (2,))
            changed = x.clone()
            changed[..., 1-i] = float('nan')
            torch.testing.assert_close(y, model(changed[..., i:i+1]))
        self.assertIsInstance(model.spatialConv[5], JointConcatGate)
        for shape in ((2, 3, 100), (2, 3, 100, 2), (2, 3, 9, 1)):
            with self.assertRaises(ValueError):
                model(torch.randn(*shape))
        for f in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                build_model('HiLoFuseNet_GatedConcat', C=3, F=f)

if __name__ == '__main__':
    unittest.main()
