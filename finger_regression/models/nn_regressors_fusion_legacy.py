"""Historical fusion variants, retained only for earlier experiment imports."""
import torch
from torch import nn
from .nn_regressors import HiLoFuseNet, Conv2dWithConstraint

# %% Controlled fusion comparisons (input: B, C, T, 2; HGA then LFS)
class HiLoFuseNet_C(HiLoFuseNet):
    """Early joint spatial filtering; downstream width is unchanged."""
    def __init__(self, C, F=2, lstm_hidden=256, output_size=1, D=16, dropout_prob=0.5):
        if F != 2:
            raise ValueError("Fusion comparisons require F=2 (HGA, LFS).")
        super().__init__(C, F, lstm_hidden, output_size, D, dropout_prob)
        self.spatialConv[0] = Conv2dWithConstraint(
            F, D * F, (C, 1), padding=0, bias=False, max_norm=1, groups=1)


class HiLoFuseNet_D(HiLoFuseNet):
    """No pointwise transform; concatenated streams still mix in the LSTM."""
    def __init__(self, C, F=2, lstm_hidden=256, output_size=1, D=16, dropout_prob=0.5):
        if F != 2:
            raise ValueError("Fusion comparisons require F=2 (HGA, LFS).")
        super().__init__(C, F, lstm_hidden, output_size, D, dropout_prob)
        self.spatialConv[5] = nn.Identity()


class HiLoFuseNet_E(HiLoFuseNet):
    """Pointwise mixing within each stream; cross-stream mixing starts in LSTM."""
    def __init__(self, C, F=2, lstm_hidden=256, output_size=1, D=16, dropout_prob=0.5):
        if F != 2:
            raise ValueError("Fusion comparisons require F=2 (HGA, LFS).")
        super().__init__(C, F, lstm_hidden, output_size, D, dropout_prob)
        self.spatialConv[5] = nn.Conv2d(D * F, D * F, 1, bias=False, groups=F)


class _HiLoResidualInteraction(nn.Module):
    """u = W0[zH;zL] + gate * WI[(PH zH) * (PL zL)].

    G uses an input-independent learned vector; H uses an input-dependent
    sigmoid gate. Both start with gate=0.5 and use rank D projections.
    No time-axis mixing is introduced by this module.
    """
    def __init__(self, base, D, dynamic):
        super().__init__()
        self.base = base
        self.D = D
        self.dynamic = dynamic
        self.project_h = nn.Conv2d(D, D, 1, bias=False)
        self.project_l = nn.Conv2d(D, D, 1, bias=False)
        self.interaction = nn.Conv2d(D, 2 * D, 1, bias=False)
        if dynamic:
            self.gate = nn.Conv2d(2 * D, 2 * D, 1)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)
        else:
            self.gate_logits = nn.Parameter(torch.zeros(1, 2 * D, 1, 1))

    def forward(self, x):
        h, l = x.split(self.D, dim=1)
        q = self.interaction(self.project_h(h) * self.project_l(l))
        gate = torch.sigmoid(self.gate(x) if self.dynamic else self.gate_logits)
        return self.base(x) + gate * q


class HiLoFuseNet_G(HiLoFuseNet):
    """Pointwise baseline plus static, learned residual interaction."""
    def __init__(self, C, F=2, lstm_hidden=256, output_size=1, D=16, dropout_prob=0.5):
        if F != 2:
            raise ValueError("Fusion comparisons require F=2 (HGA, LFS).")
        super().__init__(C, F, lstm_hidden, output_size, D, dropout_prob)
        self.spatialConv[5] = _HiLoResidualInteraction(self.spatialConv[5], D, False)


class HiLoFuseNet_H(HiLoFuseNet):
    """Pointwise baseline plus input-dependent gated residual interaction."""
    def __init__(self, C, F=2, lstm_hidden=256, output_size=1, D=16, dropout_prob=0.5):
        if F != 2:
            raise ValueError("Fusion comparisons require F=2 (HGA, LFS).")
        super().__init__(C, F, lstm_hidden, output_size, D, dropout_prob)
        self.spatialConv[5] = _HiLoResidualInteraction(self.spatialConv[5], D, True)
