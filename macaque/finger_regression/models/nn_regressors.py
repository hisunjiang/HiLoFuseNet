import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

class Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(Conv2dWithConstraint, self).forward(x)

# ------------- comparison models ---------------#
# %% MLP

# %% RNN









# %% CNN

# %% UNET
# see from https://github.com/UM-Tao/DeepFingerNet/blob/main/DeepFingerNet.py





# %% CNN RNN hybrid

# %% Transformers




# %% the proposed model

# %% ablated versions
class JointConcatGate(nn.Module):
    def __init__(self,D,F=2):
        super().__init__()
        if not isinstance(F, int) or isinstance(F, bool) or F < 1:
            raise ValueError("F must be a positive integer")
        self.gate=nn.Linear(F*D,F*D,bias=True)
        nn.init.normal_(self.gate.weight,std=.01)
        nn.init.zeros_(self.gate.bias)

    def gate_weights(self,x):
        return (2*torch.sigmoid(self.gate(x.permute(0,2,3,1)))).permute(0,3,1,2)

    def forward(self,x):
        return x*self.gate_weights(x)


class HiLoFuseNet_GatedConcat(nn.Module):
    """Symmetric F-stream encoder with gated concatenation and an LSTM.

    Input: B,C,T,F. Each stream produces D features; the gate preserves F*D.
    F=1 retains within-stream feature gating; inputs carry no modality labels.
    Branch BN/ELU/dropout remain; no BN or ELU follows the fusion gate.
    """
    def __init__(self, C, F=2, D=20, lstm_hidden=256, output_size=5,
                 dropout_prob=.5, pool_size=10):
        super().__init__()
        if not isinstance(F, int) or isinstance(F, bool) or F < 1 or pool_size != 10 or C < 1 or D < 1:
            raise ValueError('Require positive integer F, positive C,D and pool_size=10')
        self.F = F
        self.C = C
        self.D = D
        width = F * D

        # Groups=F keeps each input stream spatially independent.
        spatial = Conv2dWithConstraint(
            F, width, (C, 1), padding=0, bias=False, max_norm=1, groups=F)
        branch_bn = nn.BatchNorm2d(width)
        temporal = nn.Conv2d(
            width, width, (1, 21), padding=(0, 10), groups=width, bias=False)

        # Reproduce the former implementation's random draw for its discarded
        # pointwise convolution. This is not a layer or a trainable parameter;
        # it preserves same-seed LSTM/head/gate initialization across refactors.
        nn.init.kaiming_uniform_(torch.empty(width, width, 1, 1), a=5 ** .5)
        lstm = nn.LSTM(width, lstm_hidden, batch_first=True, bidirectional=False)
        head = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(lstm_hidden // 2, output_size),
        )
        gate = JointConcatGate(D, F=F)

        # Identity slots retain historical state_dict keys and pooling indices.
        # All layers are declared here; no parent network is constructed/edited.
        self.spatialConv = nn.Sequential(
            spatial,                           # 0: independent spatial filters
            branch_bn,                         # 1
            nn.ELU(),                          # 2
            nn.Dropout(dropout_prob),           # 3
            temporal,                          # 4: depthwise temporal filters
            gate,                              # 5: joint-conditioned feature gains
            nn.Identity(),                     # 6: no post-fusion BN
            nn.Identity(),                     # 7: no post-fusion ELU
            nn.AvgPool2d((1, pool_size), stride=pool_size),
            nn.Dropout(dropout_prob),
        )
        self.lstm1 = lstm
        self.mlp = head

    def forward(self, x):
        # B,C,T,F -> B,F,C,T -> B,F*D,1,T -> B,M,F*D.
        if x.ndim != 4 or x.shape[1] != self.C or x.shape[-1] != self.F:
            raise ValueError(f'Expected B,{self.C},T,{self.F} input')
        if x.shape[2] < 10:
            raise ValueError('Input must contain at least 10 time samples')
        encoded = self.spatialConv(x.permute(0, 3, 1, 2))
        sequence = encoded.squeeze(2).transpose(1, 2)
        temporal, _ = self.lstm1(sequence)
        return self.mlp(temporal[:, -1, :]).squeeze(-1)
