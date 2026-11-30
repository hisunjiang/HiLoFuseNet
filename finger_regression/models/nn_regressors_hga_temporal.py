"""HGA-only temporal encoding controls. Input [B,C,T,1], output [B,5]."""
import torch
from torch import nn
from torch.nn import functional as Fnn
from .nn_regressors import LSTM


class LSTM_HGA(LSTM):
    """Original LSTM_HGA backend with mean pooling performed inside the model."""
    temporal = False
    residual = False

    def __init__(self,C,F=1,lstm_hidden=256,output_size=5,dropout_prob=.5,
                 pool_size=10,temporal_kernel=21):
        if F != 1 or type(C) is not int or C < 1:
            raise ValueError('Require one HGA stream and positive electrode count')
        if type(pool_size) is not int or pool_size < 1:
            raise ValueError('pool_size must be a positive integer')
        if type(temporal_kernel) is not int or temporal_kernel < 1 or temporal_kernel % 2 == 0:
            raise ValueError('temporal_kernel must be a positive odd integer')
        if type(lstm_hidden) is not int or lstm_hidden < 2:
            raise ValueError('lstm_hidden must be >= 2')
        # Backend is constructed first, identically for every model with the same seed.
        super().__init__(input_size=C,hidden_size=lstm_hidden,output_size=output_size,
                         num_layers=1,dropout_prob=dropout_prob)
        self.C,self.pool_size = C,pool_size
        if self.temporal:
            # CPU construction: preserve the caller RNG for paired dropout/sampling.
            # The retained temporal model keeps its original convolution initialization.
            with torch.random.fork_rng(devices=[]):
                self.conv = nn.Conv1d(C,C,temporal_kernel,padding=temporal_kernel//2,
                                      groups=C,bias=False)
            self.activation = nn.ELU()

    def encode(self,x):
        if x.ndim != 4 or x.shape[1] != self.C or x.shape[-1] != 1:
            raise ValueError('Expected [B,C,T,1] HGA-only input')
        if x.shape[2] < self.pool_size or x.shape[2] % self.pool_size:
            raise ValueError('Temporal length must be divisible by pool_size')
        h = x[...,0]
        if self.temporal:
            update = self.activation(self.conv(h))
            h = h + update if self.residual else update
        return Fnn.avg_pool1d(h,self.pool_size,self.pool_size).transpose(1,2)

    def forward(self,x):
        sequence,_ = self.lstm(self.encode(x))
        return self.mlp(sequence[:,-1]).squeeze(-1)


class LSTM_HGA_TemporalResidual(LSTM_HGA):
    """Electrode-wise Conv21 -> ELU, added to HGA before pool10."""
    temporal = True
    residual = True


MODEL_VERSION = 'hga_baseline_temporal_residual_v3'
MODEL_CLASSES = {c.__name__:c for c in (LSTM_HGA,LSTM_HGA_TemporalResidual)}
COMMON_KEYS = {'lstm_hidden','output_size','dropout_prob'}
ENCODING_KEYS = {'pool_size','temporal_kernel'}


def effective_settings(name,settings):
    if name not in MODEL_CLASSES:
        raise ValueError(f'Unknown model: {name}')
    if set(settings)-COMMON_KEYS-ENCODING_KEYS:
        raise ValueError('Unknown model settings')
    return {k:v for k,v in settings.items() if name != 'LSTM_HGA' or k != 'temporal_kernel'}


def build_model(name,C,F=1,**settings):
    return MODEL_CLASSES[name](C=C,F=F,**effective_settings(name,settings))


def model_description(name):
    cls=MODEL_CLASSES[name]
    return dict(input='HGA only; standardized/clipped envelope',
                temporal='depthwise Conv1d then ELU' if cls.temporal else 'none',
                residual='H + ELU(Conv(H)); fixed coefficient 1' if cls.residual else 'none',
                pooling='nonoverlapping average after temporal encoding',
                spatial_projection='none',normalization='no encoder BN',
                time_model='one-layer LSTM; input_size equals electrode count',
                padding='symmetric zero padding; window-based, not token-wise causal',
                initialization='identical backend initialization across the two models')
