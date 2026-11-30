"""Fusion comparisons, including GatedConcat-based pre/mid/post architectures."""
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from .nn_regressors import (HiLoFuseNet as Original, JointConcatGate,
                            HiLoFuseNet_GatedConcat, HiLoFuseNet_PreFusion, HiLoFuseNet_PostFusion)

class TemporalFirst(nn.Module):
    def __init__(self, channels, kernels):
        super().__init__()
        self.filters = nn.ModuleList([
            nn.Conv1d(channels, channels, k, padding=k//2,
                      groups=channels, bias=False) for k in kernels])
        self.mix = nn.Conv1d(channels*len(kernels), channels, 1,
                             groups=channels, bias=False)
        self.gain = nn.Parameter(torch.full((1, channels, 1), 0.1))

    def forward(self, x):
        features = torch.stack([f(x) for f in self.filters], dim=2).flatten(1, 2)
        return x + self.gain * self.mix(features)



class HGAEncoder(nn.Module):
    """Preserved TemporalFirst ordering: temporal residual -> spatial -> BN/ELU/dropout."""
    def __init__(self, prefix, channels, kernels=(11,31)):
        super().__init__()
        self.spatial = prefix[0]
        self.post = nn.Sequential(*list(prefix.children())[1:])
        self.local = TemporalFirst(channels,kernels)

    def forward(self,x):
        return self.post(self.spatial(self.local(x.squeeze(1)).unsqueeze(1)))



def _half_grid(z):
    # j=0 -> .5*z[0], j=1 -> .5*(z[0]+z[1]), ..., j=T -> .5*z[T-1].
    return F.avg_pool1d(F.pad(z,(1,1)),2,stride=1)



def _slice_bn(bn,start,end):
    result=copy.deepcopy(bn)
    result.num_features=end-start
    result.weight=nn.Parameter(bn.weight[start:end].detach().clone())
    result.bias=nn.Parameter(bn.bias[start:end].detach().clone())
    result.running_mean=bn.running_mean[start:end].clone()
    result.running_var=bn.running_var[start:end].clone()
    return result



def _spatial_prefix(original,index,D):
    start,end=index*D,(index+1)*D
    conv=copy.deepcopy(original[0])
    conv.in_channels,conv.out_channels,conv.groups=1,D,1
    conv.weight=nn.Parameter(original[0].weight[start:end].detach().clone())
    return nn.Sequential(conv,_slice_bn(original[1],start,end),
                         copy.deepcopy(original[2]),copy.deepcopy(original[3]))



class LegacyBranch(nn.Module):
    """Slice one original grouped branch, preserving weights/BN state/operators."""
    def __init__(self,original,index,D):
        super().__init__()
        self.prefix=_spatial_prefix(original,index,D)
        self.temporal=copy.deepcopy(original[4])
        self.temporal.in_channels=self.temporal.out_channels=self.temporal.groups=D
        self.temporal.weight=nn.Parameter(original[4].weight[index*D:(index+1)*D].detach().clone())

    def forward(self,x): return self.temporal(self.prefix(x))



class ReplacementFront(nn.Module):
    def __init__(self,hga,lfs):
        super().__init__()
        self.hga,self.lfs=hga,lfs

    def forward(self,x):
        return torch.cat((self.hga(x[:,0:1]),self.lfs(x[:,1:2])),dim=1)



class _AlignedHGA(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, x):
        return _half_grid(self.encoder(x).squeeze(2)).unsqueeze(2)



class HiLoFuseNet_HGA_TemporalFirst(Original):
    """Electrode-wise temporal residual, then original spatial projection."""
    def __init__(self, C, F=2, D=20, lstm_hidden=256, output_size=5,
                 dropout_prob=.5, pool_size=10, temporal_kernels=(11,31)):
        if F != 2 or pool_size != 10:
            raise ValueError('Require two streams and pool_size=10')
        if not temporal_kernels or any(type(k) is not int or k < 1 or k % 2 == 0 for k in temporal_kernels):
            raise ValueError('Temporal kernels must be positive odd integers')
        super().__init__(C,F,lstm_hidden,output_size,D,dropout_prob)
        original = self.spatialConv
        lfs = LegacyBranch(original,1,D)
        hga = HGAEncoder(_spatial_prefix(original,0,D), C, temporal_kernels)
        self.spatialConv = nn.Sequential(
            ReplacementFront(_AlignedHGA(hga),lfs), *list(original.children())[5:])



class HiLoFuseNet_HGA_MultiScaleGatedConcat(nn.Module):
    """Nonlinear multiscale HGA -> D channels; gated concat with LFS, no output projection."""
    def __init__(self,C,F=2,D=20,lstm_hidden=256,output_size=5,
                 dropout_prob=.5,pool_size=10,temporal_kernels=(11,21,31)):
        super().__init__()
        if F!=2 or pool_size!=10 or C<1 or D<1 or tuple(temporal_kernels)!=(11,21,31):
            raise ValueError('Require positive C,D, two streams, pool_size=10 and kernels11/21/31')
        self.C,self.D,self.pool_size=C,D,pool_size
        original=Original(C,F,lstm_hidden,output_size,D,dropout_prob)
        self.lfs=LegacyBranch(original.spatialConv,1,D)
        self.h_filters=nn.ModuleList([nn.Conv1d(C,C,k,padding=k//2,groups=C,bias=False) for k in temporal_kernels])
        self.h_activation=nn.ELU()
        # Preserve seeded initialization from historical runs; this temporary
        # draw is not a layer or trainable parameter in the retained model.
        nn.init.kaiming_uniform_(torch.empty(2*D,4*C+D,1),a=math.sqrt(5))
        self.add_module('fusion',None)  # Preserve parameter traversal order too.
        self.lstm1=copy.deepcopy(original.lstm1)
        self.mlp=copy.deepcopy(original.mlp)
        self.h_projection=nn.Conv1d(4*C,D,1,bias=False)
        self.fusion=JointConcatGate(D)

    def encode_hga(self,h):
        features=self.h_activation(torch.cat([h]+[conv(h) for conv in self.h_filters],dim=1))
        return self.h_projection(features)

    def fused_sequence(self,x,return_attention=False):
        if x.ndim!=4 or x.shape[1]!=self.C or x.shape[-1]!=2:
            raise ValueError('Expected B,C,T,2')
        if x.shape[2]<self.pool_size or x.shape[2]%self.pool_size:
            raise ValueError('Time length must be a positive multiple of pool_size')
        h=_half_grid(self.encode_hga(x[:,:,:,0]))
        l=self.lfs(x[:,:,:,1].unsqueeze(1)).squeeze(2)
        h=F.avg_pool1d(h,self.pool_size,self.pool_size)
        l=F.avg_pool1d(l,self.pool_size,self.pool_size)
        z=torch.cat((h,l),dim=1).unsqueeze(2)
        seq=self.fusion(z).squeeze(2).transpose(1,2)
        return (seq,None) if return_attention else seq


    def forward(self,x):
        y,_=self.lstm1(self.fused_sequence(x))
        return self.mlp(y[:,-1])



class HiLoFuseNet_DirectConcat(HiLoFuseNet_GatedConcat):
    """Matched gate ablation: retain pooling/dropout, remove only feature gating."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.spatialConv[5]=nn.Identity()


def build_model(name,C,F=2,**settings):
    if name=='HiLoFuseNet':
        if F!=2 or settings.get('pool_size',10)!=10:
            raise ValueError('Require two streams and pool_size=10')
        kwargs=effective_settings(name,settings)
        kwargs.pop('pool_size',None)
        kwargs.setdefault('D',20)
        kwargs.setdefault('output_size',5)
        return Original(C=C,F=F,**kwargs)
    return MODEL_CLASSES[name](C=C,F=F,**effective_settings(name,settings))



MODEL_VERSION='gated_fusion_v28_variable_streams_k21'
MODEL_CLASSES={
    'HiLoFuseNet_HGA_TemporalFirst':HiLoFuseNet_HGA_TemporalFirst,
    'HiLoFuseNet_HGA_MultiScaleGatedConcat':HiLoFuseNet_HGA_MultiScaleGatedConcat,
    'HiLoFuseNet':Original,
    'HiLoFuseNet_GatedConcat':HiLoFuseNet_GatedConcat,
    'HiLoFuseNet_DirectConcat':HiLoFuseNet_DirectConcat,
    'HiLoFuseNet_PreFusion':HiLoFuseNet_PreFusion,
    'HiLoFuseNet_PostFusion':HiLoFuseNet_PostFusion,
}
COMMON_KEYS={'D','lstm_hidden','output_size','dropout_prob'}
REPRESENTATION_KEYS={'pool_size','temporal_kernels'}
HGA_KEYS=set()


def effective_settings(name,settings):
    if name not in MODEL_CLASSES:raise ValueError(name)
    if set(settings)-COMMON_KEYS-REPRESENTATION_KEYS:raise ValueError('Unknown settings')
    ignored={'temporal_kernels'}
    if name=='HiLoFuseNet_HGA_TemporalFirst':ignored=set()
    result={k:v for k,v in settings.items() if k not in ignored}
    if name=='HiLoFuseNet_HGA_MultiScaleGatedConcat':result['temporal_kernels']=[11,21,31]
    return result


def model_description(name):
    if name == 'HiLoFuseNet_PreFusion':
        return dict(fusion_position='pre', fusion='joint groups=1 spatial projection; no gate',
                    temporal_kernel=21, spatial_output='2D',
                    post_fusion='BN/ELU/dropout -> depthwise temporal21 -> mean10/dropout',
                    time_model='shared LSTM hidden H; unchanged H-input MLP', reference=False)
    if name == 'HiLoFuseNet_PostFusion':
        return dict(fusion_position='post', fusion='concatenate final branch LSTM states; no gate',
                    temporal_kernel=21, encoding='independent grouped spatial/depthwise temporal branches',
                    time_model='separate mean10/dropout and LSTM per branch; each hidden H/2',
                    readout='concatenated H features -> unchanged shared MLP',
                    capacity_control='head width matched; total parameters not matched', reference=False)
    if name=='HiLoFuseNet_DirectConcat':
        return dict(temporal_kernel=21, hga_encoding='grouped spatial / depthwise temporal21 branch',
                    lfs_encoding='unchanged original spatial/temporal branch',
                    fusion='identity concatenation; matched GatedConcat ablation',
                    post_fusion='mean10/dropout only; post-fusion BN and ELU removed',
                    time_model='LSTM B,M,F*D; hidden/head unchanged',reference=False)
    if name=='HiLoFuseNet_GatedConcat':
        return dict(fusion_position='mid', temporal_kernel=21, hga_encoding='grouped spatial / depthwise temporal21 branch',
                    lfs_encoding='unchanged original spatial/temporal branch',
                    fusion='z=concat(F streams); z*2sigmoid(Wz+b); F=1 retains feature gating',
                    post_fusion='mean10/dropout only; post-gate BN and ELU removed',
                    time_model='LSTM B,M,F*D; hidden/head unchanged',reference=False)
    if name=='HiLoFuseNet_HGA_MultiScaleGatedConcat':
        return dict(hga_encoding='concat(raw,k11,k21,k31) -> ELU -> bias-free 1x1(4C,D) -> half-grid -> mean10',
                    lfs_encoding='unchanged original spatial/temporal branch -> mean10',
                    fusion='z=[H;L]; z*2sigmoid(Wz+b); per-time feature gate preserving 2D channels',
                    post_fusion='none; no output projection, BN, ELU or dropout',
                    time_model='unchanged LSTM input2D default40; head unchanged',reference=False)

    if name=='HiLoFuseNet_HGA_TemporalFirst':
        return dict(hga_encoding='TemporalFirst then C->D spatial projection',
                    lfs_encoding='original spatial and temporal filtering',
                    fusion='pointwise before pooling',time_model='shared LSTM',reference=True)

    if name=='HiLoFuseNet':
        return dict(hga_encoding='original spatial/temporal branch',lfs_encoding='original spatial/temporal branch',
                    fusion='original pointwise 2D->2D',post_fusion='BN/ELU/mean10/dropout',
                    time_model='LSTM B,M,2D',reference=True)
    raise ValueError(name)
