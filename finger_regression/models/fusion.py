"""Fusion configurations evaluated in the manuscript."""
from torch import nn
from .nn_regressors import HiLoFuseNet_GatedConcat, HiLoFuseNet_PreFusion, HiLoFuseNet_PostFusion

class HiLoFuseNet_DirectConcat(HiLoFuseNet_GatedConcat):
    """Matched gate ablation: retain pooling/dropout, remove only feature gating."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.spatialConv[5]=nn.Identity()


MODEL_CLASSES = {cls.__name__: cls for cls in (
    HiLoFuseNet_GatedConcat, HiLoFuseNet_DirectConcat, HiLoFuseNet_PreFusion, HiLoFuseNet_PostFusion)}
MODEL_VERSION = 'gated_concat_k21'
COMMON_KEYS = {'D', 'lstm_hidden', 'output_size', 'dropout_prob'}
REPRESENTATION_KEYS = {'pool_size'}
HGA_KEYS = set()

def effective_settings(name, settings):
    if name not in MODEL_CLASSES:
        raise ValueError(name)
    if set(settings) - COMMON_KEYS - REPRESENTATION_KEYS:
        raise ValueError('Unknown model settings')
    return dict(settings)

def build_model(name, C, F=2, **settings):
    return MODEL_CLASSES[name](C=C, F=F, **effective_settings(name, settings))

def model_description(name):
    if name == 'HiLoFuseNet_PreFusion':
        return dict(fusion_position='pre', fusion='joint groups=1 spatial projection; no gate', temporal_kernel=21, spatial_output='2D', post_fusion='BN/ELU/dropout -> depthwise temporal21 -> mean10/dropout', time_model='shared LSTM hidden H; unchanged H-input MLP', reference=False)
    if name == 'HiLoFuseNet_PostFusion':
        return dict(fusion_position='post', fusion='concatenate final branch LSTM states; no gate', temporal_kernel=21, encoding='independent grouped spatial/depthwise temporal branches', time_model='separate mean10/dropout and LSTM per branch; each hidden H/2', readout='concatenated H features -> unchanged shared MLP', capacity_control='head width matched; total parameters not matched', reference=False)
    if name == 'HiLoFuseNet_DirectConcat':
        return dict(temporal_kernel=21, hga_encoding='grouped spatial / depthwise temporal21 branch', lfs_encoding='unchanged original spatial/temporal branch', fusion='identity concatenation; matched GatedConcat ablation', post_fusion='mean10/dropout only; post-fusion BN and ELU removed', time_model='LSTM B,M,F*D; hidden/head unchanged', reference=False)
    if name == 'HiLoFuseNet_GatedConcat':
        return dict(fusion_position='mid', temporal_kernel=21, hga_encoding='grouped spatial / depthwise temporal21 branch', lfs_encoding='unchanged original spatial/temporal branch', fusion='z=concat(F streams); z*2sigmoid(Wz+b); F=1 retains feature gating', post_fusion='mean10/dropout only; post-gate BN and ELU removed', time_model='LSTM B,M,F*D; hidden/head unchanged', reference=False)
    raise ValueError(name)
