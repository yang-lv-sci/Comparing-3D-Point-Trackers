"""Pinned metric DA3: immutable CPU exports from one owned local buffer."""
from functools import wraps
from hashlib import sha256
from pathlib import Path

from .da3_host_exports_v5 import _DA3, _method, depth_from_host


_GIB=2**30
_METRIC='track4world/nets/external/depth_anything_3/'
_DPT=_METRIC+'model/dpt.py'
_FILES={
    _DA3:'aa1a134ac2cdac3d5ef7630bca22eeacb47a99b3e81a97a2a62d65968b1739f5',
    _DPT:'d4f70e867cb31fd26e807746b63fe21517e5385464acee0096a3021ec928576c',
    _METRIC+'configs/da3metric-large.yaml':'b7051f0e1b000b7bc92d190fe87db5338364560aea2d290e0400eacf0d7dcb07',
}
_LAYERS=(4,11,17,23)


def metric_snapshot(x,norm,frames_per_call,*,max_bytes):
    """Native channel norm on patch rows; independent raw class/camera snapshot."""
    import torch
    if (torch.is_grad_enabled() or x.ndim!=4 or not all(x.shape) or x.shape[0]!=1
            or x.shape[2]<2 or norm.training or tuple(norm.normalized_shape)!=(x.shape[-1],)
            or type(frames_per_call) is not int or frames_per_call<1 or type(max_bytes) is not int):
        raise ValueError('unexpected native metric snapshot layout')
    b,s,n,c=x.shape; patches=None
    for left in range(0,s,frames_per_call):
        right=min(left+frames_per_call,s)
        tile=norm(x[:,left:right,1:])
        if tile.device!=x.device or tile.shape!=(b,right-left,n-1,c):
            raise ValueError('native metric output normalization changed shape')
        if patches is None:
            needed=b*s*c*((n-1)*tile.element_size()+x.element_size())
            if needed>max_bytes:raise MemoryError(f'native metric features need {needed} host bytes')
            patches=torch.empty((b,s,n-1,c),dtype=tile.dtype,device='cpu')
            # copy=True prevents a retained view even when testing on CPU.
            camera=x[:,:,0].to(device='cpu',copy=True).contiguous()
        if tile.dtype!=patches.dtype:raise ValueError('native metric projection dtype changed')
        patches[:,left:right].copy_(tile)
        del tile
    return (patches,camera),needed


def bind_metric_backbone(model,fallback,prepare,process,*,token_views,local_views,active,expected_embed=1024):
    import torch
    from . import dinov2_memory as dino
    if any(type(v) is not int or v<1 for v in (token_views,local_views)):
        raise ValueError('positive metric local tiles required')

    @wraps(fallback)
    def traverse(images,n=1,export_feat_layers=(),**kwargs):
        if (not active() or model.training or torch.is_grad_enabled() or images.ndim!=5
                or images.shape[0]!=1 or images.shape[1]<=max(token_views,local_views)
                or type(n) not in (list,tuple) or tuple(n)!=_LAYERS
                or type(export_feat_layers) not in (list,tuple) or export_feat_layers
                or kwargs.keys()-{'ref_view_strategy','cam_token','attn_mask'}
                or kwargs.get('cam_token') is not None or kwargs.get('attn_mask') is not None
                or model.cat_token is not False or model.alt_start!=-1 or model.rope_start!=-1
                or model.qknorm_start!=-1 or model.rope is not None or model.num_register_tokens!=0
                or model.embed_dim!=expected_embed or len(model.blocks)!=24 or any(b.training for b in model.blocks)):
            return fallback(images,n,export_feat_layers,**kwargs)
        x=dino.tiled_view_tokens(prepare,images,token_views)
        if not x.is_contiguous() or x.shape[-1]!=expected_embed:raise ValueError('metric activation is not an owned native buffer')
        outputs=[];remaining=12*_GIB
        for i,block in enumerate(model.blocks):
            y=dino.tiled_local_view_block(process,x,block,'local',None,None,local_views,reuse_input=True)
            if y is not x:raise ValueError('metric local block did not reuse its owned destination')
            if i in _LAYERS:
                level,used=metric_snapshot(x,model.norm,local_views,max_bytes=remaining)
                outputs.append(level);remaining-=used
                print('v6_da3_metric_export',{'layer':i,'frames':int(x.shape[1]),'bytes':used},flush=True)
        return tuple(outputs),[]

    return traverse


def metric_depth_from_host(native,feats,H,W,*,device):
    # Pinned metric DPT's normal chunk path is a single native batch.
    if len(feats)!=4 or any(feat[0].ndim!=4 or feat[0].shape[0]!=1 for feat in feats):
        raise ValueError('metric DPT host staging is pinned to one batch/four levels')
    return depth_from_host(native,feats,H,W,device=device,chunk_frames=2)


def install_metric_depth(model,source,active):
    root=Path(source).resolve(strict=True)
    for path,expected in _FILES.items():
        if sha256((root/path).read_bytes()).hexdigest()!=expected:
            raise ValueError('changed pinned DA3 metric source '+path)
    metric=model.backbone.model.da3_metric; target=metric.backbone.pretrained
    if metric.cam_dec is not None or target.cat_token is not False or target.embed_dim!=1024:
        raise ValueError('unexpected locked DA3 metric geometry branch')
    depth=_method(metric,'_process_depth_head','DepthAnything3Net._process_depth_head',root/_DA3)
    forward=_method(metric.head,'forward','DPT.forward',root/_DPT)
    inner=_method(metric.head,'_forward_impl','DPT._forward_impl',root/_DPT)
    as_dict=forward.__func__.__globals__['Dict']

    @wraps(depth)
    def staged(feats,H,W):
        if not active() or feats[0][0].device.type!='cpu':return depth(feats,H,W)
        output=metric_depth_from_host(inner,feats,H,W,device=next(metric.head.parameters()).device)
        print('v6_da3_metric_depth',{'frames':int(feats[0][0].shape[1]),'levels':len(feats)},flush=True)
        return as_dict(output)

    metric._process_depth_head=staged
    return target,active
