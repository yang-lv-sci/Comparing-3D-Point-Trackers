"""MoSE3 opt-in: original RGB on host between per-frame encoder calls."""
from functools import wraps
from hashlib import sha256
from .mose3_host_decode import _frames
from .mose3_host_heads import _MODEL,bound,pinned_sources


_PI3='mose3/models/pi3.py'
_PI3_SHA='7a60afc0b130ab9e553bbe2c1bb922fa3e58a09153197f5316f2fe6124e6dd35'


def install_mose3_host_input(model,source,*,device,frames_per_tile,max_patch_bytes):
    """Select only the explicit CPU-RGB route; invoke staged full-clip heads unchanged."""
    import torch

    root=pinned_sources(source); pi3=root/_PI3
    if pi3.resolve()!=pi3 or sha256(pi3.read_bytes()).hexdigest()!=_PI3_SHA:
        raise ValueError('unexpected native MoSE3 Pi3 normalization source')
    if any(type(v) is not int or v<=0 for v in (frames_per_tile,max_patch_bytes)):
        raise ValueError('invalid MoSE3 RGB/encoder host budget')
    native=bound(model,'forward','MoSE3.forward',root/_MODEL)

    @wraps(native)
    def forward(imgs,query_frame_idx):
        if model.training or torch.is_grad_enabled() or not isinstance(imgs,torch.Tensor) or imgs.device.type!='cpu':
            raise ValueError('enabled MoSE3 inference requires the original host RGB tensor')
        if (imgs.ndim!=5 or imgs.shape[0]!=1 or imgs.shape[2]!=3 or not all(imgs.shape)
                or imgs.dtype!=torch.float32 or type(query_frame_idx) is not int
                or not 0<=query_frame_idx<imgs.shape[1]):
            raise ValueError('host MoSE3 encoder expects one original full video and original query index')
        _,n,_,h,w=imgs.shape; base=model.base

        def encode(lo,hi):
            tile=imgs[0,lo:hi].to(device)
            tile=(tile-base.image_mean)/base.image_std
            part=base.encoder(tile,is_training=True)
            if isinstance(part,dict):part=part['x_norm_patchtokens']
            return (part,)
        hidden,=_frames(n,frames_per_tile,encode,max_patch_bytes)
        geom,track,pos,condition=model._decode(hidden,n,h,w,query_frame_idx)
        del hidden
        poses,points,conf,rays=model._geometry_heads(geom,pos,n,h,w)
        del geom
        tracks,logits,pix,focal=model._tracking_head(track,pos,n,h,w,condition,rays,conf)
        del rays,conf
        rigidity=model._rigidity_head(track,pos,n,h,w)
        return {'tracks_local':tracks,'visibility_logits':logits,'rigidity_emb':rigidity,
                'tracks_pix_norm':pix,'track_focal':focal,'camera_poses':poses,'point_map':points,
                'query_frame_idx':int(query_frame_idx)}
    model.forward=forward
    return 1
