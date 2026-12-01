"""Native MoSE3 heads replayed on frame tiles without changing the clip fit."""
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import inspect
from pathlib import Path
from types import FunctionType
from .mose3_host_decode import _frames


_MODEL='mose3/models/mose3.py'
_HEADS='mose3/models/layers/transformer_head.py'
_GEOMETRY='mose3/utils/geometry.py'
_SOURCE_SHA={
    _MODEL:'ea9b5fd7a9ba28db38db4d06b05572c0bda9c60f5099e8de2a7763b8ca1666e9',
    _HEADS:'e0552ef9b66a02ae7934f91988b3dbf4be809b529977c1e1ec5ce1c58c814b77',
    _GEOMETRY:'60c11ef676d376c51c9ec9cbc6bc3b7449efd68744d54458b618c4b60e27f3d8',
}


def pinned_sources(source):
    root=Path(source).resolve(strict=True)
    for name,digest in _SOURCE_SHA.items():
        path=root/name
        if not path.is_file() or path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'changed pinned MoSE3 head source {name}')
    return root


def bound(model,attr,qualified,path):
    method=getattr(model,attr); origin_method=inspect.unwrap(method)
    fn=getattr(origin_method,'__func__',None)
    origin=inspect.getsourcefile(fn) if inspect.isfunction(fn) else None
    if (getattr(origin_method,'__self__',None) is not model or not origin or Path(origin).resolve()!=path
            or fn.__qualname__!=qualified):
        raise ValueError(f'expected pinned {qualified}')
    return method


def install_mose3_host_heads(model,source,decode_tracks,*,device,frames_per_tile,max_output_bytes):
    """Install per-instance consumers for B=1 full host feature output of _decode.

    Full native focal fit remains on the original owner CUDA device and sees
    all pixels. No per-tile fit or approximation. Native dense/pose heads and
    operations still execute on the owner; only storage/app scheduling differs.
    """
    import torch

    root=pinned_sources(source); path=root/_MODEL
    if (model.training or not callable(decode_tracks) or any(type(v) is not int or v<=0
                                          for v in (frames_per_tile,max_output_bytes))):
        raise ValueError('invalid pinned MoSE3 head staging request')
    bound(model,'forward','MoSE3.forward',path)
    geometry=bound(model,'_geometry_heads','MoSE3._geometry_heads',path)
    tracking=bound(model,'_tracking_head','MoSE3._tracking_head',path)
    rigidity=bound(model,'_rigidity_head','MoSE3._rigidity_head',path)
    decoder=bound(model.track_decoder,'forward','TemporalTrackingDecoder.forward',root/_HEADS)
    fn=inspect.unwrap(tracking).__func__; fit=fn.__globals__.get('fit_focal_from_bearings')
    if (not inspect.isfunction(fit) or fit.__qualname__!='fit_focal_from_bearings'
            or Path(inspect.getsourcefile(fit)).resolve()!=root/_GEOMETRY):
        raise ValueError('expected original full-clip MoSE3 focal fit')
    scope=ContextVar('mose3_native_head_tile',default=None)

    def use_clip_focal(ray,conf):
        state=scope.get()
        if state is None or state['rays'] is not ray or state['confidence'] is not conf or state['fit_used']:
            raise ValueError('native dense tile did not request its original clip focal')
        state['fit_used']=True
        return state['focal']
    replay=FunctionType(fn.__code__,{**fn.__globals__,'fit_focal_from_bearings':use_clip_focal},
                        fn.__name__,fn.__defaults__,fn.__closure__)
    replay.__kwdefaults__=fn.__kwdefaults__

    @wraps(decoder)
    def tile_decoder(hidden,xpos,N,condition_idx):
        stage=scope.get()
        if stage is None:raise ValueError('enabled MoSE3 dense head requires a staged temporal result')
        if (stage['used'] or stage['feat'] is not hidden or stage['pos'] is not xpos
                or stage['cond'] is not condition_idx or N!=hidden.shape[0]):
            raise ValueError('native MoSE3 head requested the wrong temporal tile')
        stage['used']=True
        return stage['decoded']

    def require_host(feat,pos,n):
        if (model.training or torch.is_grad_enabled() or feat.device.type!='cpu'
                or feat.ndim!=3 or feat.shape[0]!=n or pos.shape!=(*feat.shape[:2],2)):
            raise ValueError('host MoSE3 dense heads require inference and the original single-video frame layout')

    def unpack(parts,n):
        if any(t.ndim<2 or t.shape[:2]!=(1,n) for t in parts):
            raise ValueError('native MoSE3 head changed frame layout')
        return tuple(t[0] for t in parts)

    @wraps(geometry)
    def staged_geometry(feat_geom,pos,N,H,W):
        require_host(feat_geom,pos,N)
        flat=_frames(N,frames_per_tile,lambda l,r:unpack(geometry(feat_geom[l:r].to(device),
              pos[l:r].to(device),r-l,H,W),r-l),max_output_bytes)
        return tuple(t.unsqueeze(0) for t in flat)

    @wraps(rigidity)
    def staged_rigidity(feat_track,pos,N,H,W):
        require_host(feat_track,pos,N)
        flat,=_frames(N,frames_per_tile,lambda l,r:unpack((rigidity(feat_track[l:r].to(device),
              pos[l:r].to(device),r-l,H,W),),r-l),max_output_bytes)
        return flat.unsqueeze(0)

    @wraps(tracking)
    def staged_tracking(feat_track,pos,N,H,W,condition_idx,ray_xy,conf):
        require_host(feat_track,pos,N)
        if ray_xy.shape!=(1,N,H,W,2) or conf.shape!=(1,N,H,W,1) or condition_idx.shape!=(N,):
            raise ValueError('original full MoSE3 focal inputs/conditions required')
        decoded=decode_tracks(feat_track,pos,N,condition_idx)
        if decoded.ndim!=3 or decoded.shape[:2]!=feat_track.shape[:2] or decoded.device.type!='cpu':
            raise ValueError('complete ordered MoSE3 temporal decoder result required')
        with torch.autocast(torch.device(device).type,enabled=False):
            focal=fit(ray_xy.to(device),conf.to(device))
        if focal.shape!=(1,2):raise ValueError('unexpected original MoSE3 focal layout')

        def run(lo,hi):
            # The original dense method passes exactly these objects into its
            # track decoder and focal solver. Only the two staged lookups vary.
            state={'feat':feat_track[lo:hi].to(device),'pos':pos[lo:hi].to(device),
                   'cond':condition_idx[lo:hi].to(device),'decoded':decoded[lo:hi].to(device),
                   'rays':ray_xy[:,lo:hi],'confidence':conf[:,lo:hi],'focal':focal,
                   'used':False,'fit_used':False}
            token=scope.set(state)
            try:
                a,b,c,local_focal=replay(model,state['feat'],state['pos'],hi-lo,H,W,state['cond'],
                                         state['rays'],state['confidence'])
            finally:
                scope.reset(token)
            if not state['used'] or not state['fit_used'] or local_focal is not focal:
                raise ValueError('native MoSE3 dense tile did not use the original global context')
            return unpack((a,b,c),hi-lo)
        tracks,vis,pix=_frames(N,frames_per_tile,run,max_output_bytes)
        return tracks[None],vis[None],pix[None],focal.cpu()

    model.track_decoder.forward=tile_decoder
    model._geometry_heads=staged_geometry
    model._tracking_head=staged_tracking
    model._rigidity_head=staged_rigidity
    return 3
