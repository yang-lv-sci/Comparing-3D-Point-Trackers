"""Replay pinned 4RC native heads on bounded targets with the original anchor."""
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import inspect
from pathlib import Path


_ARC = 'arc/models/arc/arc.py'
_DINO = 'arc/models/arc/dinov2/dinov2.py'
_SOURCE_SHA = {
    _ARC: 'd614fef62ddfa9e0e1ecce3e3f256fc9f72d41d8d5c8c7627db7143ed34284dd',
    _DINO: '919f79e46029bcea2478ade0c7cf71b04e9e56a5e1c9fe56bbcda62f3a916c39',
    'arc/models/arc/heads/motiondecoder.py': 'dc20a199f63e9ce6d8e1bba9fd4fe7956f00f9b8f61f58e55ff6ca95da9b8299',
    'arc/models/arc/heads/cam_dec.py': 'f7bc81d846b786e314c03eaaf809126505fa0c82eb5177b95eadbfad5beefd63',
    'arc/models/arc/heads/dpt_head.py': '2665fa666abe6f6a3d5157d8d93fb7204c9edcad0d787b63328339626634f9ae',
    'arc/models/arc/heads/dualdpt.py': '4c13747a48d874f315b960d0340c216eae3ada46772e3189b98eeb42539343da',
    'arc/models/arc/utils/geometry.py': '1443f8bae8be1c7708d412aaefef3fb0107a0d2d4fb67650284481785414a53e',
    'arc/models/arc/utils/transform.py': 'c06d9e1ee1a9b449b67adacb3a3df7c89b183002f142cdb5e30046e650ce725d',
}


def _bound(model, name, cls, file):
    actual = getattr(model,name); native = inspect.unwrap(actual)
    fn = getattr(native,'__func__',None)
    origin = inspect.getsourcefile(fn) if inspect.isfunction(fn) else None
    if (getattr(native,'__self__',None) is not model or not origin
            or Path(origin).resolve() != file or fn.__qualname__ != cls+'.'+name):
        raise ValueError(f'expected pinned {cls}.{name}')
    return actual


def _check_levels(levels, shape, patch):
    import torch

    b,n,_,h,w = shape
    patches = (h//patch)*(w//patch)
    if (h%patch or w%patch or type(levels) not in (list,tuple) or len(levels)!=4):
        raise ValueError('expected four pinned Arc levels at original patch resolution')
    width = None
    for level in levels:
        if (type(level) not in (list,tuple) or len(level)!=3
                or any(not isinstance(t,torch.Tensor) or t.device.type!='cpu' or t.dtype!=torch.float32
                       for t in level)):
            raise ValueError('expected native FP32 host (patches, camera, time)')
        p,c,t = level
        if p.ndim!=4 or p.shape[:3]!=(b,n,patches) or p.shape[-1]<=0 or p.shape[-1]%2:
            raise ValueError('unexpected Arc patch storage layout')
        width = p.shape[-1] if width is None else width
        if p.shape[-1]!=width or c.shape!=(b,n,width) or t.shape!=c.shape:
            raise ValueError('unexpected Arc raw camera/time token layout')


def _pinned_normalizer(preprocess):
    native=inspect.unwrap(preprocess).__func__
    normalize=native.__globals__.get('ImgRenormalize')
    if ((type(normalize).__module__,type(normalize).__name__)!=('torchvision.transforms.transforms','Normalize')
            or tuple(normalize.mean)!=(-1,-1,-1) or tuple(normalize.std)!=(2,2,2) or normalize.inplace):
        raise ValueError('unexpected pinned 4RC RGB normalization')
    return normalize


def pack_arc_host_rgb(views,normalize,*,device,frames_per_tile,max_host_bytes):
    """Only native RGB tiles visit the owner; the single full destination is host FP32."""
    import torch

    if (torch.is_grad_enabled() or not views or not callable(normalize)
            or type(frames_per_tile) is not int or frames_per_tile<1
            or type(max_host_bytes) is not int or max_host_bytes<1):
        raise ValueError('invalid original 4RC RGB host-packing request')
    imgs=[v['img'] for v in views]
    first=imgs[0]
    if (not isinstance(first,torch.Tensor) or first.ndim!=4 or first.shape[:2]!=(1,3) or not all(first.shape)
            or any(not isinstance(x,torch.Tensor) or x.shape!=first.shape or x.dtype!=torch.float32
                   or x.device.type!='cpu' for x in imgs)):
        raise ValueError('all original 4RC host RGB views must have the same FP32 layout')
    count=len(imgs); needed=count*first.numel()*first.element_size()
    if needed>max_host_bytes:raise MemoryError(f'complete normalized 4RC RGB needs {needed} host bytes')
    packed=torch.empty((1,count,*first.shape[1:]),device='cpu',dtype=torch.float32)
    dev=torch.device(device)
    for lo in range(0,count,frames_per_tile):
        hi=min(count,lo+frames_per_tile)
        raw=torch.stack(imgs[lo:hi],dim=1).to(dev)
        normalized=normalize(raw)
        if normalized.shape!=raw.shape or normalized.dtype!=raw.dtype or normalized.device!=raw.device:
            raise ValueError('native 4RC RGB normalization changed tile metadata')
        packed[:,lo:hi].copy_(normalized)
        del raw,normalized
    return packed


def install_arc4_host_route(model, source, build_levels, *, device, rgb_frames_per_tile, max_rgb_bytes,
                            frames_per_tile, min_views, max_output_bytes):
    """Install on one native Arc instance after the CPU-view input route.

    `build_levels(images)` runs the full ordered native backbone once and
    returns its four CPU taps. Original Arc head and camera/global coordinate
    operations then run on target tiles with the true anchor also present.
    """
    import torch

    root = Path(source).resolve(strict=True)
    if (not callable(build_levels) or any(type(v) is not int or v<=0 for v in
            (frames_per_tile,min_views,max_output_bytes,rgb_frames_per_tile,max_rgb_bytes)) or model.training):
        raise ValueError('invalid pinned Arc host route request')
    for name,digest in _SOURCE_SHA.items():
        path=root/name
        if not path.is_file() or path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'changed pinned Arc source {name}')
    forward = _bound(model,'forward','Arc',root/_ARC)
    normalize=_pinned_normalizer(_bound(model,'_preprocess_input','Arc',root/_ARC))
    _bound(model,'_normalize_track_query_idx','Arc',root/_ARC)
    heads = _bound(model,'_forward','Arc',root/_ARC)
    postprocess = _bound(model,'_postprocess_output','Arc',root/_ARC)
    _bound(model,'_process_camera_estimation','Arc',root/_ARC)
    backbone = _bound(model.backbone,'forward','DinoV2',root/_DINO)
    scope = ContextVar('arc4_target_tile',default=None)

    @wraps(backbone)
    def cached(x, **kwargs):
        tile = scope.get()
        if tile is None:
            raise ValueError('enabled Arc candidate requires staged backbone levels')
        if x is not tile[0] or kwargs != {'ref_view_strategy':'first'} or tile[2]:
            raise ValueError('Arc tried to reuse a different or already consumed target tile')
        tile[2] = True
        return tile[1], []

    @wraps(forward)
    def staged(views,use_ray_pose=False,profiling=False,force_no_output_conversion=False,inference_track=True,**kwargs):
        if (model.training or torch.is_grad_enabled() or use_ray_pose or profiling or force_no_output_conversion
                or inference_track is not True or kwargs or type(views) not in (list,tuple) or len(views)<min_views):
            raise ValueError('unsupported scope for the enabled Arc inference candidate')
        if any(not isinstance(v,dict) or not isinstance(v.get('img'),torch.Tensor)
               or v['img'].ndim!=4 or v['img'].shape[0]!=1 or v['img'].device.type!='cpu' for v in views):
            raise ValueError('expected the original Arc host RGB views')
        if 'track_query_idx' not in views[0]:
            raise ValueError('original Arc query index is missing')
        q=views[0]['track_query_idx']
        if isinstance(q,torch.Tensor) and q.dtype==torch.long and q.numel()==1:
            q=q.item()
        if type(q) is not int or not 0<=q<len(views):
            raise ValueError('exactly one valid original Arc query index is required')
        images=pack_arc_host_rgb(views,normalize,device=device,frames_per_tile=rgb_frames_per_tile,max_host_bytes=max_rgb_bytes)
        levels=build_levels(images)
        _check_levels(levels,images.shape,model.PATCH_SIZE)
        results=[]; remaining=max_output_bytes
        for left in range(0,len(views),frames_per_tile):
            right=min(left+frames_per_tile,len(views)); prepend=not left<=q<right
            indices=([q] if prepend else []) + list(range(left,right))
            take=torch.tensor(indices,dtype=torch.long,device='cpu')
            x=images.index_select(1,take).to(device)
            tile_feats=tuple(tuple(t.index_select(1,take).to(device) for t in level) for level in levels)
            state=[x,tile_feats,False]; marker=scope.set(state)
            try:
                raw=heads(x,[0 if prepend else q-left],ref_view_strategy='first',inference_track=True)
            finally:
                scope.reset(marker)
            if not state[2]:
                raise ValueError('native Arc heads did not consume all four staged levels')
            del state,tile_feats
            fields={'depth','depth_conf','pose_enc','track','conf_track','track_multi','conf_track_multi','track_query_idx'}
            if not isinstance(raw,dict) or fields-raw.keys() or any(not isinstance(raw[k],torch.Tensor) for k in fields):
                raise ValueError('missing native Arc depth, pose, track or query outputs')
            part=postprocess(raw,use_ray_pose=False)
            if type(part) is not list or len(part)!=len(indices):
                raise ValueError('native Arc output did not retain every target frame')
            for row in part[int(prepend):]:
                if (not isinstance(row,dict) or {'track','extrinsic','track_query_idx'}-row.keys()
                        or any(not isinstance(t,torch.Tensor) for t in row.values())
                        or row['track_query_idx'].numel()!=1):
                    raise ValueError('unexpected native Arc output fields or query identity')
                size=sum(t.numel()*t.element_size() for t in row.values())
                if size>remaining:
                    raise MemoryError('complete native Arc output exceeds the host budget')
                fixed={k:t.to(device='cpu',copy=True) for k,t in row.items()}
                fixed['track_query_idx'].fill_(q)
                results.append(fixed); remaining-=size
            del row,part,raw,x,take
        if len(results)!=len(views):
            raise ValueError('incomplete native Arc targets')
        return results

    model.backbone.forward=cached
    model.forward=staged
    return 1
