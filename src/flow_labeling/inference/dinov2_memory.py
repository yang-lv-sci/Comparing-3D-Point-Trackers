"""Bound independent DINOv2 image/view work while retaining every token and global block."""
from functools import wraps
from hashlib import sha256
import inspect
from math import prod
from pathlib import Path


_MOSE3_VIT = 'mose3/models/dinov2/models/vision_transformer.py'
_MOSE3_FILES = {
    'mose3/models/mose3.py': 'ea9b5fd7a9ba28db38db4d06b05572c0bda9c60f5099e8de2a7763b8ca1666e9',
    'mose3/models/pi3.py': '7a60afc0b130ab9e553bbe2c1bb922fa3e58a09153197f5316f2fe6124e6dd35',
    _MOSE3_VIT: '2c8400d2171d10ed357800fe5e058e5f0f8c63f672d331af99bfa983c0f47d93',
    'mose3/models/dinov2/layers/block.py': '13a024d6b45dd0c63300f0ef0b5135d8551dc563436c4d70fc4ec7c44980023b',
    'mose3/models/layers/attention.py': '5794a2052048e305f80d90ecc29b9114cba110986fc83b6bd34f0c248956b914',
}
_MULTIVIEW = {
    '4rc': ('arc/models/arc/dinov2','f291eda14e30dc7b50983c0a462ac83045551a842f23280d9e9e496431205969'),
    'track4world': ('track4world/nets/external/depth_anything_3/model/dinov2',
                    '1d8e23c96e38ad5ad3a1e1d59fb6731bb1fa2d3831a7fd6f57be891656e37cf8'),
}
_MULTIVIEW_LAYERS = {
    'layers/block.py': '88924cf5cd9fb18b17a8329e4c9910528205c302d8be40be29ad74e97ae7a3b8',
    'layers/attention.py': 'd9db2bd66c612df689ec19aa2b60138c4185e38c8cfaaef48fc17f39a5b17c81',
}
_ARC_FIRST_REFERENCE = {
    'arc/models/arc/reference_view_selector.py': '5e1238298a0053e76eab1f2cfd207ae8b0f30fb441c24c915320efed349301e3',
    'arc/models/arc/arc.py': 'd614fef62ddfa9e0e1ecce3e3f256fc9f72d41d8d5c8c7627db7143ed34284dd',
}


def _positive_tile(tile):
    if type(tile) is not int or tile <= 0:
        raise ValueError('tile size must be a positive integer')


def _collect_patchtokens(tiles, frames, on_tile, output_device, max_output_bytes):
    output=None; start=0; source_device=None
    for count,native_result in tiles:
        if not isinstance(native_result,dict) or 'x_norm_patchtokens' not in native_result:
            raise ValueError('unexpected pinned MoSE3 encoder result')
        part=native_result['x_norm_patchtokens'];del native_result
        if part.ndim!=3 or len(part)!=count or start+count>frames:
            raise ValueError('image encoder changed its frame dimension')
        if output is None:
            source_device=part.device
            shape=(frames,*part.shape[1:])
            if max_output_bytes is not None and prod(shape)*part.element_size()>max_output_bytes:
                raise MemoryError('full MoSE3 patch storage exceeds its host output budget')
            output=part.new_empty(shape,device=output_device)
        if part.shape[1:]!=output.shape[1:] or part.dtype!=output.dtype or part.device!=source_device:
            raise ValueError('frame tile metadata differs')
        output[start:start+count].copy_(part);start+=count
        if on_tile is not None:on_tile(count)
        del part
    if start!=frames or output is None:
        raise ValueError('incomplete image encoder frame coverage')
    return output


def framewise_patchtokens(native,images,frames_per_call,*,on_tile=None,output_device=None,max_output_bytes=None):
    """MoSE3 eval consumes only x_norm_patchtokens from the independent image encoder."""
    _positive_tile(frames_per_call)
    if output_device is not None and (output_device!='cpu' or type(max_output_bytes) is not int or max_output_bytes<=0):
        raise ValueError('explicit bounded CPU patch backing required')
    if images.ndim!=4 or (len(images)<=frames_per_call and output_device is None):
        return native(images,is_training=True)
    tiles=(images[i:i+frames_per_call] for i in range(0,len(images),frames_per_call))
    return {'x_norm_patchtokens':_collect_patchtokens(((len(t),native(t,is_training=True)) for t in tiles),
                                                     len(images),on_tile,output_device,max_output_bytes)}


def _tiling_views(native, values, frames_per_call, *, pos=None, on_tile=None, output=None):
    B,S=values.shape[:2]
    for b in range(B):
        for start in range(0,S,frames_per_call):
            stop=min(start+frames_per_call,S)
            current=values[b:b+1,start:stop]
            positions=None if pos is None else pos[b:b+1,start:stop]
            part=native(current,positions)
            if part.ndim!=4 or tuple(part.shape[:2])!=(1,stop-start):
                raise ValueError('native DINO view shape changed during tiling')
            if output is None:
                output=part.new_empty((B,S,*part.shape[2:]))
            if part.shape[2:]!=output.shape[2:] or part.dtype!=output.dtype or part.device!=output.device:
                raise ValueError('view tile metadata differs')
            output[b:b+1,start:stop].copy_(part)
            if on_tile is not None:on_tile(stop-start)
            del part
    return output


def tiled_view_tokens(native, images, frames_per_call, *, on_tile=None):
    """Prepare all original views with their native class, position and register tokens."""
    _positive_tile(frames_per_call)
    if images.ndim!=5 or not all(images.shape[:2]) or images.shape[0]*images.shape[1]<=frames_per_call:
        return native(images)
    return _tiling_views(lambda x,_:native(x),images,frames_per_call,on_tile=on_tile)


def tiled_local_view_block(native, x, block, attn_type, pos, attn_mask, frames_per_call, *, on_tile=None, reuse_input=False):
    """Tile the native local batch, never the time/space tokens of global attention."""
    _positive_tile(frames_per_call)
    if (attn_type!='local' or attn_mask is not None or x.ndim!=4 or not all(x.shape[:2])
            or x.shape[0]*x.shape[1]<=frames_per_call or (pos is not None and tuple(pos.shape[:2])!=tuple(x.shape[:2]))):
        return native(x,block,attn_type,pos=pos,attn_mask=attn_mask)
    if reuse_input:
        import torch
        if torch.is_grad_enabled():
            raise ValueError('local scratch reuse requires inference without gradients')
    # Callers must prove ownership. A view cut from the start of the exact
    # reserved 4RC backing also has disjoint view spans, with one slot of slack.
    output=None
    if reuse_input and x.layout==torch.strided and all(x.shape):
        _,s,n,c=x.shape
        stride=(n+1)*c
        if x.is_contiguous() or (x.storage_offset()==0 and x.stride()==(s*stride,stride,c,1)):
            output=x
    return _tiling_views(lambda tile,position:native(tile,block,'local',pos=position,attn_mask=None),
                         x,frames_per_call,pos=pos,on_tile=on_tile,output=output)


def _require_files(root, files):
    for relative,expected in files.items():
        if sha256((root/relative).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'pinned DINO source differs: {relative}')


def _bound_method(module,name,path):
    native=getattr(module,name)
    fn=getattr(native,'__func__',None)
    origin=inspect.getsourcefile(fn) if inspect.isfunction(fn) else None
    if (not origin or Path(origin).resolve(strict=True)!=path
            or fn.__qualname__!='DinoVisionTransformer.'+name):
        raise ValueError(f'unexpected pinned DINO method: {name}')
    return native


def install_mose3_frame_encoder(model, source, frames_per_call, *, host_bytes=None):
    import torch
    _positive_tile(frames_per_call)
    root=Path(source).resolve(strict=True);_require_files(root,_MOSE3_FILES)
    encoder=model.base.encoder
    native=_bound_method(encoder,'forward',root/_MOSE3_VIT)
    @wraps(native)
    def forward(*args,**kw):
        # Only the verified MoSE3 consumer requests this dict and takes patchtokens.
        if encoder.training or torch.is_grad_enabled() or len(args)!=1 or kw!={'is_training':True}:
            return native(*args,**kw)
        if host_bytes is not None:
            return framewise_patchtokens(native,args[0],frames_per_call,output_device='cpu',max_output_bytes=host_bytes)
        return framewise_patchtokens(native,args[0],frames_per_call)
    encoder.forward=forward
    return 1


def install_multiview_dino(model, source, name, token_views, local_views):
    import torch
    _positive_tile(token_views);_positive_tile(local_views)
    rel,digest=_MULTIVIEW[name]; root=Path(source).resolve(strict=True)
    path=root/rel/'vision_transformer.py'
    _require_files(root,{rel+'/vision_transformer.py':digest,
                         **{rel+'/'+p:sha for p,sha in _MULTIVIEW_LAYERS.items()}})
    module_path=rel.replace('/','.')+'.vision_transformer'
    def bind(module,prepare,process):
        @wraps(prepare)
        def tokens(x,masks=None,cls_token=None,**kw):
            if (module.training or torch.is_grad_enabled() or kw or masks is not None or cls_token is not None
                    or tuple(module.cls_token.shape[:2])!=(1,1)):
                return prepare(x,masks=masks,cls_token=cls_token,**kw)
            return tiled_view_tokens(prepare,x,token_views)
        @wraps(process)
        def attention(x,block,attn_type='global',pos=None,attn_mask=None):
            if module.training or block.training or torch.is_grad_enabled():
                return process(x,block,attn_type,pos=pos,attn_mask=attn_mask)
            if attn_type!='local':
                return process(x,block,attn_type,pos=pos,attn_mask=attn_mask)
            return tiled_local_view_block(process,x,block,attn_type,pos,attn_mask,local_views)
        module.prepare_tokens_with_masks=tokens
        module.process_attention=attention
    selected=[]
    for module in model.modules():
        if (type(module).__module__,type(module).__name__)!=(module_path,'DinoVisionTransformer'):
            continue
        selected.append((module,_bound_method(module,'prepare_tokens_with_masks',path),_bound_method(module,'process_attention',path)))
    if not selected:raise ValueError('no pinned multiview DINO found')
    for args in selected:bind(*args)
    return len(selected)
