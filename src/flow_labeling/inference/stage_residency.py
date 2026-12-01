"""Bound simultaneous residency at the verified 4RC/DA3 and MoSE3 boundaries."""
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import inspect
from pathlib import Path


_ARC = 'arc/models/arc/arc.py'
_ARC_IMAGE = 'arc/dust3r/utils/image.py'
_ARC_FILES = {
    _ARC: 'd614fef62ddfa9e0e1ecce3e3f256fc9f72d41d8d5c8c7627db7143ed34284dd',
    _ARC_IMAGE: '39e62cab99cf18ab0018262b2ef9f7fbe6d7e2bbe9e6a5322e6000a7e3062bc3',
}
_MOSE3 = 'mose3/models/mose3.py'
_MOSE3_FILES = {
    _MOSE3: 'ea9b5fd7a9ba28db38db4d06b05572c0bda9c60f5099e8de2a7763b8ca1666e9',
    'mose3/models/pi3.py': '7a60afc0b130ab9e553bbe2c1bb922fa3e58a09153197f5316f2fe6124e6dd35',
}


def _bound(instance, name, source, qualified):
    method = getattr(instance, name)
    fn = getattr(method, '__func__', None)
    origin = inspect.getsourcefile(fn) if inspect.isfunction(fn) else None
    if not origin or Path(origin).resolve(strict=True) != source or fn.__qualname__ != qualified:
        raise ValueError(f'unexpected pinned method {qualified}')
    return method


def _source_root(source, files):
    root = Path(source).resolve(strict=True)
    for name, digest in files.items():
        if sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'changed pinned source {name}')
    return root


def _require_inference(frames_per_call):
    import torch
    if torch.is_grad_enabled() or type(frames_per_call) is not int or frames_per_call <= 0:
        raise ValueError('a positive frame tile size and inference without gradients are required')


def owned_dino_traversal(owner, native):
    """Only the pinned traversal can borrow its unexported scratch input slots."""
    import torch
    flag = ContextVar('week2_dino_owned_token_storage', default=False)

    @wraps(native)
    def traverse(images, n=1, export_feat_layers=(), **kwargs):
        # In the pinned loops `cat_token` makes all selected features independent.
        # Optional aux outputs instead retain x itself and must remain immutable.
        reuse = (not owner.training and not torch.is_grad_enabled() and owner.cat_token is True
                 and type(export_feat_layers) in (list, tuple) and not export_feat_layers)
        token = flag.set(reuse)
        try:
            return native(images, n, export_feat_layers, **kwargs)
        finally:
            flag.reset(token)

    return traverse, flag.get


def pack_arc_views(views, normalize, normalize_queries, *, device, frames_per_call, on_tile=None):
    """Retain one CUDA image batch. Apply the unchanged native normalization on each tile."""
    import torch
    _require_inference(frames_per_call)
    if not views:
        raise ValueError('empty 4RC input views')
    items = [v['img'] for v in views]
    first = items[0]
    if (first.ndim != 4 or first.shape[1] != 3 or not all(first.shape)
            or any(im.device.type != 'cpu' or im.shape != first.shape or im.dtype != first.dtype for im in items)):
        raise ValueError('expected matching unmodified 4RC CPU image views')
    count = len(items)
    packed = None
    for start in range(0, count, frames_per_call):
        stop = min(start + frames_per_call, count)
        raw = torch.stack(items[start:stop], dim=1).to(device)
        part = normalize(raw)
        if part.shape != raw.shape or part.dtype != raw.dtype or part.device != raw.device:
            raise ValueError('4RC normalization changed the expected tensor layout')
        if packed is None:
            packed = part.new_empty((first.shape[0], count, *first.shape[1:]))
        packed[:, start:stop].copy_(part)
        if on_tile is not None:
            on_tile(stop - start)
        del raw, part
    queries = normalize_queries(views[0].get('track_query_idx', 0), count)
    return packed, queries


def install_arc_host_views(model, source, frames_per_call):
    import torch
    root = _source_root(source, _ARC_FILES)
    native = _bound(model, '_preprocess_input', root / _ARC, 'Arc._preprocess_input')
    normalize_q = _bound(model, '_normalize_track_query_idx', root / _ARC, 'Arc._normalize_track_query_idx')
    _bound(model, 'forward', root / _ARC, 'Arc.forward')
    normalize = native.__func__.__globals__['ImgRenormalize']
    if (type(normalize).__module__ != 'torchvision.transforms.transforms'
            or type(normalize).__name__ != 'Normalize' or tuple(normalize.mean) != (-1, -1, -1)
            or tuple(normalize.std) != (2, 2, 2) or normalize.inplace):
        raise ValueError('unexpected pinned 4RC image normalization')

    @wraps(native)
    def preprocess(views):
        if model.training or torch.is_grad_enabled() or not views or views[0]['img'].device.type != 'cpu':
            return native(views)
        return pack_arc_views(views, normalize, normalize_q, device=next(model.parameters()).device,
                              frames_per_call=frames_per_call)

    model._preprocess_input = preprocess
    return 1


def assemble_mose3_tokens(hidden, register, frames_per_call, *, on_tile=None):
    """Assemble the native register prefix and ordered patches in one device buffer."""
    import torch
    _require_inference(frames_per_call)
    if (hidden.device.type != 'cpu' or hidden.ndim != 3 or not all(hidden.shape)
            or register.ndim != 4 or tuple(register.shape[:2]) != (1, 1)
            or register.shape[2] <= 0 or register.shape[3] != hidden.shape[-1]):
        raise ValueError('unexpected native MoSE3 patch/register layout')
    frames, patches, channels = hidden.shape
    registers = register.shape[2]
    dtype = torch.promote_types(register.dtype, hidden.dtype)
    output = register.new_empty((frames, registers + patches, channels), dtype=dtype)
    for start in range(0, frames, frames_per_call):
        stop = min(start + frames_per_call, frames)
        count = stop - start
        output[start:stop, :registers].copy_(register[0, 0].expand(count, -1, -1))
        # The destination is strided across frames; transfer a bounded source tile
        # explicitly rather than asking copy_ to pack an entire clip across devices.
        part = hidden[start:stop].to(device=register.device, dtype=dtype)
        output[start:stop, registers:].copy_(part)
        if on_tile is not None:
            on_tile(count)
        del part
    return output


def _pre_fork_local(block, features, positions, rows):
    """No earlier geometry state is retained before the tracking fork."""
    for start in range(0, len(features), rows):
        tile = features[start:start+rows]
        y = block(tile, xpos=positions[start:start+rows])
        if y.shape != tile.shape or y.dtype != tile.dtype or y.device != tile.device:
            raise ValueError('native geometry local tile metadata changed')
        tile.copy_(y)
        del y
    return features


def decode_mose3_from_host(model, hidden, frames, height, width, query_idx, frames_per_call, *, bounded_global=False):
    """Pinned decoder orchestration; every native global layer keeps its whole context."""
    import torch
    _require_inference(frames_per_call)
    total, patches, channels = hidden.shape
    base = model.base
    if (not 0 <= query_idx < frames or total % frames or patches != (height//base.patch_size)*(width//base.patch_size)
            or base.patch_start_idx != base.register_token.shape[2]):
        raise ValueError('unexpected native MoSE3 geometry layout')
    batches = total // frames
    fork = model.track_start_layer
    depth = len(base.decoder)
    if not 0 <= fork <= depth-2 or len(model.tracking_blocks) != depth-fork:
        raise ValueError('unexpected native MoSE3 decoder/track depth')
    geometry = assemble_mose3_tokens(hidden, base.register_token, frames_per_call)
    device = geometry.device
    condition = torch.zeros(total, dtype=torch.long, device=device)
    condition[torch.arange(batches, device=device)*frames + query_idx] = 1
    patch_pos = base.position_getter(total, height//base.patch_size, width//base.patch_size, device)
    positions = torch.cat((patch_pos.new_zeros((total,base.patch_start_idx,2)),patch_pos+1), dim=1)
    del patch_pos

    for layer in range(fork):
        if layer % 2:
            flat=geometry.reshape(batches,-1,channels); loc=positions.reshape(batches,-1,2)
            if bounded_global:
                from .context_blocks_v4 import staged_owned_global
                geometry=staged_owned_global(base.decoder[layer],flat,loc,family='mose3')
            else:
                geometry=base.decoder[layer](flat,xpos=loc)
            del flat,loc
        else:
            geometry = _pre_fork_local(base.decoder[layer],geometry.reshape(total,-1,channels),positions,frames_per_call)

    tracking = geometry.reshape(total,-1,channels)
    geometry = tracking
    geom_final, track_final = [], []
    for layer, tracker in enumerate(model.tracking_blocks, start=fork):
        lead = total if layer % 2 == 0 else batches
        p = positions.reshape(lead,-1,2)
        geometry = base.decoder[layer](geometry.reshape(lead,-1,channels),xpos=p)
        tracking = tracker(x_track=tracking.reshape(lead,-1,channels), x_geom=geometry, xpos_track=p, xpos_geom=p)
        if layer+1 in (depth-1,depth):
            geom_final.append(geometry.reshape(total,-1,channels))
            track_final.append(tracking.reshape(total,-1,channels))
    return torch.cat(geom_final,dim=-1), torch.cat(track_final,dim=-1), positions, condition


def install_mose3_host_decoder(model, source, frames_per_call, *, bounded_global=False):
    import torch
    root = _source_root(source, _MOSE3_FILES)
    native = _bound(model, '_decode', root / _MOSE3, 'MoSE3._decode')
    _bound(model, 'forward', root / _MOSE3, 'MoSE3.forward')
    if bounded_global:
        from .context_blocks_v4 import require_global_blocks
        blocks=model.base.decoder[1:model.track_start_layer:2]
        if not len(blocks): raise ValueError('pinned MoSE3 geometry has no prefork global blocks')
        require_global_blocks(blocks,root/'mose3/models/layers','mose3')

    @wraps(native)
    def decode(hidden, N, H, W, query_idx):
        if model.training or torch.is_grad_enabled() or hidden.device.type != 'cpu':
            return native(hidden, N, H, W, query_idx)
        return decode_mose3_from_host(model,hidden,N,H,W,query_idx,frames_per_call,bounded_global=bounded_global)

    model._decode = decode
    return 1
