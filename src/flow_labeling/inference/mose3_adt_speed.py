"""Opt-in single-clip sharing for the Week2 v3 MoSE3 ADT route.

Call predict_mose3_adt(..., enabled=True) for prefix-only, or explicitly call
predict_mose3_adt_round2 for static motion reuse. Both belong *after*
verify_real_input and attach_formal_model, inside the normal metered call.
Not a replacement for MoSE3.forward: only the formal adapter's three reads
are supported. Never install a cache on the model or change its forward.
"""
from contextlib import contextmanager, nullcontext
from copy import copy
from hashlib import sha256
from pathlib import Path


# These are the installed wrappers (functools.wraps exposes upstream names,
# so check the executing code, not inspect.unwrap). The original formal attach
# independently checks the upstream source, memory stages, lease and backend.
_PINS = {
    'mose3_host_input.py': '82346410d1ce09bfac22f7f00f0d2b16c729409f434d876cbcefdd276f704788',
    'week2_long_context.py': 'f0ce1969f928f542bcec8eca0addd50ea356dd2cda5c78bb7e68724a6822e46c',
    'mose3_host_heads.py': '189e20b803c80742673949e44b66a8376aac762d03f4ad4223af755593f94178',
    'mose3_host_decode.py': '4cbb497583f3e9ff43c215e85b460410ca826223d7a7e1b4b1d955c7b2b94dfc',
    'mose3.py': '251b9d50c7bbda729dafcf5cd3bfbddb729df8a729c4396677d4b26c615192e6',  # adapter
}


def _require_stages(adapter, frames):
    net = adapter.model
    checked = set()
    for fn, filename, name in (
        (adapter.predict, 'mose3.py', 'predict'),
        (net.forward, 'mose3_host_input.py', 'forward'),
        (net._decode, 'week2_long_context.py', 'staged_decode'),
        (net._geometry_heads, 'mose3_host_heads.py', 'staged_geometry'),
        (net._tracking_head, 'mose3_host_heads.py', 'staged_tracking'),
        (frames, 'mose3_host_decode.py', '_frames'),
    ):
        code = getattr(fn, '__code__', None)
        if code is None or code.co_name != name:
            raise ValueError(f'expected formal MoSE3 stage {filename}:{name}')
        path = Path(code.co_filename).resolve(strict=True)
        if path.name != filename or (path not in checked and sha256(path.read_bytes()).hexdigest() != _PINS[filename]):
            raise ValueError(f'changed formal MoSE3 stage {filename}:{name}')
        checked.add(path)


def _prefix(net, imgs, anchor, device, frames):
    # Same tiles, normalization, encoder call, placement and host allocation
    # bound as mose3_host_input.py:31-42 / week2_long_context.py:99.
    _, n, _, h, w = imgs.shape
    base = net.base

    def encode(lo, hi):
        tile = imgs[0, lo:hi].to(device)
        tile = (tile - base.image_mean) / base.image_std
        part = base.encoder(tile, is_training=True)
        return (part['x_norm_patchtokens'] if isinstance(part, dict) else part,)

    hidden, = frames(n, 4, encode, 12 * 2**30)
    geom, track, pos, condition = net._decode(hidden, n, h, w, anchor)
    del hidden
    poses, points, conf, rays = net._geometry_heads(geom, pos, n, h, w)
    # point map is not an ADT prediction; never retain the geometry feature,
    # patch tokens, dense outputs from other anchors, or unused rigidity head.
    return (track, pos, poses, rays, conf), condition


def _predict_one_clip(adapter, sample, *, device, frames, counts=None, head_factory=None, measure=None, camera=None):
    import torch

    net = adapter.model
    prepared = source = motion = None

    def predict_anchor(imgs, query_frame_idx):
        nonlocal prepared, source, motion
        if (not torch.is_inference_mode_enabled() or imgs.device.type != 'cpu' or imgs.dtype != torch.float32
                or imgs.ndim != 5 or imgs.shape[0] != 1 or imgs.shape[2] != 3):
            raise ValueError('expected formal single-video host RGB in inference mode')
        _, n, _, h, w = imgs.shape
        if type(query_frame_idx) is not int or not 0 <= query_frame_idx < n:
            raise ValueError('anchor outside original video')
        if prepared is None:
            with measure('prefix', query_frame_idx) if measure else nullcontext():
                prepared, condition = _prefix(net, imgs, query_frame_idx, device, frames)
            if head_factory is not None:
                track, pos, poses, rays, conf = prepared
                motion = head_factory(net, track, pos, rays, conf, device, frames, measure)
                if camera is not None:
                    from .mose3_camera_archive import geometry_payload
                    camera.update(geometry_payload(motion.track_focal, poses, sample.frame_ids, (h, w), sample.video.shape[1:3]))
                prepared = poses  # do not retain unprojected features or focal inputs across anchors
                del track, pos, rays, conf
            source = imgs
            if counts is not None:
                counts['prefix_builds'] += 1
        else:
            if imgs is not source:
                raise ValueError('MoSE3 prefix reuse is scoped to exactly one input tensor')
            # decode_host_sequences:74, B=1. No geometry/tracking block in the
            # fork consumes this vector; the temporal head below DOES consume it.
            condition = torch.zeros(n, dtype=torch.long, device='cpu')
            condition[query_frame_idx] = 1
            if counts is not None:
                counts['prefix_hits'] += 1
        if motion is None:
            track, pos, poses, rays, conf = prepared
            xyz, logits, _, _focal = net._tracking_head(track, pos, n, h, w, condition, rays, conf)
        else:
            poses = prepared
            xyz, logits = motion(condition, query_frame_idx)
        if counts is not None:
            counts['tracking_head_calls'] += 1
        return {'tracks_local': xyz, 'visibility_logits': logits, 'camera_poses': poses}

    # Keep all original grouping, output scatter, dtype conversion, padded
    # bilinear sampling and visibility threshold code. No instance patch to undo.
    local = copy(adapter)
    local.model = predict_anchor
    local.capture_camera = False  # Static motion already collected the native focal and poses.
    return local.predict(sample)


def _checked_frames(adapter, sample, kind):
    import torch
    from flow_labeling.inference.adapters.mose3 import MoSE3Adapter

    if (type(adapter) is not MoSE3Adapter or getattr(adapter, 'long_context_host_rgb', False) is not True
            or sample.metadata.get('dataset') != 'adt' or sample.metadata.get('kind') != kind
            or sample.metadata.get('target_coordinate_frame') != 'camera'
            or torch.device(adapter.context.device) != torch.device('cuda:0')
            or any(module.training for module in adapter.model.modules())):
        raise ValueError('expected verified formal MoSE3 ADT camera prediction after long-context attach')
    from flow_labeling.inference.mose3_host_decode import _frames
    _require_stages(adapter, _frames)
    return _frames


def predict_mose3_adt(adapter, sample, *, enabled=False):
    """Run only on explicit opt-in; fail closed on a different model/route."""
    if type(enabled) is not bool:
        raise ValueError('enabled must be a boolean')
    if not enabled:
        return adapter.predict(sample)
    frames = _checked_frames(adapter, sample, 'formal')
    return _predict_one_clip(adapter, sample, device=adapter.context.device, frames=frames)


def _static_motion(net, track, pos, rays, conf, device, frames, measure, *, global_attention):
    """Specialize pinned staged_tracking/temporal_head_from_host for B=1 ADT.

    Persist projected features and one read-only first-local host state, positions
    and two fitted scalars. Never reuse outputs downstream of global attention.
    """
    import torch
    from flow_labeling.inference.mose3_host_decode import _complete_state
    from mose3.utils.geometry import fit_focal_from_bearings

    decoder = net.track_decoder
    n, tokens, _ = track.shape
    b, t, h, w, channels = rays.shape
    if ((b, t, channels) != (1, n, 2) or conf.shape != (1, n, h, w, 1)
            or pos.shape != (n, tokens, 2) or pos.dtype != torch.long
            or track.device.type != 'cpu' or not len(decoder.blocks) or len(decoder.blocks) % 2):
        raise ValueError('expected the pinned single-clip temporal head layout')

    def tiles(fn):
        # Both temporal state and dense outputs: exact formal tile and host cap.
        return frames(n, 2, fn, 48 * 2**30)

    with measure('static_projection', None):
        projected, = tiles(lambda l, r: (decoder.projects(track[l:r].to(device)),))
    with measure('clip_focal', None), torch.autocast(torch.device(device).type, enabled=False):
        focal = fit_focal_from_bearings(rays.to(device), conf.to(device))
        if focal.shape != (1, 2):
            raise ValueError('unexpected MoSE3 full-clip focal layout')
    global_pos = pos.reshape(1, n * tokens, 2)
    # Retained CPU states replace (rather than add to) these round-one buffers.
    released_bytes = track.nbytes + rays.nbytes + conf.nbytes
    first_anchor = first_local = None

    def motion(condition, anchor):
        nonlocal first_anchor, first_local
        # Original block order, device transfers, token ordering and tile sizes.
        # Only the FIRST local layer reads projected; it never modifies its input.
        hidden = projected
        global_condition = condition.reshape(1, n, 1).expand(1, n, tokens).reshape(1, n*tokens)
        for i, block in enumerate(decoder.blocks):
            if i % 2 == 0:
                def local(l, r):
                    # On layer 0, the input and position of each ORIGINAL tile
                    # are fixed. Only the tiles containing the old/new one-hot
                    # can differ. Preserve native tile batch shape even there.
                    if (i == 0 and first_local is not None and
                            (anchor == first_anchor or not (l <= first_anchor < r or l <= anchor < r))):
                        return (first_local[l:r],)
                    return (block(hidden[l:r].to(device), xpos=pos[l:r].to(device),
                                  condition_idx=condition[l:r].to(device)),)

                with measure(f'local_{i}', anchor):
                    hidden, = tiles(local)
                    if i == 0 and first_local is None:
                        if projected.nbytes + hidden.nbytes > released_bytes:
                            raise MemoryError('static motion cache exceeds released round-one host state')
                        first_anchor, first_local = anchor, hidden
            else:
                with measure(f'global_{i}', anchor):
                    old = hidden.view(1, n*tokens, -1)
                    hidden = _complete_state(global_attention(block, old, global_pos, global_condition), old).view_as(hidden)
                    del old
        with measure('linear_out', anchor):
            decoded, = tiles(lambda l, r: (decoder.linear_out(hidden[l:r].to(device)),))
        del hidden

        def dense(l, r):
            # MoSE3._tracking_head:175-190. Same float casts, dense heads,
            # operation order and padded grid. pix_norm stays tile-local: the
            # pinned adapter never reads the third result of staged_tracking.
            with torch.amp.autocast(device_type='cuda', enabled=False):
                features = [decoded[l:r].to(device).float()[:, net.base.patch_start_idx:]]
                out = net.track_head(features, (h, w)).reshape(1, r-l, h, w, -1)
                pix, z_raw = out.split([2, 1], dim=-1)
                half_diag = 0.5 * (h ** 2 + w ** 2) ** 0.5
                z = torch.sinh(z_raw.clamp(-7.0, 7.0))
                xyz = torch.cat([pix * half_diag / focal.view(1, 1, 1, 1, 2) * z, z], dim=-1)
                vis = net.vis_head(features, (h, w)).reshape(1, r-l, h, w)
                return xyz[0], vis[0]

        with measure('dense', anchor):
            xyz, vis = tiles(dense)
        return xyz[None], vis[None]

    motion.track_focal = focal
    return motion


def _meter(device, emit):
    """Owner wall clock including transfers; leased global lanes join before returning."""
    import torch
    from time import perf_counter

    if emit is None:
        return lambda stage, anchor: nullcontext()
    if not callable(emit):
        raise TypeError('profile must be a record callback')

    @contextmanager
    def segment(stage, anchor):
        if torch.device(device).type == 'cuda':
            torch.cuda.synchronize(device)
        start = perf_counter()
        yield
        if torch.device(device).type == 'cuda':
            torch.cuda.synchronize(device)
        emit(dict(stage=stage, anchor=anchor, seconds=perf_counter()-start))
    return segment


def predict_mose3_adt_round2(adapter, sample, *, profile=None, export_camera=False):
    """Explicit candidate-only call in the verified, leased worker. No model mutation.

    Pass profile=rows.append (or a streaming JSONL callback) for synchronized
    segment wall seconds. `total` includes adapter setup, sample/scatter, checks
    and profiling overhead; it is inclusive, not another additive segment.
    The verified formal sample may contain ALL anchors. For diagnostic subsets
    first verify the original input, keep all 300 frames and select original IDs.
    """
    from functools import partial
    from inspect import getclosurevars

    kind = sample.metadata.get('kind')
    if kind not in ('formal', 'diagnostic') or (kind == 'diagnostic' and len(sample.video) != 300):
        raise ValueError('expected original formal clip or full-length ADT diagnostic')
    frames = _checked_frames(adapter, sample, kind)
    # Reuse the actual attached leased/BF16 backend, not an equivalent-looking
    # default SDPA. _require_stages pins the executing staged_decode closure.
    attention = getclosurevars(adapter.model._decode).nonlocals['self_attention']
    device = adapter.context.device
    measure = _meter(device, profile)
    camera = {} if export_camera else None
    with measure('total', None):
        pred = _predict_one_clip(adapter, sample, device=device, frames=frames, measure=measure, camera=camera,
                                 head_factory=partial(_static_motion, global_attention=attention))
    if camera is not None:
        if not camera:
            raise ValueError('MoSE3 native camera output missing')
        pred.metadata['mose3_native_camera'] = camera
    return pred
