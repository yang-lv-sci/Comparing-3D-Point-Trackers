"""Opt-in, one synchronous prediction on an already attached week2-v3 Track4World.

with adt_v2_scope(adapter, sample, enabled=True) as stats:
    prediction = adapter.predict(sample)  # or the round-one correlation route

Weights, evaluation mode and backend settings must stay frozen within the scope.
Nothing is installed at import/load time. No direction or frame-ID schedule is inferred.
"""
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
import inspect
from pathlib import Path


class _Rows:
    """Owned, bounded CPU snapshots. One missing row executes the ORIGINAL whole batch."""

    def __init__(self, budget):
        if type(budget) is not int or budget < 0:
            raise ValueError('expected a nonnegative host cache byte limit')
        self.budget = budget
        self.rows = {}
        self.stats = dict(built_frames=0, reused_frames=0, stored_bytes=0)

    def run(self, x, tile_widths, build):
        import torch

        if not self.budget:
            return build()
        n = len(x)
        # Hash actual normalized/resized inputs, not pointers, anchors or a guessed
        # execution order. Include the actual inner kernel batch sizes (also tails).
        layout = (x.device, x.dtype, x.shape[1:], x.stride(),
                  torch.is_autocast_enabled(x.device.type), torch.get_autocast_dtype(x.device.type))
        keys = []
        for lo in range(0, n, 4):
            host = x[lo:lo+4].detach().contiguous().view(torch.uint8).cpu().numpy()
            for i, row in enumerate(host, lo):
                widths = tuple(min(w, n - i//w*w) for w in tile_widths)
                keys.append((layout, widths, sha256(row).digest()))
        if all(key in self.rows for key in keys):
            values = []
            for j, (example, device, strides) in enumerate(self.rows[keys[0]]):
                dst = torch.empty_strided((n, *example.shape), strides, device='cpu', dtype=example.dtype)
                for i, key in enumerate(keys):
                    dst[i].copy_(self.rows[key][j][0])
                values.append(dst.to(device))  # fresh storage; downstream scaling may mutate
            self.stats['reused_frames'] += n
            return tuple(values)

        values = build()
        self.stats['built_frames'] += n
        if any(len(v) != n or not (v.is_contiguous() or
                   (v.ndim == 4 and v.is_contiguous(memory_format=torch.channels_last))) for v in values):
            raise ValueError('unexpected frame-independent result layout')
        cost = sum(v[0].numel()*v.element_size() for v in values)
        for i, key in enumerate(keys):
            if self.stats['stored_bytes'] + cost > self.budget:
                break
            if key not in self.rows:
                self.rows[key] = tuple((v[i].detach().to('cpu', copy=True), v.device, v.stride()) for v in values)
                self.stats['stored_bytes'] += cost
        return values


@contextmanager
def _override(owner, name, replacement):
    # Restore the exact instance override (or inherited descriptor), even on OOM/error.
    missing = object()
    old = vars(owner).get(name, missing)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if old is missing:
            delattr(owner, name)
        else:
            setattr(owner, name, old)


def _metric_call(metric, cache, active, mapping):
    import torch
    native = metric.forward

    @wraps(native)
    def forward(x, *args, **kwargs):
        if (args or kwargs or torch.is_grad_enabled() or not torch.is_inference_mode_enabled() or metric.training or not active()
                or x.ndim != 5 or x.shape[0] != 1 or not 4 < x.shape[1] <= 128 or not x.is_contiguous()):
            return native(x, *args, **kwargs)

        def prefix():
            # The pinned forward only attaches feats and empty aux after mono sky.
            # Defer sky until after assembly, never cache a sampled depth or scale.
            with _override(metric, '_process_mono_sky_estimation', lambda output: output):
                raw = native(x)
            if (set(raw) != {'depth', 'sky', 'feats', 'aux'} or raw.aux or
                    raw.depth.shape != raw.sky.shape or raw.depth.shape[:2] != x.shape[:2] or
                    raw.feats.shape[:2] != x.shape[:2] or raw.feats.device.type != 'cpu'):
                raise ValueError('metric v6 did not export the pinned per-frame prefix')
            return raw.depth[0], raw.sky[0], raw.feats[0]

        # v6 token preparation, each local block and snapshots: 4; staged DPT: 2.
        depth, sky, feats = cache.run(x[0], (4, 2), prefix)
        result = metric._process_mono_sky_estimation(mapping(depth=depth[None], sky=sky[None]))
        result.feats = feats[None]
        result.aux = metric._extract_auxiliary_features([], [], *x.shape[-2:])
        return result
    return forward


def _ctx_call(encoder, cache):
    import torch
    native = encoder._forward_impl

    @wraps(native)
    def forward(x):
        if encoder.training or torch.is_grad_enabled() or not torch.is_inference_mode_enabled() or not 1 <= len(x) <= 4:
            return native(x)
        return cache.run(x, (4,), lambda: (native(x),))[0]
    return forward


def _checked(fn, filename, digest, name):
    # Check the executing wrapper, not the method name copied by functools.wraps.
    code = fn.__code__
    path = Path(code.co_filename)
    if path.name != filename or code.co_name != name or sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('expected the pinned Track4World binding: ' + filename + ':' + name)


def _bindings(adapter):
    model = adapter.model
    nested = model.backbone.model
    metric, ctx = nested.da3_metric, model.ctx_encoder
    dino = metric.backbone.pretrained
    if (model.training or model.use_model != 'depthanythingv3' or not callable(adapter.track4world_formal_infer)
            or metric is nested.da3 or dino is nested.da3.backbone.pretrained or metric.cam_dec is not None
            or any(m.training or m._forward_pre_hooks or m._forward_hooks
                   for root in (metric, ctx) for m in root.modules())):
        raise ValueError('expected attached, frozen Track4World formal inference without submodule hooks')
    _checked(adapter.track4world_formal_infer, 'track4world_formal.py', 'f428c0edc9e48ae83a02889e2f59f849a9625e6e089d2376a2a2824f69e2d24f', 'run')
    _checked(metric.forward, 'da3.py', 'aa1a134ac2cdac3d5ef7630bca22eeacb47a99b3e81a97a2a62d65968b1739f5', 'forward')
    if metric.forward.__func__.__qualname__ != 'DepthAnything3Net.forward':
        raise ValueError('not the isolated metric network')
    v6 = '2c360dad3a19fdb9b34dd49860e17ec6aeb7068df40e14e17727f3ba5a2290af'
    _checked(dino.get_intermediate_layers, 'da3_metric_v6.py', v6, 'traverse')
    _checked(metric._process_depth_head, 'da3_metric_v6.py', v6, 'staged')
    _checked(ctx.forward, 'track4world_context_tiles.py', 'a50517f88260016f52c99aa40c171fd18c8f45956b153bffbdaa485e9f94ff65', 'staged')
    _checked(ctx._forward_impl, 'blocks.py', 'bcee0f8a1104db9e87bb2500c4df9ba2b20d3f0770f1348dd66ed805c285a550', '_forward_impl')
    route = inspect.getclosurevars(dino.get_intermediate_layers).nonlocals
    layers = metric.backbone.out_layers
    if (route['model'] is not dino or (route['token_views'], route['local_views'], route['expected_embed']) != (4, 4, 1024)
            or inspect.getclosurevars(metric._process_depth_head).nonlocals['active'] is not route['active']
            or inspect.getclosurevars(ctx.forward).nonlocals['frames_per_tile'] != 4
            or type(layers) not in (list, tuple) or tuple(layers) != (4, 11, 17, 23)
            or dino.cat_token is not False or (dino.alt_start, dino.rope_start, dino.qknorm_start) != (-1, -1, -1)
            or dino.rope is not None or dino.num_register_tokens != 0 or dino.embed_dim != 1024 or len(dino.blocks) != 24):
        raise ValueError('not the pinned local-only DA3 metric / tiled ConvNeXt profile')
    return metric, ctx, route['active'], metric.forward.__func__.__globals__['Dict']


@contextmanager
def adt_v2_scope(adapter, sample, *, enabled=False, diagnostic=False, metric_bytes=3*2**30, ctx_bytes=2*2**30):
    """One multi-anchor ADT camera prediction. Diagnostic mode requires kind='diagnostic'.

    Off-scope inputs yield None without installing anything. Each invocation owns
    fresh rows and a kind-labelled receipt; neither is shared between predictions.
    """
    import numpy as np
    if type(enabled) is not bool or type(diagnostic) is not bool:
        raise ValueError('explicit boolean opt-in required')
    kind = 'diagnostic' if diagnostic else 'formal'
    if (not enabled or sample.metadata.get('dataset') != 'adt' or sample.metadata.get('kind') != kind
            or sample.metadata.get('target_coordinate_frame') != 'camera' or sample.video.shape != (300,512,512,3)
            or len(np.unique(sample.queries[:,0])) < 2):
        yield None
        return
    metric, ctx, active, mapping = _bindings(adapter)
    m, c = _Rows(metric_bytes), _Rows(ctx_bytes)
    with _override(metric, 'forward', _metric_call(metric, m, active, mapping) if metric_bytes else metric.forward), \
         _override(ctx, '_forward_impl', _ctx_call(ctx, c) if ctx_bytes else ctx._forward_impl):
        yield {'kind': kind, 'metric': m.stats, 'ctx': c.stats}


def predict_adt_v2(adapter, sample, *, enabled=False, diagnostic=False, **limits):
    """Drop-in prediction API; returns the adapter's unmodified Prediction."""
    with adt_v2_scope(adapter, sample, enabled=enabled, diagnostic=diagnostic, **limits):
        return adapter.predict(sample)
