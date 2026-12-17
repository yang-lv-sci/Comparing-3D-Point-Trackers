"""Opt-in reuse of the Week2 v3 4RC full-context taps, never of anchor heads.

Integration in a NEW formal bundle only: in week2_long_context._install_arc,
just after bind_arc4_level_builder and before install_arc4_host_route captures
`build`, under an explicit approved option:

    from .arc4_adt_speed import bind_arc4_adt_reuse
    build = bind_arc4_adt_reuse(adapter, build)

The default dispatcher, native host installer, leases, budgets, input checks,
head replay, output conversion and Prediction contract are unchanged. Use the
new bundle/option identity in receipts; do not reuse old cost measurements.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
from pathlib import Path


_HOST_SHA = '37ddb3be3d93d5fc649fbaa3eff15b7ee93b6026b14f6bcfe33b5d83e1ace06a'


def _require_function(fn, qualname, digest):
    # Use the code origin, not @wraps metadata on the installed host route.
    code = getattr(fn, '__code__', None)
    if (getattr(code, 'co_qualname', None) != qualname
            or sha256(Path(code.co_filename).read_bytes()).hexdigest() != digest):
        raise ValueError(f'4RC ADT reuse requires the reviewed {qualname}')


def bind_arc4_adt_reuse(adapter, build_levels):
    """Bind once on a loaded, isolated 4RC adapter; return its host-route builder.

    A successful hit extends the lifetime of one CPU feature journal, NOT a
    second copy of it. One packed CPU RGB tensor is retained for exact content
    checks (at most the original max_rgb_bytes). There is no global video key,
    disk state, GPU feature cache, or reuse between predict() calls.
    """
    return _bind(adapter, build_levels, diagnostic_sample=None, stats=None)


def _eligible(sample, kind):
    import numpy as np
    return (sample.metadata.get('kind') == kind and sample.metadata.get('dataset') == 'adt'
            and sample.metadata.get('target_coordinate_frame') == 'camera'
            and np.any(sample.queries[:, 0] != sample.queries[0, 0]))


def _bind(adapter, build_levels, *, diagnostic_sample, stats):
    import torch
    from flow_labeling.inference.arc4_host_route import install_arc4_host_route

    predict = adapter.predict
    if (getattr(predict, '__self__', None) is not adapter or adapter.model.training
            or adapter.memory_modules.get('staged_rgb_input') != 1):
        raise ValueError('expected the loaded, eval-mode 4RC host-view adapter')
    _require_function(predict.__func__, 'ArcAdapter.predict',
                      '6c6ccd12ed909b983f547c25903a452f53a22f8e3f07edf74210fe92da48c87e')
    _require_function(build_levels, 'bind_arc4_level_builder.<locals>.build',
                      '022e751e0ee2232cdabfcc8f068edda6279dc75a2c4d15496b2f2daa1ee302a8')
    # This consumer only gives heads index_select copies, never journal views.
    _require_function(install_arc4_host_route, 'install_arc4_host_route', _HOST_SHA)
    active = ContextVar('arc4_adt_predict', default=None)
    owner = next(adapter.model.parameters()).device

    def build(images):
        slot = active.get()
        if slot is None:
            return build_levels(images)
        if (not torch.is_inference_mode_enabled() or adapter.model.training
                or adapter.model.backbone.pretrained.training or torch.is_autocast_enabled(owner.type)
                or images.dtype != torch.float32 or images.device.type != 'cpu'):
            raise ValueError('unexpected 4RC ADT backbone inference scope')
        if not slot:
            # Original build enforces its full shape, dtype and memory guards.
            slot.extend((images, build_levels(images)))
            if stats is not None:
                stats['builds'] += 1
        elif not torch.equal(slot[0].view(torch.int32), images.view(torch.int32)):
            # Packed pixels come from uint8 -> finite FP32 with the same norm
            # and pad. Never identify a video by dimensions, name or data_ptr.
            raise ValueError('normalized full-video RGB changed within one ADT prediction')
        elif stats is not None:
            stats['hits'] += 1
        return slot[1]

    @wraps(predict)
    def scoped_predict(sample):
        if diagnostic_sample is not None and sample is not diagnostic_sample:
            raise ValueError('4RC diagnostic scope is restricted to the given sample')
        use = _eligible(sample, 'diagnostic' if diagnostic_sample is not None else 'formal')
        slot = [] if use else None
        marker = active.set(slot)
        try:
            return predict(sample)
        finally:
            if slot is not None:
                slot.clear()
            active.reset(marker)

    adapter.predict = scoped_predict
    return build


@contextmanager
def formal_scope(adapter, sample):
    """Same post-attach mechanism as the A/B; only on verified full ADT input."""
    if not _eligible(sample,'formal'):
        raise ValueError('expected formal ADT/camera input with multiple anchors')
    with _attached_scope(adapter,sample,formal=True) as stats:
        yield stats


@contextmanager
def diagnostic_scope(adapter, sample):
    with _attached_scope(adapter,sample,formal=False) as stats:
        yield stats


@contextmanager
def _attached_scope(adapter, sample, *, formal):
    """Temporarily opt in AFTER attach_formal_model in an isolated idle worker.

    Accepts only this diagnostic ADT/camera sample with multiple query times.
    Yields {'builds': ..., 'hits': ...}; no inference or device discovery here.
    Does not rebind heads/leases, reinstall the native route, edit the original
    closure cell, or retain the journal after predict. No concurrent calls or
    nested installations on this adapter are supported.
    """
    from types import CellType, FunctionType

    if not _eligible(sample, 'formal' if formal else 'diagnostic'):
        raise ValueError(f"expected {'formal' if formal else 'diagnostic'} ADT/camera input with multiple anchors")
    model = adapter.model
    staged = vars(model).get('forward')
    _require_function(staged, 'install_arc4_host_route.<locals>.staged', _HOST_SHA)
    cells = dict(zip(staged.__code__.co_freevars, staged.__closure__))
    if cells['model'].cell_contents is not model:
        raise ValueError('unexpected 4RC host route owner')
    # v3 captures the builder by value. Copy *only* the installed function,
    # leaving its real cached-backbone ContextVar and all other cells intact.
    stats = {'builds': 0, 'hits': 0}
    missing = object()
    prior = vars(adapter).get('predict', missing)
    build = _bind(adapter, cells['build_levels'].cell_contents, diagnostic_sample=None if formal else sample, stats=stats)
    try:
        cells['build_levels'] = CellType(build)
        replacement = FunctionType(staged.__code__, staged.__globals__, staged.__name__, staged.__defaults__,
                                   tuple(cells[name] for name in staged.__code__.co_freevars))
        replacement.__kwdefaults__ = staged.__kwdefaults__
        model.forward = wraps(staged)(replacement)
        yield stats
    finally:
        model.forward = staged
        if prior is missing:
            del adapter.predict
        else:
            adapter.predict = prior
