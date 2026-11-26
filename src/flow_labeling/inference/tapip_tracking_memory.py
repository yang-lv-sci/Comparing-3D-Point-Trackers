"""Opt-in managed-memory tracking and frame-local unprojection for long clips."""
from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path
import re

LONG_PIXELS = 250_000_000


def managed_library(options):
    """Require a digest for a caller-provided CUDA allocator; no fixed host paths."""
    library = options.get('managed_allocator_library')
    digest = options.get('managed_allocator_sha256')
    if not library and not digest:
        return None
    if not library or not isinstance(digest, str) or re.fullmatch(r'[a-fA-F0-9]{64}', digest) is None:
        raise ValueError('managed allocator requires a library path and its SHA-256')
    path = Path(library).expanduser().resolve(strict=True)
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest.lower():
        raise ValueError('managed allocator SHA-256 mismatch')
    return path


@contextmanager
def tracking_inference(inference, shape, options):
    t, h, w, channels = shape
    if not options.get('managed_allocator_library') and not options.get('managed_allocator_sha256'):
        yield inference
        return
    if channels != 3:
        raise ValueError('managed tracking expects RGB video (T,H,W,3)')
    if t*h*w < LONG_PIXELS:
        yield inference
        return

    import torch
    from models import point_tracker_3d as tracker

    lib = managed_library(options)
    if torch.cuda.device_count() != 1 or torch.is_grad_enabled():
        raise ValueError('managed tracking requires one visible CUDA device in inference mode')
    # Only this model worker changes allocator settings, after geometry exits.
    torch.cuda.memory._set_allocator_settings('expandable_segments:False')
    allocator = torch.cuda.memory.CUDAPluggableAllocator(str(lib), 'week1_alloc', 'week1_free')
    pool = torch.cuda.MemPool(allocator.allocator())
    native = tracker.batch_unproject
    cache = [None, None]

    def bounded(depth, K, poses, channel_last=False):
        if depth.ndim != 4 or depth.shape[1] < 16 or channel_last:
            return native(depth, K, poses, channel_last)
        args = depth, K, poses
        if cache[0] is not None and all(a is b for a, b in zip(cache[0], args)):
            return cache[1]
        cache[:] = [None, None]
        result = depth.new_empty((*depth.shape[:2], 3, *depth.shape[2:]))
        for start in range(0, depth.shape[1], 8):
            sl = slice(start, start + 8)
            result[:, sl].copy_(native(depth[:, sl], K[:, sl], poses[:, sl]))
        cache[:] = [args, result]
        return result

    origin = inspect.unwrap(inference)
    namespace = dict(origin.__globals__)
    original_call = namespace['_inference_with_grid']

    def call_and_clear(*args, **kwargs):
        try:
            return original_call(*args, **kwargs)
        finally:
            cache[:] = [None, None]

    namespace['_inference_with_grid'] = call_and_clear
    source = inspect.getsource(origin)
    hook = '    iqr = q75 - q25\n'
    if source.count(hook) != 1:
        raise ValueError('unexpected pinned TAPIP3D inference source')
    exec(compile(source.replace(hook, '    del _depths\n' + hook, 1),
                 '<pinned bounded TAPIP3D inference>', 'exec'), namespace)
    tracker.batch_unproject = bounded
    try:
        print(f'TAPIP3D long tracking: managed pool and cached unprojection for {t} x {h} x {w}', flush=True)
        with torch.cuda.use_mem_pool(pool):
            yield namespace['inference']
    finally:
        tracker.batch_unproject = native
        cache[:] = [None, None]
