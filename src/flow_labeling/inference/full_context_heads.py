"""Exact full-key attention over independent head groups. Not a model entrypoint."""
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import nullcontext
from dataclasses import dataclass
from math import prod
import os
import re
from threading import Event, Lock


_GIB = 2**30
_UUID = re.compile(r'(?:GPU-)?([a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})', re.IGNORECASE)
# SDPA backend switches are process-wide. A caller must use an isolated worker
# with no other simultaneous SDPA workload. Scope the switch outside all lanes.
_BACKEND_LOCK = Lock()


@dataclass(frozen=True)
class AttentionLimits:
    query_rows: int
    heads_per_group: int
    max_host_bytes: int
    max_device_kv_bytes: int
    max_math_score_bytes: int = 256 * 2**20
    min_cuda_free_bytes: int = _GIB

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in vars(self).values()):
            raise ValueError('attention limits must be positive integers')


def _gpu_uuid(value):
    if isinstance(value, bytes):
        value = value.decode('ascii', errors='replace')
    match = _UUID.fullmatch(str(value))
    return 'GPU-' + match[1].lower() if match else None


def cuda_devices_for_leases(leases, *, policy):
    """Resolve explicitly leased team-slot/UUID pairs, never slot as CUDA ordinal.

    The isolated worker must acquire the UUID locks first. The policy binds
    team slots to UUIDs; it does not name host GPU indices. This checks that
    mapping, the exact mask order, and the CUDA identities actually observed.
    """
    import torch

    pairs = tuple(leases)
    if not pairs or any(type(p) not in (tuple, list) or len(p) != 2 for p in pairs):
        raise ValueError('expected explicit team-slot/UUID lease pairs')
    slots = [p[0] for p in pairs]
    ids = [_gpu_uuid(p[1]) for p in pairs]
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if (any(type(slot) is not int or slot < 1 for slot in slots) or len(set(slots)) != len(slots)
            or None in ids or len(set(ids)) != len(ids) or not isinstance(policy, Mapping)
            or [_gpu_uuid(policy.get(slot)) for slot in slots] != ids
            or [_gpu_uuid(v) if v.startswith('GPU-') else None for v in visible] != ids):
        raise ValueError('expected distinct leased slots in the exact ordered GPU UUID mask')
    if torch.cuda.device_count() != len(ids):
        raise ValueError('visible CUDA UUID count differs from the leases')
    devices = []
    for ordinal, uuid in enumerate(ids):
        observed = getattr(torch.cuda.get_device_properties(ordinal), 'uuid', None)
        if _gpu_uuid(observed) != uuid:
            raise ValueError('observed CUDA device UUID differs from the lease')
        devices.append(torch.device('cuda', ordinal))
    return tuple(devices)


def _layout(q, streams):
    import torch

    if (not isinstance(q, torch.Tensor) or q.ndim != 4 or q.device.type != 'cpu' or not all(q.shape)
            or q.layout != torch.strided or q.dtype not in (torch.float64, torch.float32, torch.float16, torch.bfloat16)):
        raise ValueError('expected nonempty native projected host Q[B,H,L,D]')
    if not streams or any(type(kv) not in (list, tuple) or len(kv) != 2 for kv in streams):
        raise ValueError('expected one or more ordered (K,V) streams')
    if any(not isinstance(t, torch.Tensor) or t.ndim != 4 or not all(t.shape) or t.device.type != 'cpu'
           or t.layout != torch.strided or t.dtype != q.dtype or t.shape[:2] != q.shape[:2]
           for stream in streams for t in stream):
        raise ValueError('host Q/K/V must keep batch, heads and one native operand dtype')
    value_width = streams[0][1].shape[-1]
    if any(k.shape[:3] != v.shape[:3] or k.shape[-1] != q.shape[-1] or v.shape[-1] != value_width
           for k, v in streams):
        raise ValueError('inconsistent native key/value token count or head width')
    key_rows = sum(k.shape[2] for k, _ in streams)
    out_shape = (*q.shape[:3], value_width)
    host_bytes = (q.numel() + sum(t.numel() for kv in streams for t in kv) + prod(out_shape)) * q.element_size()
    return key_rows, out_shape, host_bytes


def _stage(q, streams, b, heads, keys, width, device, copy_rows):
    k_full = q.new_empty((1, heads.stop - heads.start, keys, q.shape[-1]), device=device)
    v_full = q.new_empty((1, heads.stop - heads.start, keys, width), device=device)
    offset = 0
    for k, v in streams:
        for lo in range(0, k.shape[2], copy_rows):
            hi = min(lo + copy_rows, k.shape[2])
            # A bounded contiguous transfer also avoids packing an entire
            # strided multi-head source into a device temporary.
            for src, dst in ((k, k_full), (v, v_full)):
                tile = src[b:b+1, heads, lo:hi].contiguous().to(device)
                dst[:, :, offset+lo:offset+hi].copy_(tile)
                del tile
        offset += k.shape[2]
    return k_full, v_full


def _check_cuda_backend(backend, query, keys, values):
    import torch

    cuda = torch.backends.cuda
    enabled = {'efficient': cuda.mem_efficient_sdp_enabled(), 'flash': cuda.flash_sdp_enabled(),
               'math': cuda.math_sdp_enabled(), 'cudnn': cuda.cudnn_sdp_enabled()}
    if {name for name, value in enabled.items() if value} != {backend}:
        raise RuntimeError('thread did not inherit the single selected native SDPA backend')
    params = cuda.SDPAParams(query, keys, values, None, 0.0, False, False)
    eligible = cuda.can_use_flash_attention if backend == 'flash' else cuda.can_use_efficient_attention
    if not eligible(params):
        raise RuntimeError(f'reviewed native {backend} SDPA is ineligible for the full key shape')


def require_cuda_headroom(device,lease,*,payload,reserve):
    """Keep the original protective floor and expose which allocation needs it."""
    import torch

    free,total=torch.cuda.mem_get_info(device)
    required=payload+reserve
    if free<required:
        slot,uuid=lease
        raise MemoryError(f'GPU {uuid} (team slot {slot}) lacks live full-key headroom: '
                          f'free_bytes={free} required_bytes={required} total_bytes={total} '
                          f'allocated_bytes={torch.cuda.memory_allocated(device)} '
                          f'reserved_bytes={torch.cuda.memory_reserved(device)}')


def attend_host_qkv(q, streams, *, limits, cpu_lanes=1, cuda_leases=(), cuda_policy=None, cuda_backend=None):
    """Compute every query and head on complete ordered K/V, return one host result.

    Inputs have already gone through the owner's native q/k norm, positions and
    dtype selection. This layer does not cast, approximate, shard keys for the
    softmax, or fall back to another backend. Device budgets bound tensor
    payloads, not hidden native workspace; full-shape GPU measurement is needed.
    """
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import scaled_dot_product_attention

    if torch.is_grad_enabled() or not isinstance(limits, AttentionLimits):
        raise ValueError('expected inference context and explicit attention limits')
    streams = tuple(streams)
    key_rows, shape, host_bytes = _layout(q, streams)
    if host_bytes > limits.max_host_bytes:
        raise MemoryError(f'ordered host attention tensors require {host_bytes} bytes')
    batch, head_count, query_count, value_width = shape
    bytes_per_key = (q.shape[-1] + value_width) * q.element_size()
    kv_per_head = key_rows * bytes_per_key
    group = min(head_count, limits.heads_per_group, limits.max_device_kv_bytes // kv_per_head)
    if group < 1:
        raise MemoryError('complete K/V for one head exceeds the payload budget')
    cuda_leases=tuple(cuda_leases)
    if cuda_leases:
        if (cpu_lanes != 1 or cuda_backend not in ('flash', 'efficient')
                or (cuda_backend == 'efficient' and q.dtype != torch.float32)
                or (cuda_backend == 'flash' and q.dtype not in (torch.float16, torch.bfloat16))):
            raise ValueError('expected the exact native Flash-half or efficient-FP32 backend')
        devices = cuda_devices_for_leases(cuda_leases, policy=cuda_policy)
        backend = SDPBackend.FLASH_ATTENTION if cuda_backend == 'flash' else SDPBackend.EFFICIENT_ATTENTION
    else:
        if (cuda_backend is not None or cuda_policy is not None
                or type(cpu_lanes) is not int or not 1 <= cpu_lanes <= 7):
            raise ValueError('invalid CPU lane count or unexpected CUDA backend')
        devices = (torch.device('cpu'),) * cpu_lanes
        backend = SDPBackend.MATH
        group = min(group, limits.max_math_score_bytes // (key_rows * max(4, q.element_size())))
        if group < 1:
            raise MemoryError('one complete-key score row exceeds the math budget')
    if len(devices) > head_count:
        raise ValueError('more requested execution lanes than independent attention heads')
    group = min(group, head_count // len(devices))
    jobs = [list() for _ in devices]
    for index, start in enumerate(range(0, head_count, group)):
        jobs[index % len(jobs)].append((start, min(start + group, head_count)))
    output = q.new_empty(shape, device='cpu')
    abort = Event()

    def run_lane(device, pieces):
        scope = torch.cuda.device(device) if device.type == 'cuda' else nullcontext()
        try:
            with scope, torch.inference_mode(), torch.autocast(device.type, enabled=False):
                for b in range(batch):
                    for lo, hi in pieces:
                        if abort.is_set():
                            return
                        heads = slice(lo, hi)
                        count = hi - lo
                        rows = min(limits.query_rows, query_count)
                        if device.type == 'cuda':
                            payload=count*(kv_per_head+rows*bytes_per_key)
                            require_cuda_headroom(device,cuda_leases[device.index],payload=payload,
                                                  reserve=limits.min_cuda_free_bytes)
                        else:
                            rows = min(rows, limits.max_math_score_bytes // (count * key_rows * max(4, q.element_size())))
                        keys, values = _stage(q, streams, b, heads, key_rows, value_width, device, rows)
                        for left in range(0, query_count, rows):
                            if abort.is_set():
                                return
                            right = min(left + rows, query_count)
                            query = q[b:b+1, heads, left:right].contiguous().to(device)
                            if device.type == 'cuda' and (left == 0 or right-left != rows):
                                _check_cuda_backend(cuda_backend, query, keys, values)
                            tile = scaled_dot_product_attention(query, keys, values, dropout_p=0.0, is_causal=False)
                            if (tile.shape != (1, count, right-left, value_width) or tile.dtype != q.dtype
                                    or tile.device != device):
                                raise ValueError('native SDPA changed output layout or dtype')
                            output[b:b+1, heads, left:right].copy_(tile)
                            del query, tile
                        del keys, values
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
        except BaseException:
            abort.set()
            raise

    with _BACKEND_LOCK, sdpa_kernel(backend), ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures = [pool.submit(run_lane, dev, instructions) for dev, instructions in zip(devices, jobs)]
        for done in as_completed(futures):
            done.result()
    return output
