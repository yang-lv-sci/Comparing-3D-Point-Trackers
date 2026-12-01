"""Source-guarded native MoSE3 joint block with host-staged full K/V streams."""
from hashlib import sha256
import inspect
from pathlib import Path
from .native_context_block import apply_mose3_rotary, check_mose3_positions


_BLOCK = 'mose3/models/layers/block.py'
_ATTENTION = 'mose3/models/layers/attention.py'
_POSITION = 'mose3/models/layers/pos_embed.py'
_SOURCE_SHA = {
    _BLOCK: 'afe464160d7588ccfec986aa5fd6cd68d6c9cda979a100f204c60481ea6c4955',
    _ATTENTION: '5794a2052048e305f80d90ecc29b9114cba110986fc83b6bd34f0c248956b914',
    _POSITION: 'e74937753b88864e13c11014c4a776b1da2e52b037c2c53e8f76dee92602c5fa',
}


def require_tracking_blocks(blocks, source):
    """Check native bound class paths before a caller can opt into staging."""
    root = Path(source).resolve(strict=True)
    for name, digest in _SOURCE_SHA.items():
        file = root / name
        if not file.is_file() or file.resolve() != file or sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f'changed pinned MoSE3 joint source {name}')
    count = 0
    for block in blocks:
        bound = [(block,'TrackingBlockRope.forward',root/_BLOCK),
                 (block.attn,'FlashAttentionRopeTracking.forward',root/_ATTENTION)]
        if block.attn.rope is not None:
            bound.extend((block.attn.rope,f'RoPE2D.{name}',root/_POSITION)
                         for name in ('forward','get_cos_sin','apply_rope1d'))
        for obj, qualified, path in bound:
            method = getattr(obj,qualified.rsplit('.',1)[1],None)
            fn = getattr(method, '__func__', None)
            origin = inspect.getsourcefile(fn) if inspect.isfunction(fn) else None
            if (getattr(method, '__self__', None) is not obj or not origin
                    or Path(origin).resolve() != path or fn.__qualname__ != qualified):
                raise ValueError(f'expected pinned MoSE3 method {qualified}')
        count += 1
    if not count:
        raise ValueError('expected at least one pinned tracking block')
    return count


def _joint_projections(block, track, geom, track_pos, geom_pos, device, rows, budget):
    import torch

    attention = block.attn
    batches, nt, channels = track.shape; ng = geom.shape[1]
    heads, width = attention.num_heads, attention.head_dim
    track_shape = (batches, heads, nt, width); geom_shape = (batches, heads, ng, width)
    value_dtype = None; host_geom = None; host_track = None

    if attention.rope is not None:
        check_mose3_positions(geom_pos,ng)
        check_mose3_positions(track_pos,nt)

    def split(values):
        if values.ndim != 3 or values.shape[0] != 1 or values.shape[-1] != channels:
            raise ValueError('native MoSE3 projection layout changed')
        return values.view(1, -1, heads, width).transpose(1,2)

    def rotate(t,pos,b,lo,hi,native_length):
        if attention.rope is None:
            return t
        return apply_mose3_rotary(attention.rope,t,pos[b:b+1,lo:hi].to(device),native_length)

    def stage(destinations, values, b, lo, hi):
        for out, value in zip(destinations, values):
            if value.dtype != out.dtype or value.device != device or value.shape != (1, heads, hi-lo, width):
                raise ValueError('native MoSE3 joint operand dtype, device or shape changed')
            out[b:b+1,:,lo:hi].copy_(value)

    # The native conversion uses the geometry value's projection dtype, not
    # the weights' stored dtype or a guessed autocast setting. Obtain it first.
    for b in range(batches):
        for lo in range(0,ng,rows):
            hi=min(ng,lo+rows)
            state=block.norm1_geom(geom[b:b+1,lo:hi].to(device))
            v = split(attention.v_geom(state))
            if value_dtype is None:
                value_dtype = v.dtype
                full = batches*channels*(4*nt+2*ng)*v.element_size()
                writeback = batches*channels*nt*(v.element_size()+track.element_size())
                if max(full,writeback) > budget:
                    raise MemoryError(f'joint MoSE3 block requires {max(full,writeback)} staged host bytes')
                host_geom = tuple(torch.empty(geom_shape,dtype=value_dtype,device='cpu') for _ in range(2))
                host_track = tuple(torch.empty(track_shape,dtype=value_dtype,device='cpu') for _ in range(3))
            k=rotate(attention.k_norm_geom(split(attention.k_geom(state))).to(value_dtype),geom_pos,b,lo,hi,ng)
            stage(host_geom,(k,v),b,lo,hi)
            del state,k,v

    for b in range(batches):
        for lo in range(0,nt,rows):
            hi=min(nt,lo+rows)
            state=block.norm1_track(track[b:b+1,lo:hi].to(device))
            q=rotate(attention.q_norm_track(split(attention.q_track(state))).to(value_dtype),track_pos,b,lo,hi,nt)
            k=rotate(attention.k_norm_track(split(attention.k_track(state))).to(value_dtype),track_pos,b,lo,hi,nt)
            v=split(attention.v_track(state))
            stage(host_track,(q,k,v),b,lo,hi)
            del state,q,k,v
    q,kt,vt = host_track
    return q, ((kt,vt),host_geom)


def bounded_tracking_block(block, track, geom, track_pos, geom_pos, *, device, project_rows,
                           max_host_bytes, attend):
    """Compute joint tracking from T_prev and same-layer *post-block* G_new.

    Keep inputs read-only even at the fork, where a geometry state can be
    shared. The `attend` callback must preserve all track-then-geometry keys in
    a single native softmax and return the complete host output.
    """
    import torch

    dev = torch.device(device)
    if dev.type == 'cuda' and dev.index is None:
        dev = torch.device('cuda',torch.cuda.current_device())
    if (torch.is_grad_enabled() or block.training or block.attn.training or not callable(attend)
            or type(project_rows) is not int or project_rows <= 0
            or type(max_host_bytes) is not int or max_host_bytes <= 0
            or any(t.ndim != 3 or not all(t.shape) or not t.is_floating_point()
                   or (t.device.type != 'cpu' and t.device != dev) for t in (track,geom))
            or track.shape[0] != geom.shape[0] or track.shape[2] != geom.shape[2]
            or block.attn.num_heads * block.attn.head_dim != track.shape[-1]):
        raise ValueError('invalid native MoSE3 joint tracking block input')
    for x, pos in ((track,track_pos),(geom,geom_pos)):
        if pos is not None and (pos.shape != (*x.shape[:2],2) or pos.dtype != torch.long
                                or (pos.device.type != 'cpu' and pos.device != dev)):
            raise ValueError('invalid native MoSE3 absolute position grid')
    q,streams = _joint_projections(block,track,geom,track_pos,geom_pos,dev,project_rows,max_host_bytes)
    attended = attend(q,streams)
    if (not isinstance(attended,torch.Tensor) or attended.device.type != 'cpu'
            or attended.shape != q.shape or attended.dtype != q.dtype):
        raise ValueError('incomplete native MoSE3 joint attention result')
    del q,streams
    output = torch.empty(track.shape,dtype=track.dtype,device='cpu')
    for b in range(track.shape[0]):
        for lo in range(0,track.shape[1],project_rows):
            hi = min(lo+project_rows,track.shape[1])
            mixed = attended[b:b+1,:,lo:hi].transpose(1,2).reshape(1,hi-lo,track.shape[-1]).to(dev)
            middle = track[b:b+1,lo:hi].to(dev) + block.ls1(block.attn.proj(mixed))
            new = middle + block.ls2(block.mlp(block.norm2(middle)))
            if new.dtype != track.dtype or new.shape != middle.shape or new.device != dev:
                raise ValueError('native MoSE3 residual metadata changed')
            output[b:b+1,lo:hi].copy_(new)
            del mixed,middle,new
    return output
