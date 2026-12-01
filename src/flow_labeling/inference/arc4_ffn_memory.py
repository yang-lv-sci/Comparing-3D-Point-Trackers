"""Undeployed Week2 4RC candidate: tile only two proven pointwise FFN forwards."""
from functools import wraps
from hashlib import sha256
import inspect
from itertools import product
from math import prod
from pathlib import Path


_LOCKED = {
    ('arc.models.arc.dinov2.layers.swiglu_ffn', 'SwiGLUFFN.forward'): (
        'arc/models/arc/dinov2/layers/swiglu_ffn.py',
        'f0e0bab6e9e835b81c53bd69616af43d254a91af4b119923160b7df1602b1562', ('w12', 'w3')),
    ('arc.models.arc.layers.mlp', 'Mlp.forward'): (
        'arc/models/arc/layers/mlp.py',
        '255825c73b60a916dd00eb1e38aacbcdbf316e40d6a005efb46e245b7edb43aa', ('fc1', 'fc2')),
}


def _tiles(x, rows_per_call):
    try:
        flat = x.view(-1,x.shape[-1])
    except RuntimeError:
        # Avoid reshape copying a full strided input. Iterate its logical row order.
        for prefix in product(*(range(n) for n in x.shape[:-2])):
            for start in range(0,x.shape[-2],rows_per_call):
                yield x[prefix + (slice(start,start+rows_per_call),slice(None))]
    else:
        for start in range(0,len(flat),rows_per_call):
            yield flat[start:start+rows_per_call]


def bounded_native_forward(native,x,rows_per_call):
    """Call an already-verified position-wise forward with bounded temporary rows."""
    if type(rows_per_call) is not int or rows_per_call<=0:
        raise ValueError('positive integer FFN row budget required')
    if x.ndim<2 or x.shape[-1]==0:
        return native(x)
    rows=prod(x.shape[:-1])
    if rows<=rows_per_call:
        return native(x)
    output=None
    start=0
    for tile in _tiles(x,rows_per_call):
        part=native(tile)
        if part.ndim!=2 or part.shape[0]!=len(tile):
            raise ValueError('FFN forward changed the tile’s point axis')
        if output is None:
            output=part.new_empty((rows,part.shape[-1]))
        if part.dtype!=output.dtype or part.device!=output.device or part.shape[-1]!=output.shape[-1]:
            raise ValueError('FFN forward returned inconsistent tile metadata')
        stop=start+len(tile)
        output[start:stop].copy_(part)
        start=stop
        del part
    if start!=rows:
        raise ValueError('FFN tile output coverage mismatch')
    return output.view(*x.shape[:-1],output.shape[-1])


def _bounded_for_inference(module,native,rows_per_call):
    import torch

    @wraps(native)
    def call(x):
        if module.training or torch.is_grad_enabled():
            return native(x)
        return bounded_native_forward(native,x,rows_per_call)
    return call


def install_for_zero_probe(model,source,rows_per_call):
    """Do not install in formal workers until the unchanged-protocol test is authorized and passes."""
    from torch import nn

    if model.training or type(rows_per_call) is not int or rows_per_call<=0:
        raise ValueError('candidate requires eval mode and a positive row budget')
    root=Path(source).resolve(strict=True)
    installed=[]
    checked={}
    seen=set()
    for module in model.modules():
        native=module.forward
        func=getattr(native,'__func__',None)
        impl=(getattr(func,'__module__',None),getattr(func,'__qualname__',None))
        if impl not in _LOCKED:
            continue
        rel,expected,linears=_LOCKED[impl]
        file=Path(inspect.getsourcefile(func)).resolve(strict=True)
        if file!=root/rel:
            raise ValueError('FFN implementation is not from the approved source tree')
        if file not in checked:
            checked[file]=sha256(file.read_bytes()).hexdigest()
        if checked[file]!=expected or module.training or any(type(getattr(module,name,None)) is not nn.Linear for name in linears):
            raise ValueError('FFN source or pointwise operator mismatch')
        if linears==('fc1','fc2') and (type(module.act) is not nn.GELU or type(module.drop) is not nn.Dropout or module.drop.training):
            raise ValueError('only the verified eval GELU/dropout MLP is supported')
        installed.append((module,native))
        seen.add(impl)
    if seen!=_LOCKED.keys():
        raise ValueError('could not find both OOM-implicated native FFN call paths')
    for module,native in installed:
        module.forward=_bounded_for_inference(module,native,rows_per_call)
    return len(installed)
