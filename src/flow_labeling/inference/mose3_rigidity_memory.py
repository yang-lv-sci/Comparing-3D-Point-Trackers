"""Source-guarded frame tiling for the native MoSE3 rigidity output head."""
from functools import wraps
from hashlib import sha256
import inspect
from math import prod
from pathlib import Path


_MODEL_SHA256 = 'ea9b5fd7a9ba28db38db4d06b05572c0bda9c60f5099e8de2a7763b8ca1666e9'
_HEAD_SHA256 = 'e0552ef9b66a02ae7934f91988b3dbf4be809b529977c1e1ec5ce1c58c814b77'


def bounded_rigidity_forward(native, decout, img_shape, frames_per_call, *, on_tile=None, output_device=None):
    """Retain every frame and pixel while avoiding two full dense CUDA buffers."""
    import torch
    if type(frames_per_call) is not int or frames_per_call <= 0:
        raise ValueError('positive rigidity frame tile size required')
    if output_device not in (None, 'cpu'):
        raise ValueError('only same-device or full CPU output is supported')
    if len(decout) != 1 or decout[0].ndim != 3:
        raise ValueError('expected the pinned rigidity head’s one token tensor')
    tokens = decout[0]
    frames = tokens.shape[0]
    if frames <= frames_per_call:
        result = native(decout, img_shape)
        return result if output_device is None else result.to(output_device)
    output = None
    native_device = None
    for start in range(0, frames, frames_per_call):
        stop = min(start + frames_per_call, frames)
        part = native([tokens[start:stop]], img_shape)
        if part.ndim != 4 or tuple(part.shape[:3]) != (stop-start, *img_shape):
            raise ValueError('rigidity tile must contain its full original image shape')
        if output is None:
            # Keep native dense NHWC view strides; there must be no frame overlap.
            stride = part.stride()
            width = prod(part.shape[1:])
            footprint = 1 + sum((n-1)*d for n,d in zip(part.shape[1:],stride[1:]))
            if stride[0] != width or footprint != width or any(d <= 0 for d in stride):
                raise ValueError('unexpected native rigidity frame layout')
            native_device = part.device
            output = torch.empty_strided((frames,*part.shape[1:]), stride, dtype=part.dtype,
                                         device=part.device if output_device is None else output_device)
        if part.shape[1:] != output.shape[1:] or part.dtype != output.dtype or part.device != native_device:
            raise ValueError('rigidity tiles produced inconsistent metadata')
        output[start:stop].copy_(part)
        if on_tile is not None:
            on_tile(stop-start)
        del part
    return output


def install_rigidity_for_zero_probe(model, source, frames_per_call, *, on_tile=None, output_device=None):
    """Bind only the known model instance’s rigidity head; do not touch attention."""
    import torch
    from torch import nn
    if model.training or type(frames_per_call) is not int or frames_per_call <= 0:
        raise ValueError('candidate requires model eval and a positive tile size')
    root = Path(source).resolve(strict=True)/'mose3/models'
    head_path = root/'layers/transformer_head.py'
    if sha256((root/'mose3.py').read_bytes()).hexdigest() != _MODEL_SHA256 or sha256(head_path.read_bytes()).hexdigest() != _HEAD_SHA256:
        raise ValueError('pinned MoSE3 rigidity sources differ')
    head = model.rigid_head
    native = head.forward
    fn = getattr(native, '__func__', None)
    if (getattr(fn, '__module__', None), getattr(fn, '__qualname__', None)) != (
            'mose3.models.layers.transformer_head', 'LinearPts3d.forward'):
        raise ValueError('unexpected native rigidity head')
    if Path(inspect.getsourcefile(fn)).resolve(strict=True) != head_path or head.training or type(head.proj) is not nn.Linear:
        raise ValueError('rigidity head must be the pinned, frame-independent eval projection')

    @wraps(native)
    def forward(decout, img_shape):
        if head.training or torch.is_grad_enabled():
            return native(decout, img_shape)
        return bounded_rigidity_forward(native, decout, img_shape, frames_per_call, on_tile=on_tile,
                                        output_device=output_device)

    head.forward = forward
    return 1
