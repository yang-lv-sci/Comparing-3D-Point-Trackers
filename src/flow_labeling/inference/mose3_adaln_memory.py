"""Undeployed MoSE3 candidate: bound global AdaLN per-token temporaries only."""
from functools import wraps
from hashlib import sha256
import inspect
from pathlib import Path


_BLOCK_SHA256 = 'afe464160d7588ccfec986aa5fd6cd68d6c9cda979a100f204c60481ea6c4955'
_HEAD_SHA256 = 'e0552ef9b66a02ae7934f91988b3dbf4be809b529977c1e1ec5ce1c58c814b77'


def _map_tokens(x, condition, rows_per_call, operation):
    output = None
    for batch in range(x.shape[0]):
        b = slice(batch,batch+1)
        for begin in range(0,x.shape[1],rows_per_call):
            s = slice(begin,min(begin+rows_per_call,x.shape[1]))
            tile = x[b,s]
            piece = operation(tile,condition[b,s],b,s)
            if piece.shape!=tile.shape:
                raise ValueError('AdaLN tile shape differs from the original token slice')
            if output is None:
                output = piece.new_empty(x.shape)
            if output.dtype!=piece.dtype or output.device!=piece.device:
                raise ValueError('AdaLN tile output dtype or device is inconsistent')
            output[b,s].copy_(piece)
            del piece
    if output is None:
        raise ValueError('nonempty AdaLN token dimensions required')
    return output


def bounded_adaln_inference(block,x,xpos,condition_idx,rows_per_call):
    """Preserve native affine math; do not tile, truncate, or mask global attention."""
    import torch
    if type(rows_per_call) is not int or rows_per_call<=0:
        raise ValueError('positive AdaLN tile size required')
    if block.training or torch.is_grad_enabled():
        raise ValueError('bounded AdaLN is only valid in model eval without gradients')
    if x.ndim!=3 or not all(x.shape) or condition_idx.shape!=x.shape[:2]:
        raise ValueError('matching 2D conditions and 3D tokens required')
    if block.adaln_params.ndim!=2 or block.adaln_params.shape[-1]!=6*x.shape[-1]:
        raise ValueError('AdaLN must have exactly six last-dimension parameter banks')
    # Split the compact condition table, not the full per-token expansion.
    g1,b1,a1,g2,b2,a2=block.adaln_params.chunk(6,dim=-1)
    normalized=_map_tokens(x,condition_idx,rows_per_call,
                           lambda tile,idx,_,__:block.norm1(tile)*(1+g1[idx])+b1[idx])
    attention=block.ls1(block.attn(normalized,xpos=xpos))
    del normalized
    if attention.shape!=x.shape:
        raise ValueError('unexpected attention output shape')
    x=_map_tokens(x,condition_idx,rows_per_call,
                  lambda tile,idx,b,s:tile+attention[b,s]*a1[idx])
    del attention
    normalized=_map_tokens(x,condition_idx,rows_per_call,
                           lambda tile,idx,_,__:block.norm2(tile)*(1+g2[idx])+b2[idx])
    feedforward=block.ls2(block.mlp(normalized))
    del normalized
    if feedforward.shape!=x.shape:
        raise ValueError('unexpected MLP output shape')
    return _map_tokens(x,condition_idx,rows_per_call,
                       lambda tile,idx,b,s:tile+feedforward[b,s]*a2[idx])


def _wrap(block,native,rows_per_call):
    import torch
    @wraps(native)
    def forward(x,xpos,condition_idx):
        # The original per-frame branch already uses a compact 1D condition vector.
        if (block.training or torch.is_grad_enabled() or x.ndim!=3 or condition_idx.ndim!=2
                or x.shape[0]*x.shape[1]<=rows_per_call):
            return native(x,xpos=xpos,condition_idx=condition_idx)
        return bounded_adaln_inference(block,x,xpos,condition_idx,rows_per_call)
    return forward


def install_for_zero_probe(model,source,rows_per_call):
    """Bind the candidate locally only to the verified model's exact AdaLN blocks."""
    from torch import nn
    if model.training or type(rows_per_call) is not int or rows_per_call<=0:
        raise ValueError('candidate requires model eval and positive tile size')
    root=Path(source).resolve(strict=True)/'mose3/models/layers'
    src=root/'block.py'
    if sha256(src.read_bytes()).hexdigest()!=_BLOCK_SHA256 or sha256((root/'transformer_head.py').read_bytes()).hexdigest()!=_HEAD_SHA256:
        raise ValueError('pinned MoSE3 conditioning sources differ')
    selected=[]
    for layer in model.modules():
        native=layer.forward
        fn=getattr(native,'__func__',None)
        if (getattr(fn,'__module__',None),getattr(fn,'__qualname__',None))!=('mose3.models.layers.block','AdaLNBlockRope.forward'):
            continue
        if Path(inspect.getsourcefile(fn)).resolve(strict=True)!=src or layer.training:
            raise ValueError('AdaLN block does not match the approved source and eval mode')
        d=layer.adaln_params.shape[-1]//6
        if any(type(norm) is not nn.LayerNorm or tuple(norm.normalized_shape)!=(d,) for norm in (layer.norm1,layer.norm2)):
            raise ValueError('only native feature-only LayerNorm is safe to tile')
        selected.append((layer,native))
    if not selected:
        raise ValueError('no pinned MoSE3 AdaLN blocks found')
    for layer,native in selected:
        layer.forward=_wrap(layer,native,rows_per_call)
    return len(selected)
