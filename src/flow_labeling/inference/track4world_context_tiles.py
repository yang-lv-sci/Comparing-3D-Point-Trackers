"""Bound native frame-independent Track4World context encoding without changing its outputs."""
from functools import wraps
from .track4world_host_corr import check_method,require_source


BLOCKS='track4world/nets/blocks.py'
_GIB=2**30


def tiled_context(native,images,*,frames_per_tile,output_channels,spatial_stride,max_output_bytes,on_tile=None):
    """Keep one complete result with the original native dtype and layout."""
    import torch

    if (torch.is_grad_enabled() or not isinstance(images,torch.Tensor) or images.ndim!=4
            or not all(images.shape) or images.shape[1]!=3 or not images.is_floating_point()
            or not callable(native) or any(type(v) is not int or v<=0 for v in
                                    (frames_per_tile,output_channels,spatial_stride,max_output_bytes))):
        raise ValueError('expected original Track4World inference frames and positive context bounds')
    total,_,h,w=images.shape
    if h%spatial_stride or w%spatial_stride:
        raise ValueError('context input does not match the native spatial grid')
    shape=(output_channels,h//spatial_stride,w//spatial_stride)
    result=None
    for lo in range(0,total,frames_per_tile):
        hi=min(lo+frames_per_tile,total); tile=native(images[lo:hi])
        if (not isinstance(tile,torch.Tensor) or tile.device!=images.device or tile.shape!=(hi-lo,*shape)
                or not tile.is_floating_point() or not (tile.is_contiguous() or tile.is_contiguous(memory_format=torch.channels_last))):
            raise ValueError('unexpected native context output shape or layout')
        if result is None:
            needed=(tile.numel()//(hi-lo))*total*tile.element_size()
            if needed>max_output_bytes:
                raise MemoryError(f'complete native context destination requires {needed} bytes')
            result=torch.empty_strided((total,*shape),tile.stride(),device=tile.device,dtype=tile.dtype)
        if tile.dtype!=result.dtype or tile.stride()[1:]!=result.stride()[1:]:
            raise ValueError('native context output changed layout/dtype between tiles')
        result[lo:hi].copy_(tile)
        del tile
        if on_tile is not None:on_tile(hi-lo)
    return result


def install_context_tiles(model,source,*,frames_per_tile,evidence):
    """Bind only the checked ConvNeXt instance, with `dot_conv` untouched."""
    import torch

    path=require_source(source)/BLOCKS; encoder=model.ctx_encoder
    if (model.training or model.use_model!='depthanythingv3' or type(frames_per_tile) is not int
            or not 0<frames_per_tile<=4 or type(evidence) is not list):
        raise ValueError('unexpected Track4World context encoder scope')
    native=encoder.forward
    for attr in ('forward','_forward_impl'):
        method=getattr(encoder,attr)
        if getattr(method,'__self__',None) is not encoder:
            raise ValueError(f'expected bound ConvNeXt.{attr}')
        check_method(getattr(method,'__func__',None),f'ConvNeXt.{attr}',path)
    if any(m.training or isinstance(m,torch.nn.modules.batchnorm._BatchNorm) for m in encoder.modules()):
        raise ValueError('context codec must be the frame-independent native evaluation path')

    @wraps(native)
    def staged(images):
        if model.training or any(m.training for m in encoder.modules()) or torch.is_grad_enabled():
            raise ValueError('enabled Track4World context encoder requires inference mode')
        tiles=[]
        result=tiled_context(native,images,frames_per_tile=frames_per_tile,output_channels=384,
                             spatial_stride=8,max_output_bytes=4*_GIB,on_tile=tiles.append)
        actual=dict(frames=images.shape[0],tile_frames=tiles,output_shape=list(result.shape),dtype=str(result.dtype))
        evidence.append(actual)
        print('v11_track_context_complete',actual,flush=True)
        return result
    encoder.forward=staged
    return 1
