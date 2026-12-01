"""Host-backed full native Track4World correlation, indexed by batch frame."""
from functools import wraps
from hashlib import sha256
import inspect
from pathlib import Path
from types import FunctionType
from weakref import finalize


MODEL='track4world/nets/model.py'
_BLOCKS='track4world/nets/blocks.py'
_SOURCE={MODEL:'b8c66abce259675b6b1bcc9c182f670a681f3d39609488ecfb593d9564e711a5',
         _BLOCKS:'bcee0f8a1104db9e87bb2500c4df9ba2b20d3f0770f1348dd66ed805c285a550'}


class CorrHostBudget:
    def __init__(self,max_bytes):
        if type(max_bytes) is not int or max_bytes<=0:raise ValueError('positive native correlation host budget required')
        self.max_bytes=max_bytes;self.used_bytes=0

    def reserve(self,size):
        if self.used_bytes+size>self.max_bytes:
            raise MemoryError(f'live Track4World correlation host pyramids need {self.used_bytes+size} bytes')
        self.used_bytes+=size

    def release(self,size):self.used_bytes-=size


class HostCorrBlock:
    """Run the unchanged native constructor/sampler over every pair in each frame."""
    def __init__(self,native,budget,fmap1,fmap2,corr_levels,corr_radius,mode='area',save_fmap=False):
        import torch

        if (torch.is_grad_enabled() or fmap1.ndim!=4 or not all(fmap1.shape) or fmap2.shape!=fmap1.shape
                or fmap2.device!=fmap1.device or fmap2.dtype!=fmap1.dtype or save_fmap is not False
                or type(corr_levels) is not int or corr_levels<1 or type(corr_radius) is not int or corr_radius<0
                or mode not in ('area','nearest')):
            raise ValueError('unexpected native Track4World correlation layout or mode')
        self.count,_,self.height,self.width=fmap1.shape
        self.device=fmap1.device; self.blocks=[]; charged=0
        try:
            for i in range(self.count):
                block=native(fmap1[i:i+1],fmap2[i:i+1],corr_levels,corr_radius,mode=mode,save_fmap=False)
                levels=block.corr_pyramid
                if len(levels)!=corr_levels or any(t.ndim!=4 or t.shape[0]!=self.height*self.width
                        or t.shape[1]!=1 or not all(t.shape) or t.device!=self.device for t in levels):
                    raise ValueError('native Track4World all-pairs pyramid not complete')
                size=sum(t.numel()*t.element_size() for t in levels)
                budget.reserve(size); charged+=size
                block.corr_pyramid=[t.to(device='cpu',copy=True) for t in levels]
                self.blocks.append(block)
                del levels,block
        except BaseException:
            self.blocks.clear(); budget.release(charged); raise
        self._release=finalize(self,budget.release,charged)

    def __call__(self,coords,dilation=None):
        if (coords.shape!=(self.count,2,self.height,self.width) or coords.device!=self.device
                or (dilation is not None and (dilation.shape!=(self.count,1,self.height,self.width)
                                             or dilation.device!=self.device))):
            raise ValueError('expected every original Track4World correlation lookup coordinate')
        output=None
        for i,block in enumerate(self.blocks):
            host=block.corr_pyramid
            try:
                block.corr_pyramid=[t.to(self.device) for t in host]
                tile=block(coords[i:i+1],dilation=None if dilation is None else dilation[i:i+1])
            finally:
                block.corr_pyramid=host
            if tile.ndim!=4 or tile.shape[0]!=1 or tile.shape[-2:]!=(self.height,self.width) or tile.device!=self.device:
                raise ValueError('native Track4World correlation lookup changed shape')
            if output is None:output=tile.new_empty((self.count,*tile.shape[1:]))
            if tile.dtype!=output.dtype or tile.shape[1:]!=output.shape[1:]:
                raise ValueError('native Track4World correlation lookup changed between frames')
            output[i:i+1].copy_(tile);del tile
        return output


def require_source(source):
    root=Path(source).resolve(strict=True)
    for name,digest in _SOURCE.items():
        path=root/name
        if not path.is_file() or path.resolve()!=path or sha256(path.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'changed pinned Track4World native source: {name}')
    return root


def check_method(fn,qualified,path):
    origin=inspect.getsourcefile(fn) if inspect.isfunction(fn) else None
    if not origin or Path(origin).resolve()!=path or fn.__qualname__!=qualified:
        raise ValueError(f'expected pinned {qualified}')
    return fn


def bind_host_correlation(model,source,*,max_host_bytes):
    """Return the instance's verified native window with scoped host-backed correlation."""
    import torch

    root=require_source(source);original=model.forward_window_unified
    fn=check_method(getattr(original,'__func__',None),'Track4World.forward_window_unified',root/MODEL)
    native=fn.__globals__.get('CorrBlock')
    if original.__self__ is not model or not isinstance(native,type) or 'CorrBlock' not in fn.__code__.co_names:
        raise ValueError('unexpected native Track4World flow-window correlation binding')
    for attr in ('__init__','__call__','corr'):
        check_method(getattr(native,attr),f'CorrBlock.{attr}',root/_BLOCKS)
    CorrHostBudget(max_host_bytes)

    @wraps(original)
    def staged(*args,**kwargs):
        if model.training or torch.is_grad_enabled():raise ValueError('enabled Track4World host correlation is inference-only')
        budget=CorrHostBudget(max_host_bytes)
        def corr(*a,**kw):return HostCorrBlock(native,budget,*a,**kw)
        call=FunctionType(fn.__code__,{**fn.__globals__,'CorrBlock':corr},fn.__name__,fn.__defaults__,fn.__closure__)
        call.__kwdefaults__=fn.__kwdefaults__
        return call(model,*args,**kwargs)
    return staged
