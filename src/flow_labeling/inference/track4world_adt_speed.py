"""ADT-only Track4World correlation residency; no change to native math or batch shapes.

Use adt_correlations() around one frozen ADT predict call and select_adt_corr()
inside the pinned bind_host_correlation factory. No module-global model patches.
"""
from contextlib import contextmanager
from contextvars import ContextVar

_ACTIVE = ContextVar('track4world_adt_correlations', default=None)


@contextmanager
def adt_correlations(sample):
    if sample.metadata.get('dataset') != 'adt' or tuple(sample.video.shape) != (300, 512, 512, 3):
        yield None
        return
    counts = {'resident': 0, 'streamed': 0, 'fallback': 0}
    key = _ACTIVE.set(counts)
    try:
        yield counts
    finally:
        _ACTIVE.reset(key)


class FrameCorrelations:
    """Build/sample each frame with the very same native N=1 calls as HostCorrBlock.

    Static feature/context volumes are used four times. Keep them on the compute
    device when there is room. The point-map volume changes on each refinement:
    compute and consume one frame at a time, instead of spilling it to host and
    reloading it immediately. Inputs are detached and stable in the checked solver.
    """
    def __init__(self,native,a,b,levels,radius,mode):
        self.args = (levels,radius)
        self.native,self.mode = native,mode
        self.a,self.b = a,b
        self.n,_,self.h,self.w = a.shape
        self.blocks = None if mode=='nearest' else [self.build(i) for i in range(self.n)]
        if self.blocks is not None: self.a=self.b=None

    def build(self,i):
        return self.native(self.a[i:i+1],self.b[i:i+1],*self.args,mode=self.mode,save_fmap=False)

    def __call__(self,coords,dilation=None):
        if coords.shape!=(self.n,2,self.h,self.w) or (dilation is not None and dilation.shape!=(self.n,1,self.h,self.w)):
            raise ValueError('native correlation coordinate/dilation shape changed')
        out=None
        for i in range(self.n):
            block=self.blocks[i] if self.blocks is not None else self.build(i)
            tile=block(coords[i:i+1],dilation=None if dilation is None else dilation[i:i+1])
            if out is None: out=tile.new_empty((self.n,*tile.shape[1:]))
            out[i:i+1].copy_(tile)
            del block,tile
        return out


def select_adt_corr(host,native,budget,fmap1,fmap2,corr_levels,corr_radius,mode='area',save_fmap=False):
    """Default to unchanged host path. Conservative FP32 estimate, 8 GiB spare."""
    import torch
    stats=_ACTIVE.get()
    if (stats is not None and not torch.is_grad_enabled() and not save_fmap
            and fmap1.device.type=='cuda' and fmap2.device==fmap1.device and fmap2.dtype==fmap1.dtype
            and fmap1.shape==fmap2.shape and fmap1.ndim==4 and fmap1.shape[0] in (1,16)
            and fmap1.shape[-2:]==(64,64) and 1<=corr_levels<=5 and mode in ('area','nearest')):
        n=fmap1.shape[0] if mode=='area' else 1
        upper=n*64**2*sum((64>>k)**2 for k in range(corr_levels))*4
        free,_=torch.cuda.mem_get_info(fmap1.device)
        if free >= 8*2**30+upper and upper<=2*2**30:
            stats['resident' if mode=='area' else 'streamed']+=1
            return FrameCorrelations(native,fmap1,fmap2,corr_levels,corr_radius,mode)
        stats['fallback']+=1
    return host(native,budget,fmap1,fmap2,corr_levels,corr_radius,mode=mode,save_fmap=save_fmap)
