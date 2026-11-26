"""Page the native MegaSaM frontend correlation pyramid by ordered edge blocks."""


def make_host_corr(native, *, device_tile_bytes=1<<30):
    import torch

    class PagedCorrelation:
        def __init__(self,fmap1,fmap2,num_levels=4,radius=3):
            if fmap1.shape!=fmap2.shape or fmap1.ndim!=5 or len(fmap1)!=1:
                raise ValueError('Expected the MegaSaM inference graph with one batch')
            if fmap1.requires_grad or fmap2.requires_grad:
                raise ValueError('The paged correlation path is inference only')
            _,edges,_,h,w=fmap1.shape
            tile=max(1,device_tile_bytes//(h*w*h*w*fmap1.element_size()))
            self.pieces=[]
            self.radius,self.num_levels,self.hw=radius,num_levels,(h,w)
            self.dtype=fmap1.dtype
            for start in range(0,edges,tile):
                s=slice(start,start+tile)
                block=native(fmap1[:,s],fmap2[:,s],num_levels=num_levels,radius=radius)
                self.dtype=block.corr_pyramid[0].dtype
                self.pieces.append(tuple(p.cpu() for p in block.corr_pyramid))
                del block

        @classmethod
        def from_pyramid(cls,block):
            a=block.corr_pyramid[0]
            obj=object.__new__(cls)
            obj.radius,obj.num_levels,obj.hw=block.radius,block.num_levels,tuple(a.shape[1:3])
            obj.dtype=a.dtype
            tile=max(1,device_tile_bytes//(a.shape[1]*a.shape[2]*a.shape[3]*a.shape[4]*a.element_size()))
            obj.pieces=[tuple(p[s:s+tile].to('cpu',copy=True) for p in block.corr_pyramid)
                        for s in range(0,len(a),tile)]
            return obj

        def _with(self,pieces):
            obj=object.__new__(type(self))
            obj.radius,obj.num_levels,obj.hw,obj.dtype=self.radius,self.num_levels,self.hw,self.dtype
            obj.pieces=list(pieces)
            return obj

        def cat(self,other):
            if type(other) is not type(self) or (self.radius,self.num_levels,self.hw,self.dtype)!=(other.radius,other.num_levels,other.hw,other.dtype):
                raise ValueError('Incompatible frontend correlation pyramids')
            return self._with((*self.pieces,*other.pieces))

        def _sizes(self):
            return [len(p[0]) for p in self.pieces]

        def __getitem__(self,keep):
            sizes=self._sizes()
            if keep.ndim!=1 or keep.dtype!=torch.bool or len(keep)!=sum(sizes):
                raise ValueError('Expected a boolean mask over all frontend edges')
            kept=[]
            for piece,mask in zip(self.pieces,keep.cpu().split(sizes)):
                if bool(mask.all()):kept.append(piece)
                elif bool(mask.any()):kept.append(tuple(level[mask] for level in piece))
            return self._with(kept)

        def __call__(self,coords):
            sizes=self._sizes()
            if coords.ndim!=5 or coords.shape[:2]!=(1,sum(sizes)) or tuple(coords.shape[2:4])!=self.hw or coords.shape[-1]!=2:
                raise ValueError('Unexpected frontend correlation query layout')
            if not sizes:
                return coords.new_empty((1,0,self.num_levels*(2*self.radius+1)**2,*self.hw),dtype=self.dtype)
            results=[]
            for piece,chunk in zip(self.pieces,coords.split(sizes,dim=1)):
                block=object.__new__(native)
                block.radius,block.num_levels=self.radius,self.num_levels
                block.corr_pyramid=[p.to(coords.device) for p in piece]
                results.append(block(chunk))
                del block
            return torch.cat(results,dim=1)

    return PagedCorrelation


def install_frontend(cls,graph_module,native):
    """Limit this storage policy to the 720p frontend, not trajectory fill or BA."""
    import inspect

    original=cls.__call__
    Paged=make_host_corr(native)

    def wrapped(front,*args,**kwargs):
        if front.video.ht*front.video.wd<720*1280:
            return original(front,*args,**kwargs)
        module_ns=vars(graph_module)
        add_ns=inspect.unwrap(front.graph.add_factors).__globals__
        # Week1 compiles add_factors with a copy of the original globals.
        # Rebinding the module alone leaves the actual call on native CorrBlock.
        bindings=(module_ns,) if add_ns is module_ns else (module_ns,add_ns)
        if any(ns.get('CorrBlock') is not native for ns in bindings):
            raise RuntimeError('Unexpected MegaSaM frontend correlation factory')
        for ns in bindings:ns['CorrBlock']=Paged
        try:
            result=original(front,*args,**kwargs)
            corr=front.graph.corr
            if corr is not None:
                if not isinstance(corr,Paged):
                    raise RuntimeError('MegaSaM frontend returned without the paged correlation path')
                if not getattr(front,'_week1_frontend_paging_logged',False):
                    print('MegaSaM frontend: paging native FP16 correlation edges through host memory (verified on actual graph)',flush=True)
                    front._week1_frontend_paging_logged=True
            return result
        finally:
            for ns in bindings:ns['CorrBlock']=native

    cls.__call__=wrapped
    return original
