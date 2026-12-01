"""Bound the pinned giant DA3 feature export and its native evaluation consumers."""
from contextvars import ContextVar
from functools import wraps
from hashlib import sha256
import inspect
from pathlib import Path


_GIB=2**30
_T4='track4world/nets/model.py'
_DA3='track4world/nets/external/depth_anything_3/model/da3.py'
_HEAD='track4world/nets/external/depth_anything_3/model/dualdpt.py'
_FILES={
    _T4:'b8c66abce259675b6b1bcc9c182f670a681f3d39609488ecfb593d9564e711a5',
    _DA3:'aa1a134ac2cdac3d5ef7630bca22eeacb47a99b3e81a97a2a62d65968b1739f5',
    _HEAD:'6ef19b3cb46847830b615e4f8e30621708a3a63500a9fc4cbdee28962bd4bd06',
}


class DA3ExportWriter:
    """Write the exact local/global halves before an owned global block overwrites x."""
    def __init__(self,x,refs,native_norm,*,max_bytes):
        import torch
        if (torch.is_grad_enabled() or x.ndim!=4 or not all(x.shape) or x.shape[2]<2
                or x.dtype!=torch.float32 or native_norm.training
                or tuple(native_norm.normalized_shape)!=(x.shape[-1],)):
            raise ValueError('unexpected pinned DA3 export layout or dtype')
        self.batch,self.frames,self.tokens,self.channels=x.shape
        b,s,n,c=x.shape
        ids=[0]*b if refs is None else refs.detach().cpu().tolist()
        if len(ids)!=b or any(type(r) is not int or not 0<=r<s for r in ids):
            raise ValueError('native DA3 reference range changed')
        self.order=[[r,*range(r),*range(r+1,s)] for r in ids]
        self.bytes=2*b*s*n*c*x.element_size()
        if type(max_bytes) is not int or self.bytes>max_bytes:
            raise MemoryError(f'native DA3 export needs {self.bytes} host bytes')
        self.patches=torch.empty((b,s,n-1,2*c),dtype=x.dtype,device='cpu')
        self.camera=torch.empty((b,s,2*c),dtype=x.dtype,device='cpu')
        self.device=x.device;self.norm=native_norm;self.cursor=0

    def capture(self,batch,left,right,local,global_):
        s,n,c=self.frames,self.tokens,self.channels
        if (not 0<=batch<self.batch or not 0<=left<right<=s*n or batch*s*n+left!=self.cursor):
            raise ValueError('noncontiguous DA3 export row order')
        for x in (local,global_):
            if x.shape!=(1,right-left,c) or x.device!=self.device or x.dtype!=self.patches.dtype:
                raise ValueError('native DA3 export tile metadata changed')
        first=left
        while left<right:
            f,k=divmod(left,n); end=min(right,(f+1)*n); dest=self.order[batch][f]
            if not k:
                self.camera[batch,dest,:c].copy_(local[0,left-first])
                self.camera[batch,dest,c:].copy_(global_[0,left-first])
                left+=1;k=1
            if left<end:
                raw=local[0,left-first:end-first]; half=self.norm(global_[0,left-first:end-first])
                if half.shape!=raw.shape or half.dtype!=raw.dtype:
                    raise ValueError('native DA3 global-half normalization metadata changed')
                part=self.patches[batch,dest,k-1:k-1+end-left]
                part[:,:c].copy_(raw);part[:,c:].copy_(half)
                del half,raw,part
            left=end
        self.cursor=batch*s*n+right

    def finish(self):
        if self.cursor!=self.batch*self.frames*self.tokens:
            raise ValueError('incomplete native DA3 export')
        return self.patches,self.camera


def depth_from_host(native,feats,height,width,*,device,chunk_frames,max_output_bytes=8*_GIB):
    """Run unchanged DualDPT per-frame native computation with four live tiles."""
    import torch
    if (torch.is_grad_enabled() or type(chunk_frames) is not int or not 0<chunk_frames<=8
            or len(feats)!=4):raise ValueError('invalid staged DA3 depth request')
    arrays=[f[0] for f in feats]; first=arrays[0]
    if (first.ndim!=4 or not all(first.shape)
            or any(x.shape!=first.shape or x.device.type!='cpu' or not x.is_contiguous()
                   or x.dtype!=first.dtype for x in arrays)):
        raise ValueError('expected four matched, ordered DA3 host levels')
    b,s,n,c=first.shape;total=b*s;dev=torch.device(device)
    flat=[x.view(total,n,c) for x in arrays]; out=None
    for left in range(0,total,chunk_frames):
        right=min(left+chunk_frames,total)
        tile=[x[left:right].to(dev) for x in flat]
        part=native(tile,height,width,0)
        del tile
        if (not isinstance(part,dict) or not part
                or any(not isinstance(v,torch.Tensor) or not v.ndim or len(v)!=right-left
                       or v.device.type!=dev.type or (dev.index is not None and v.device.index!=dev.index)
                       for v in part.values())):
            raise ValueError('native DA3 head returned unexpected output metadata')
        if out is None:
            needed=sum((v.numel()//len(v))*total*v.element_size() for v in part.values())
            if needed>max_output_bytes:raise MemoryError(f'complete native DA3 dense outputs need {needed} device bytes')
            out={k:v.new_empty((total,*v.shape[1:])) for k,v in part.items()}
        if set(out)!=set(part):raise ValueError('native DA3 depth keys changed')
        for k,v in part.items():
            if v.shape[1:]!=out[k].shape[1:] or v.dtype!=out[k].dtype or v.device!=out[k].device:
                raise ValueError('native DA3 depth tile changed')
            out[k][left:right].copy_(v)
        del v,part
    return {k:v.view(b,s,*v.shape[1:]) for k,v in out.items()}


def project_host_flow(native,src,*,device,rows):
    """Preserve native tail slicing and projection without a whole device input transfer."""
    import torch
    if (torch.is_grad_enabled() or type(rows) is not int or rows<1
            or src.ndim!=4 or not all(src.shape) or src.device.type!='cpu'):
        raise ValueError('unexpected native Track4World host feature projection input')
    flat=src.view(-1,src.shape[-1]);out=None
    for left in range(0,len(flat),rows):
        right=min(left+rows,len(flat)); source=flat[left:right].to(device); part=native(source)
        if part.ndim!=2 or len(part)!=right-left or part.device!=source.device:
            raise ValueError('unexpected native Track4World projection tile')
        if out is None:out=part.new_empty((len(flat),part.shape[-1]))
        if part.shape[-1]!=out.shape[-1] or part.dtype!=out.dtype:
            raise ValueError('inconsistent native Track4World projection tile')
        out[left:right].copy_(part)
        del part,source
    return out.view(*src.shape[:3],out.shape[-1])


def _method(obj,attr,qualified,file):
    native=getattr(obj,attr); fn=getattr(native,'__func__',None)
    origin=inspect.getsourcefile(fn) if inspect.isfunction(fn) else None
    if not origin or Path(origin).resolve(strict=True)!=file or fn.__qualname__!=qualified:
        raise ValueError(f'unexpected pinned DA3 consumer {qualified}')
    return native


def install_da3_consumers(model,source):
    """Return a scoped predicate for the giant backbone, limited to native forward_point."""
    import torch
    root=Path(source).resolve(strict=True)
    for name,expected in _FILES.items():
        if sha256((root/name).read_bytes()).hexdigest()!=expected:raise ValueError('changed DA3 consumer '+name)
    if model.use_model!='depthanythingv3' or model.dim_feature!=1024:
        raise ValueError('host DA3 consumers require the pinned Track4World geometry')
    giant=model.backbone.model.da3; target=giant.backbone.pretrained
    point=_method(model,'forward_point','Track4World.forward_point',root/_T4)
    depth=_method(giant,'_process_depth_head','DepthAnything3Net._process_depth_head',root/_DA3)
    camera=_method(giant,'_process_camera_estimation','DepthAnything3Net._process_camera_estimation',root/_DA3)
    head_forward=_method(giant.head,'forward','DualDPT.forward',root/_HEAD)
    inner=_method(giant.head,'_forward_impl','DualDPT._forward_impl',root/_HEAD)
    wrap_dict=head_forward.__func__.__globals__['Dict']
    if target.cat_token is not True or not isinstance(model.dot_fc1,torch.nn.Linear):
        raise ValueError('unexpected giant-only DA3 consumer configuration')
    flow=[model.dot_fc1]+([model.dot_fc2] if model.use_3d else [])
    if any(type(layer) is not torch.nn.Linear or layer.in_features!=1024 for layer in flow):
        raise ValueError('unexpected native Track4World projection')
    active=ContextVar('week2_da3_forward_point',default=False)

    @wraps(point)
    def tracked_point(*args,**kwargs):
        token=active.set(not model.training and not torch.is_grad_enabled())
        try:return point(*args,**kwargs)
        finally:active.reset(token)

    @wraps(depth)
    def staged_depth(feats,H,W):
        if not active.get() or feats[0][0].device.type!='cpu':return depth(feats,H,W)
        dev=next(giant.head.parameters()).device
        out=depth_from_host(inner,feats,H,W,device=dev,chunk_frames=2)
        print('v5_da3_depth_host',{'frames':feats[0][0].shape[1],'levels':len(feats)},flush=True)
        return wrap_dict(out)

    @wraps(camera)
    def staged_camera(feats,H,W,output):
        if not active.get() or giant.cam_dec is None or feats[-1][1].device.type!='cpu':
            return camera(feats,H,W,output)
        p,c=feats[-1]; mounted=(*feats[:-1],(p,c.to(next(giant.cam_dec.parameters()).device)))
        return camera(mounted,H,W,output)

    def bind_flow(layer):
        native=layer.forward
        @wraps(native)
        def staged(x):
            if not active.get() or x.device.type!='cpu':return native(x)
            out=project_host_flow(native,x,device=layer.weight.device,rows=4096)
            print('v5_da3_flow_tail',{'shape':list(x.shape)},flush=True)
            return out
        layer.forward=staged

    model.forward_point=tracked_point
    giant._process_depth_head=staged_depth; giant._process_camera_estimation=staged_camera
    for layer in flow:bind_flow(layer)
    return target,active.get
