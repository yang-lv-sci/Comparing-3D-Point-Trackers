"""Host residency for the original Track4World geometry/flow groups and windows."""
from dataclasses import dataclass
import inspect
import math
from .track4world_host_corr import MODEL,bind_host_correlation,check_method,require_source


_GIB=2**30


@dataclass(frozen=True)
class TrackCache:
    features: tuple
    anchor_points: object
    poses: object


def _budget(needed,maximum,boundary):
    if type(maximum) is not int or maximum<=0:raise ValueError('positive Track4World host budget required')
    if needed>maximum:raise MemoryError(f'{boundary} requires {needed} host bytes')


def _video_size(images,*,min_frames=3):
    import torch
    if (torch.is_grad_enabled() or images.ndim!=5 or images.shape[0]!=1 or images.shape[2]!=3
            or images.shape[1]<min_frames or not all(images.shape) or images.device.type!='cpu' or images.dtype!=torch.float32
            or images.shape[-2]%64 or images.shape[-1]%64):
        raise ValueError('expected the complete original single-video FP32 host input with native spatial padding')
    return images.shape[1],images.shape[-2],images.shape[-1]


def capture_features(model,images,*,device,max_host_bytes,on_group=None,native_pair=False):
    """One original native DA3/geometry/flow group at a time, all retained consumers on host."""
    import torch
    if model.training:raise ValueError('expected Track4World evaluation mode')
    total,h,w=_video_size(images,min_frames=2 if native_pair else 3);dev=torch.device(device)
    if native_pair and total!=2:raise ValueError('native pair feature capture requires exactly two frames')
    suffixes=tuple((c,h//8,w//8) for c in (model.flow_dim,128,model.flow3d_dim,3))
    features=None
    for lo in range(0,total,128):
        hi=min(lo+128,total);n=hi-lo
        raw=images[:,lo:hi].to(dev)
        tile=((raw/255.0-model.image_mean)/model.image_std).contiguous(); del raw
        f,c,f3,pm,pts,mask,world,pose=model.forward_point(tile,current_batch_size=1,for_flow=True)
        if (any(t.shape!=(n,*s) or t.device!=dev or t.dtype!=images.dtype for t,s in zip((f,c,f3,pm),suffixes))
                or pts.shape!=(n,3,h,w) or mask.shape!=(n,1,h,w) or world.shape!=pts.shape
                or pose.shape!=(n,4,4) or pts.device!=dev or pose.device!=dev):
            raise ValueError('Track4World native group did not return complete features and geometry')
        if features is None:
            needed=sum(total*math.prod(s)*images.element_size() for s in suffixes)+3*h*w*pts.element_size()+16*total*pose.element_size()
            _budget(needed,max_host_bytes,'complete Track4World feature cache')
            features=tuple(torch.empty((1,total,*s),device='cpu',dtype=images.dtype) for s in suffixes)
            poses=torch.empty((total,4,4),device='cpu',dtype=pose.dtype)
            anchor=pts[None,:1].to(device='cpu',copy=True)
        if pose.dtype!=poses.dtype:raise ValueError('native Track4World camera dtype changed between groups')
        for dst,part in zip(features,(f,c,f3,pm)):
            dst[0,lo:hi].copy_(part)
        poses[lo:hi].copy_(pose)
        del dst,part,f,c,f3,pm,pts,mask,world,pose,tile
        if on_group is not None:on_group(lo,hi)
    return TrackCache(features,anchor,poses)


def replay_windows(model,solve,images,cache,*,device,iters,max_host_bytes,on_window=None):
    """Preserve native anchor, overlap recurrences, and the first write for each true frame."""
    import torch
    total,h,w=_video_size(images);dev=torch.device(device);dtype=images.dtype
    seq=model.seqlen;h8,w8=h//8,w//8
    if (type(seq) is not int or seq<4 or seq%2 or type(iters) is not int or iters<1
            or len(cache.features)!=4 or any(t.ndim!=5 or t.shape[:2]!=(1,total) or t.shape[-2:]!=(h8,w8)
                         or t.device.type!='cpu' or t.dtype!=dtype for t in cache.features)):
        raise ValueError('unexpected native Track4World flow-window cache')
    step=seq//2
    returned,n,actual=model.get_T_padded_images(images,total,seq,False,step,pad=False)
    want=list(range(0,max(0,total-seq)+step,step))
    if returned is not images or n!=total or actual!=want:
        raise ValueError('native Track4World window schedule did not cover the original video in order')
    _budget(total*5*h*w*images.element_size(),max_host_bytes,'complete Track4World flow outputs')
    flow2=torch.empty((1,total,2,h,w),device='cpu',dtype=dtype)
    flow3=torch.empty((1,total,3,h,w),device='cpu',dtype=dtype)
    anchors=tuple(t[:,0].to(dev) for t in cache.features)
    seen=0

    def mount(lo,hi):
        # This is the pinned native final-window feature index semantics, NOT
        # extra RGB or recovery for any missing frame; only true frames are saved.
        take=torch.arange(lo,hi,dtype=torch.long).clamp_max_(total-1)
        return tuple(feature.index_select(1,take).to(dev) for feature in cache.features)

    def recur(t):
        return torch.cat((t[:,step:seq],t[:,seq-1:seq].repeat(1,step,1,1,1)),dim=1)

    for left in actual:
        if left==0:
            targets=mount(0,seq)
            state2=torch.zeros((1,seq,2,h8,w8),dtype=dtype,device=dev)
            state3=torch.zeros((1,seq,3,h8,w8),dtype=dtype,device=dev)
            state_vis=torch.zeros((1,seq,2,h8,w8),dtype=dtype,device=dev)
        else:
            state2,state3,state_vis=recur(state2),recur(state3),recur(state_vis)
            following=mount(left+step,left+seq)
            targets=tuple(torch.cat((prev[:,step:seq],part),dim=1) for prev,part in zip(targets,following))
            del following
        a,c,d,p=anchors;x,y,z,u=targets
        out=solve(fmap1_single=a,fmap2=x,fmaps3d_detail1_single=d,fmaps3d_detail2=z,
                  visconfs8=state_vis.reshape(seq,2,h8,w8).detach(),iters=iters,
                  flow2ds8=state2.reshape(seq,2,h8,w8).detach(),flow3ds8=state3.reshape(seq,3,h8,w8).detach(),
                  cxt1_single=c,cxt2=y,pm1_single=p.detach(),pm2=u.detach(),is_training=False,tracking3d=True)
        if (type(out) is not tuple or len(out)!=6 or any(type(t) is not list or len(t)!=iters for t in out[:3])
                or any(z.shape!=(seq,k,h,w) or z.device!=dev for z,k in zip((out[0][-1],out[1][-1],out[2][-1]),(2,3,2)))
                or any(z.shape!=(seq,k,h8,w8) or z.device!=dev or z.dtype!=dtype for z,k in zip(out[3:5],(2,3)))):
            raise ValueError('incomplete native Track4World window flow or recurrence')
        right=min(total,left+seq)
        if not left<=seen<right:raise ValueError('invalid first-write order of the native window')
        portion=slice(seen-left,right-left)
        flow2[0,seen:right].copy_(out[0][-1][portion]);flow3[0,seen:right].copy_(out[1][-1][portion])
        state2=out[3].reshape(1,seq,2,h8,w8);state3=out[4].reshape(1,seq,3,h8,w8)
        del out,x,y,z,u
        if on_window is not None:on_window(left,seen,right)
        seen=right
    if seen!=total:raise ValueError('native Track4World windows left original frames unwritten')
    return flow2,flow3


def project_endpoints(model,flow2,flow3,anchor,poses,*,device,tile_frames,max_host_bytes,grid,intrinsics,unproject,native_pair=False):
    """Pinned known-DA3 focal + metric scale, same half casts and z-depth projection."""
    import torch
    dev=torch.device(device)
    focal=getattr(model,'_da3_focal',None)
    if not isinstance(focal,torch.Tensor) or focal.numel()!=1 or not torch.isfinite(focal).all() or focal.item()<=0:
        raise ValueError('native Track4World DA3 focal is missing or invalid')
    if (torch.is_grad_enabled() or flow2.ndim!=5 or flow2.shape[0]!=1 or flow2.shape[2]!=2 or not all(flow2.shape)
            or type(tile_frames) is not int or tile_frames<1):raise ValueError('invalid Track4World native endpoint scope')
    _,t,_,h,w=flow2.shape
    if (flow3.shape!=(1,t,3,h,w) or anchor.shape!=(1,1,3,h,w)
            or (native_pair and t!=1) or poses.shape!=(2 if native_pair else t,4,4)
            or any(x.device.type!='cpu' for x in (flow2,flow3,anchor,poses))):
        raise ValueError('original Track4World per-frame flow, anchor or poses missing')
    scale=getattr(model,'_metric_scale',None) if model.use_metric_scale else None
    if model.use_metric_scale and (not isinstance(scale,torch.Tensor) or scale.numel()!=1 or not torch.isfinite(scale).all()):
        raise ValueError('native Track4World metric scale is missing or invalid')
    if scale is not None:scale=scale.to(dev)
    anchor=anchor.to(dev); pose=poses.to(device=dev,copy=True)
    coords=grid(h,w,dev).float()
    if coords.shape!=(1,h*w,2) or coords.device!=dev:raise ValueError('native Track4World pixel-grid layout changed')
    coords=coords.permute(0,2,1).reshape(1,1,2,h,w)
    aspect=w/h;diag=(1+aspect**2)**.5;focal=focal.to(dev).expand(1);out=None
    for left in range(0,t,tile_frames):
        right=min(t,left+tile_frames)
        xy=(flow2[:,left:right].to(dtype=torch.float16).to(dev)+coords).permute(0,1,3,4,2)
        xyz=(flow3[:,left:right].to(dtype=torch.float16).to(dev)+anchor).permute(0,1,3,4,2)
        with torch.autocast(dev.type,dtype=torch.float16,enabled=dev.type=='cuda'):
            if scale is not None:xyz=xyz*scale
            k=intrinsics(focal/2*diag/aspect,focal/2*diag,.5,.5).repeat(1,right-left,1,1)
            if left==0:model.week4_endpoint_K=k[0,0].detach().clone()
            # Original known-DA3 branch has a float32 zero depth shift.
            forward_depth=xyz[...,2]+torch.zeros((1,1,1,1),dtype=torch.float32,device=dev)
            xy[...,0]/=w;xy[...,1]/=h
            part=unproject(xy,forward_depth,intrinsics=k[...,None,:,:])
            if left==0 and scale is not None:pose[...,:3,3]=pose[...,:3,3]*scale
        if part.shape!=(1,right-left,h,w,3) or part.device!=dev or not part.is_floating_point():
            raise ValueError('native Track4World endpoint layout changed')
        if out is None:
            _budget(t*h*w*3*part.element_size(),max_host_bytes,'complete Track4World endpoint output')
            out=torch.empty((1,t,h,w,3),device='cpu',dtype=part.dtype)
        if part.dtype!=out.dtype:raise ValueError('native endpoint dtype changed between tiles')
        out[:,left:right].copy_(part)
        del xy,xyz,k,forward_depth,part
    return out,pose.cpu()


def bind_complete_host_path(model,source,*,device,evidence,pair_solver=None):
    """Opt in on the single-video DA3 adapter, not the native public entrypoint."""
    root=require_source(source);file=root/MODEL
    if model.training or model.use_model!='depthanythingv3' or model.use_3d is not True or model.seqlen!=16:
        raise ValueError('expected pinned Track4World DA3 inference with the original 16-frame windows')
    for name in ('forward_point','get_T_padded_images','infer'):
        method=getattr(model,name)
        ordinary=getattr(inspect.unwrap(method),'__func__',inspect.unwrap(method))
        check_method(ordinary,'Track4World.'+name,file)
    original=inspect.unwrap(model.infer);fn=getattr(original,'__func__',original)
    xyz=fn.__globals__['utils3d'].torch
    basic=fn.__globals__['track4world'].utils.basic
    solve=bind_host_correlation(model,source,max_host_bytes=64*_GIB)

    def group(lo,hi):
        evidence['groups'].append([lo,hi]);print('v10_track_group_complete',lo,hi,flush=True)
    def window(left,lo,hi):
        evidence['windows'].append([left,lo,hi])
        if len(evidence['windows'])%8==0:print('v10_track_windows',len(evidence['windows']),hi,flush=True)

    def run(images):
        if evidence:raise ValueError('one original anchor branch is required for this full-shape diagnostic')
        evidence.update(groups=[],windows=[])
        pair=pair_solver is not None and images.shape[1]==2
        cache=capture_features(model,images,device=device,max_host_bytes=24*_GIB,on_group=group,native_pair=pair)
        if pair:
            flow2,flow3=pair_solver(model,solve,images,cache,device=device,iters=4)
            evidence['pair_target_index']=1
        else:
            flow2,flow3=replay_windows(model,solve,images,cache,device=device,iters=4,max_host_bytes=16*_GIB,on_window=window)
            print('v10_track_windows_complete',len(evidence['windows']),images.shape[1],flush=True)
        endpoints,poses=project_endpoints(model,flow2,flow3,cache.anchor_points,cache.poses,device=device,
             tile_frames=4,max_host_bytes=8*_GIB,grid=lambda h,w,d:basic.gridcloud2d(1,h,w,norm=False,device=d),
             intrinsics=xyz.intrinsics_from_focal_center,unproject=xyz.unproject_cv,native_pair=pair)
        evidence.update(endpoint_shape=list(endpoints.shape),pose_shape=list(poses.shape))
        return endpoints,poses
    return run
