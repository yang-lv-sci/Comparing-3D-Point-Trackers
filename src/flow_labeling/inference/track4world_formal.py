"""Track4World evaluation over all original anchors and native directions."""
from .adapters.base import cpu_numpy
from .track4world_host_windows import _video_size, bind_complete_host_path
from ..contracts import Prediction
from ..geometry import sample_dense, transform_points


def replay_pair(model, solve, images, cache, *, device, iters):
    """Native short branch has one target and one solver slot, not a 16-view window."""
    import torch

    total,h,w = _video_size(images,min_frames=2)
    seq = model.seqlen
    if total!=2 or iters!=4 or seq!=16:
        raise ValueError('native Track4World pair requires two real frames and four refinements')
    RGB, n, indices = model.get_T_padded_images(images,total,seq,False,seq//2,pad=False)
    if RGB is not images or n!=2 or indices is not None or cache.poses.shape!=(2,4,4):
        raise ValueError('native Track4World pair layout changed')
    dev=torch.device(device); dtype=images.dtype; h8,w8=h//8,w//8
    fa,ca,da,pa = (x[:,0].to(dev) for x in cache.features)
    fb,cb,db,pb = (x[:,1:2].to(dev) for x in cache.features)
    flow2=torch.zeros((1,2,h8,w8),dtype=dtype,device=dev)
    flow3=torch.zeros((1,3,h8,w8),dtype=dtype,device=dev)
    vis=torch.zeros((1,2,h8,w8),dtype=dtype,device=dev)
    out=solve(fmap1_single=fa, fmap2=fb, fmaps3d_detail1_single=da, fmaps3d_detail2=db,
              visconfs8=vis,iters=iters,flow2ds8=flow2,flow3ds8=flow3,cxt1_single=ca,cxt2=cb,
              pm1_single=pa.detach(),pm2=pb.detach(),is_training=False,tracking3d=True)
    if (type(out) is not tuple or len(out)!=6 or any(type(p) is not list or len(p)!=iters for p in out[:3])
            or any(x.shape!=(1,k,h,w) or x.device!=dev for x,k in zip((out[0][-1],out[1][-1],out[2][-1]),(2,3,2)))):
        raise ValueError('native Track4World pair did not return its one real target')
    return out[0][-1][None].cpu(),out[1][-1][None].cpu()


def bind_original_directions(model,source,*,device,evidence):
    """One checked native scope and fresh DA3 geometry state per anchor direction."""
    def run(images):
        proof={}
        infer=bind_complete_host_path(model,source,device=device,evidence=proof,pair_solver=replay_pair)
        # Pinned forward_point publishes both attributes from its actual DA3
        # group. A malformed branch must not inherit a previous branch's focal.
        for name in ('_da3_focal','_metric_scale'):
            if hasattr(model,name):delattr(model,name)
        endpoints,poses=infer(images)
        evidence.append(proof)
        return endpoints,poses
    return run


def predict_anchors(video, queries, target, native, *, recorder=None):
    """Scatter true dense endpoint rows to original frame and point columns."""
    import numpy as np
    import torch

    t, _, h,w=video.shape
    times=np.unique(queries[:,0]).astype(int)
    if target not in ('camera','camera0') or (target=='camera0' and times.tolist()!=[0]):
        raise ValueError('Track4World camera0 requires the protocol frame-zero anchor')
    if t<3:raise ValueError('no native rows cover a standalone one/two-frame Track4World sequence')
    tracks=np.empty((t,len(queries),3),dtype=np.float64)
    written=np.zeros((t,len(queries)),dtype=bool)
    evidence=[]
    for number,qtime in enumerate(times,1):
        point_ids=np.flatnonzero(queries[:,0]==qtime)
        directions=[np.arange(qtime,t)]+([np.arange(qtime,-1,-1)] if qtime else [])
        for indices in directions:
            n=len(indices)
            if n==1:
                # No singleton native flow. The other genuine direction from
                # this endpoint contains the anchor and every real frame.
                if qtime!=t-1:raise ValueError('no native rows for this anchor direction')
                continue
            target_indices=indices[1:] if n==2 else indices
            ix=torch.as_tensor(indices,device=video.device)
            dense,pose=native(video.index_select(0,ix)[None])
            if pose.shape!=(n,4,4):raise ValueError('incomplete native pose coverage')
            if dense.shape!=(1,len(target_indices),h,w,3):raise ValueError('incomplete native endpoint coverage')
            sampled=sample_dense(cpu_numpy(dense)[0],queries[point_ids,1:])
            if target=='camera0':
                poses=cpu_numpy(pose)
                sampled=transform_points(sampled,np.linalg.inv(poses[0])@poses)
            if sampled.shape!=(len(target_indices),len(point_ids),3):raise ValueError('native sampled endpoints do not match original IDs')
            # If both real long branches include the anchor, the reverse
            # branch retains its original precedence. A pair never writes q.
            tracks[target_indices[:,None],point_ids[None,:]]=sampled
            written[target_indices[:,None],point_ids[None,:]]=True
            evidence.append({'anchor':int(qtime),'input_frames':indices.tolist(),'target_frames':target_indices.tolist()})
            if recorder is not None:recorder(indices,pose)
            del dense,pose,sampled
        if number==1 or number%5==0 or number==len(times):
            print(f'Track4World anchors={number}/{len(times)}',flush=True)
    if not written.all():raise ValueError('one or more original points have no native rows at a true frame')
    return tracks,evidence


def predict_formal(adapter,sample):
    import torch
    import torch.nn.functional as F

    _,h,w,_=sample.video.shape
    if min(h,w)<256:raise ValueError('formal Track4World input is outside the audited spatial scope')
    target=sample.metadata['target_coordinate_frame']
    video=torch.from_numpy(sample.video.copy()).permute(0,3,1,2).float()
    pad_h,pad_w=(-h)%64,(-w)%64
    video=F.pad(video,(0,pad_w,0,pad_h),mode='replicate')
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        recorder = None
        if getattr(adapter, 'capture_camera', False):
            from .week4_camera_export import capture_t4
            def recorder(indices, pose):
                capture_t4(adapter, indices, pose)
        tracks,evidence=predict_anchors(video,sample.queries,target,adapter.track4world_formal_infer,
            recorder=recorder)
    return adapter.checked(sample,Prediction(tracks,None,target,{
        'native_padding':[pad_h,pad_w],'minimum_input_hw':[h,w],
        'visibility':'not_exported_visconf_is_not_calibrated_visibility',
        'output':'native 3D endpoints, not displacement','native_anchor_directions':evidence,
        'runtime_source_sha256':adapter.runtime_patch_sha256}))
