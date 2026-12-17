"""4RC ADT: one RGB pack and backbone, keep only sampled native track endpoints.

Depth and camera heads flatten (B,S) and never mix frames. Memoize *only* the
anchor's native world coordinates at the four required pixel corners and target
poses, keyed by source frame, batch size AND batch slot. Never reuse the motion
output between anchor times. The cache exists only within predict().
"""
from pathlib import Path
import numpy as np


def corners(xy,h,w):
    x,y=xy.T
    if (x<-.5).any() or (x>w-.5).any() or (y<-.5).any() or (y>h-.5).any():raise ValueError('query outside native padded image')
    x=np.clip(x,0,w-1);y=np.clip(y,0,h-1);x0=np.floor(x).astype(int);y0=np.floor(y).astype(int);x1=np.minimum(x0+1,w-1);y1=np.minimum(y0+1,h-1)
    return np.stack([y0,y0,y1,y1]),np.stack([x0,x1,x0,x1]),(x-x0)[:,None],(y-y0)[:,None]


def interpolate(values,wx,wy):
    a,b,c,d=values
    return (1-wx)*(1-wy)*a+wx*(1-wy)*b+(1-wx)*wy*c+wx*wy*d


def motion(model,x,levels,q):
    # Same numerical sequence and tile layout as pinned Arc._forward:240-259.
    import torch
    tokens=[]
    for patch,cam,t in levels:
        feat=torch.cat([cam.unsqueeze(2),t.unsqueeze(2),patch],dim=2)[...,1536:]
        tokens.append(model.motion_decoder(feat,images=x,patch_start_idx=2,track_query_idx=q))
    with torch.autocast(device_type=x.device.type,dtype=torch.float32):
        track,_=model.track_head(tokens,images=x,patch_start_idx=1,frames_chunk_size=8)
    return track


def predict(adapter,sample,*,diagnostic=False,export_camera=False):
    camera = None
    if export_camera:
        from .arc4_camera_archive import CameraLog
        camera = CameraLog()
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from arc.dust3r.utils.image import ImgNorm
    from flow_labeling.contracts import Prediction
    from flow_labeling.geometry import transform_points
    from flow_labeling.inference.arc4_host_route import pack_arc_host_rgb,_check_levels
    from .arc4_adt_speed import _require_function,_HOST_SHA
    m=adapter.model;t,h,w,_=sample.video.shape
    if (sample.metadata.get('dataset')!='adt' or sample.metadata.get('kind')!=('diagnostic' if diagnostic else 'formal')
        or sample.metadata.get('target_coordinate_frame')!='camera' or any(v.training for v in m.modules()) or not adapter.memory_modules.get('staged_rgb_input')):raise ValueError('requires attached original ADT eval-mode path')
    _require_function(adapter.predict.__func__,'ArcAdapter.predict','6c6ccd12ed909b983f547c25903a452f53a22f8e3f07edf74210fe92da48c87e')
    st=m.forward;_require_function(st,'install_arc4_host_route.<locals>.staged',_HOST_SHA)
    s={k:v.cell_contents for k,v in zip(st.__code__.co_freevars,st.__closure__)}
    if s['model'] is not m or t<s['min_views'] or s['frames_per_tile']!=2:raise ValueError('unexpected Arc tile/owner')
    _require_function(s['build_levels'],'bind_arc4_level_builder.<locals>.build','022e751e0ee2232cdabfcc8f068edda6279dc75a2c4d15496b2f2daa1ee302a8')
    patch=m.PATCH_SIZE; dev=s['device'];ph,pw=(-h)%patch,(-w)%patch; width=w+pw;height=h+ph
    qs=sample.queries;tracks=np.empty((t,len(qs),3)); geom={};poses={};stats={'builds':0,'geometry_tiles':0,'motion_only_tiles':0,'anchors':0};timings=[]
    import time
    start=time.monotonic()
    with torch.inference_mode():
        views=[{'img':F.pad(ImgNorm(Image.fromarray(rgb)).unsqueeze(0),(0,pw,0,ph),mode='replicate')} for rgb in sample.video]
        images=pack_arc_host_rgb(views,s['normalize'],device=dev,frames_per_tile=s['rgb_frames_per_tile'],max_host_bytes=s['max_rgb_bytes']);del views
        journal=s['build_levels'](images);_check_levels(journal,images.shape,patch);stats['builds']=1;build_seconds=time.monotonic()-start
        anchors = np.unique(qs[:,0]).astype(int)
        for q0 in anchors:
            tick=time.monotonic();q=int(q0);ids=np.flatnonzero(qs[:,0]==q);yy,xx,wx,wy=corners(qs[ids,1:],height,width);yi=torch.as_tensor(yy,device=dev);xi=torch.as_tensor(xx,device=dev)
            xyz=np.empty((t,len(ids),3)); ext=[]
            for l in range(0,t,2):
                rr=list(range(l,min(t,l+2)));prepend=q not in rr;indices=([q] if prepend else [])+rr;at=indices.index(q);n=len(indices);take=torch.tensor(indices)
                x=images.index_select(1,take).to(dev); feats=tuple(tuple(y.index_select(1,take).to(dev) for y in lv) for lv in journal)
                key=(q,n,at);ks=[(frame,n,k) for k,frame in enumerate(indices)]
                if key not in geom or any(ks[k] not in poses for k in range(int(prepend),n)):
                    state=[x,feats,False];token=s['scope'].set(state)
                    try: raw=s['heads'](x,[at],ref_view_strategy='first',inference_track=True)
                    finally:s['scope'].reset(token)
                    if not state[2]:raise ValueError('missing staged feature consumption')
                    part=s['postprocess'](raw,use_ray_pose=False)
                    if len(part)!=n: raise ValueError('unexpected 4RC tile coverage')
                    if camera is not None:
                        for slot, output in zip(ks, part):
                            camera.record(slot, output)
                    geom[key]=part[at]['pts'][0,yi,xi].detach().clone()
                    for k in range(int(prepend),n):
                        poses[ks[k]]=part[k]['extrinsic'].detach().float().cpu().numpy().reshape(4,4).copy();vals=part[k]['track'][0,yi,xi].float().cpu().numpy();xyz[indices[k]]=interpolate(vals,wx,wy)
                    del raw,part,state;stats['geometry_tiles']+=1
                else:
                    tr=motion(m,x,feats,at)
                    for k in range(int(prepend),n):
                        vals=(tr[0,k,yi,xi]+geom[key]).float().cpu().numpy();xyz[indices[k]]=interpolate(vals,wx,wy)
                    del tr;stats['motion_only_tiles']+=1
                if camera is not None:
                    camera.tile(key, ks[int(prepend):])
                ext.extend(poses[ks[k]] for k in range(int(prepend),n));del feats,x
            tracks[:,ids]=transform_points(xyz,np.linalg.inv(np.stack(ext)));stats['anchors']+=1;timings.append(time.monotonic()-tick)
            if camera is not None and (len(timings) in (1,len(anchors)) or len(timings)%10==0):
                print(f'4RC anchors={len(timings)}/{len(anchors)} elapsed={time.monotonic()-start:.1f}s '
                      f'camera_records={len(camera.records)}', flush=True)
    result=adapter.checked(sample,Prediction(tracks,None,'camera',dict(native_padding=[ph,pw],no_frame_subsampling=True,no_oom_resolution_fallback=True,visibility='not_available')))
    if camera is not None:
        result.metadata['arc4_native_camera'] = camera.payload(sample)
    return result,{**stats,'prefix_seconds':build_seconds,'anchor_seconds':timings}
